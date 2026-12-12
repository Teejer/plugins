//! Dense-vs-quant differential: the SAME logical weights through the dense arm and the affine
//! quantized arm, through one forward (the plugin has no separate dense path — `weights.fromSource`
//! dispatches per tensor, weights.zig:166-189, and `Linear.call` runs matmul or
//! `mlx_quantized_matmul`, weights.zig:55-68). It isolates port bugs from quantization:
//!
//!   PRIMARY — the quantized triples vs the SAME triples dequantized back to f32 and run dense:
//!   identical effective weights, so any disagreement is a kernel/binding error (a wrong group,
//!   bits, transpose or direction), not quantization noise. Bar: the floor below (argmax agreement
//!   + a relative-diff ceiling), to be re-pinned beside the first measurement.
//!
//!   SECONDARY — the original dense F32 weights vs the quantized triples end-to-end: this records
//!   the real quantization error (cos + rms printed, bars pending the first measurement).
//!
//! The quantizer mirrors `fromSource`'s own dispatch: affine, group 64, and bits DERIVED by the
//! same name rule (weights.zig:176-182 — `.switch_mlp.` names 4-bit experts, the rest 8-bit), so
//! the test cannot disagree with the loader about what a tensor is. The expert bank's
//! `mlx_gather_qmm` affine path (moe.zig:82-96) is covered by the 4-bit `.switch_mlp.` tensors.
//! Note `wo_a`/`embed_q`/`unembed_out` dequantize to resident BF16 at load when quantized
//! (model.zig `denseMulti`) — that serving dtype difference is part of what the differential sees.
//!
//! OPTIONAL follow-up (not here): the mxfp8-g32 / mxfp4 modes the Preview packs actually serve —
//! `mlx_quantize` takes the mode string, so it is a second case over the same scaffold.

const std = @import("std");
const c = @import("mlx_c");
const kit = @import("mlx_serve");
const ops = @import("ops.zig");
const state_mod = @import("state.zig");
const weights = @import("weights.zig");
const config_mod = @import("config.zig");
const model_mod = @import("model.zig");
const fixture = @import("fixture.zig");
const gpu_fixtures = @import("gpu_fixtures.zig");
const parity = kit.testing.parity;

const testing = std.testing;

fn check(rc: c_int) void {
    if (rc != 0) @panic("mlx call failed");
}

fn gpuStream() !c.mlx_stream {
    // A virtual GPU proves nothing (the CI class): skip rather than fail or pass vacuously.
    if (kit.mlx.noGpuBackend() or kit.mlx.virtualGpu()) return error.SkipZigTest;
    var dev = c.mlx_device_new();
    check(c.mlx_get_default_device(&dev));
    var stream = c.mlx_stream_new();
    check(c.mlx_get_default_stream(&stream, dev));
    return stream;
}

fn rmsOf(x: []const f32) f64 {
    var s: f64 = 0;
    for (x) |v| s += @as(f64, v) * v;
    return @sqrt(s / @as(f64, @floatFromInt(x.len)));
}

/// The projections `weights.fromSource` binds (model.zig's call sites): a fixture tensor becomes a
/// quantized triple iff its name is here. Raw tables (norms, sinks, VHA, ape, the MoE router
/// `gate.weight`, the hc tables, multimax) are NOT Linears and stay dense.
fn linearNames(a: std.mem.Allocator, g: *const fixture.Geometry) ![][]const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    var nb: [256]u8 = undefined;
    for (0..g.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        if (g.isDsa(l)) {
            inline for (.{
                "q_a_proj.weight",            "q_b_proj.weight",
                "kv_a_proj_with_mqa.weight",  "embed_q.weight",
                "unembed_out.weight",         "o_proj.weight",
                "o_gate.weight",              "indexer.wq_b.weight",
                "indexer.wk.weight",          "indexer.weights_proj.weight",
            }) |s| {
                try list.append(a, try a.dupe(u8, try std.fmt.bufPrint(&nb, "model.layers.{d}.attn." ++ s, .{l})));
            }
        } else {
            inline for (.{
                "wq_a.weight",                "wq_b.weight",
                "wkv.weight",                 "wo_a.weight",
                "wo_b.weight",                "o_gate.weight",
                "compressor.wkv.weight",      "compressor.wgate.weight",
            }) |s| {
                try list.append(a, try a.dupe(u8, try std.fmt.bufPrint(&nb, "model.layers.{d}.attn." ++ s, .{l})));
            }
        }
        if (l < g.first_k_dense_replace) {
            inline for (.{ "gate_proj.weight", "up_proj.weight", "down_proj.weight" }) |s| {
                try list.append(a, try a.dupe(u8, try std.fmt.bufPrint(&nb, "model.layers.{d}.ffn." ++ s, .{l})));
            }
        } else {
            inline for (.{
                "fc1_latent_proj.weight",          "fc2_latent_proj.weight",
                "switch_mlp.gate_proj.weight",     "switch_mlp.up_proj.weight",
                "switch_mlp.down_proj.weight",     "shared_experts.gate_proj.weight",
                "shared_experts.up_proj.weight",   "shared_experts.down_proj.weight",
            }) |s| {
                try list.append(a, try a.dupe(u8, try std.fmt.bufPrint(&nb, "model.layers.{d}.ffn." ++ s, .{l})));
            }
        }
    }
    return list.toOwnedSlice(a);
}

/// The bits rule `fromSource` applies (weights.zig:176-182): experts — names carrying
/// `.switch_mlp.` — quantize 4-bit, everything else 8-bit, group 64 throughout.
fn quantBits(name: []const u8) u32 {
    return if (std.mem.indexOf(u8, name, ".switch_mlp.") != null) 4 else 8;
}

const Triple = struct { w: c.mlx_array, scales: c.mlx_array, biases: c.mlx_array };

fn quantizeAffine(w: c.mlx_array, bits: u32, stream: c.mlx_stream) !Triple {
    var qv = c.mlx_vector_array_new();
    defer _ = c.mlx_vector_array_free(qv);
    check(c.mlx_quantize(&qv, w,
        c.mlx_optional_int{ .value = 64, .has_value = true },
        c.mlx_optional_int{ .value = @intCast(bits), .has_value = true },
        "affine", .{ .ctx = null }, stream));
    var t = Triple{ .w = c.mlx_array_new(), .scales = c.mlx_array_new(), .biases = c.mlx_array_new() };
    check(c.mlx_vector_array_get(&t.w, qv, 0));
    check(c.mlx_vector_array_get(&t.scales, qv, 1));
    check(c.mlx_vector_array_get(&t.biases, qv, 2));
    const all = [_]c.mlx_array{ t.w, t.scales, t.biases };
    const vec = c.mlx_vector_array_new_data(&all, all.len);
    defer _ = c.mlx_vector_array_free(vec);
    _ = c.mlx_eval(vec);
    return t;
}

fn dequantizeTo32(t: Triple, bits: u32, stream: c.mlx_stream) !c.mlx_array {
    var out = c.mlx_array_new();
    check(c.mlx_dequantize(&out, t.w, t.scales, t.biases,
        c.mlx_optional_int{ .value = 64, .has_value = true },
        c.mlx_optional_int{ .value = @intCast(bits), .has_value = true },
        "affine", .{ .ctx = null },
        c.mlx_optional_dtype{ .value = c.MLX_FLOAT32, .has_value = true }, stream));
    check(c.mlx_array_eval(out));
    return out;
}

/// Bar pinned beside the first measured noise profile (2026-12-10, this machine): max |dense -
/// quant| measured 1.5e-5..1.8e-5 on the committed fixture (3.6e-5 on the pre-fix one). It
/// replaces the bf16-era 0.25-relative floor (mlx-serve ernie5_5_moe forward.zig:2335) — a
/// transpose, direction or index bug is O(1), so 1e-4 (~5x the worst measurement, 2500x tighter
/// than the floor) still catches every port bug class. Never widen to pass.
const PRIMARY_DIFF_BAR: f32 = 1e-4;

fn expectArmAgreement(want: []const f32, got: []const f32, rows: usize, vocab: usize, comptime phase: []const u8) !void {
    try testing.expectEqual(want.len, got.len);
    var top: f32 = 0;
    var diff: f32 = 0;
    for (want, got) |w, q| {
        top = @max(top, @abs(w));
        diff = @max(diff, @abs(w - q));
    }
    std.debug.print("ernie55 gpu: quant diff {s}: measured max diff {d} (largest logit {d}, bar {d})\n", .{ phase, diff, top, PRIMARY_DIFF_BAR });
    try testing.expect(diff <= PRIMARY_DIFF_BAR);
    for (0..rows) |r| {
        const w = want[r * vocab ..][0..vocab];
        const q = got[r * vocab ..][0..vocab];
        try testing.expectEqual(std.mem.indexOfMax(f32, w), std.mem.indexOfMax(f32, q));
    }
}

const ArmOut = struct { prefill: []const f32, decode: []const f32 };

/// One prefill block at 0, then one decode row at `rows` through the SAME slot state.
fn runArm(m: anytype, stream: c.mlx_stream, a: std.mem.Allocator, prefill_ids: c.mlx_array, decode_ids: c.mlx_array, rows: usize) !ArmOut {
    var st = try state_mod.State.init(@intCast(m.layers.len));
    var g1 = ops.Graph.init(stream);
    defer g1.deinit();
    const lp = try m.run(&g1, prefill_ids, 0, null, &st, true, null, null);
    st.pos = @intCast(rows);
    st.valid = true;
    st.evalAll(&.{});
    const pre = try gpu_fixtures.readF32(a, lp, stream);
    var g2 = ops.Graph.init(stream);
    defer g2.deinit();
    const ld = try m.run(&g2, decode_ids, @intCast(rows), null, &st, true, null, null);
    const decd = try gpu_fixtures.readF32(a, ld, stream);
    return .{ .prefill = pre, .decode = decd };
}

test "ernie55 gpu: quant diff: the quantized arm matches the dense arm on the same dequantized weights" {
    // The default stream is NOT freed here: mlx streams are thread-local, and freeing it would
    // leave the next GPU test in this process without one (their standalone parity.zig also never
    // frees). The process ends after the tests.
    const stream = try gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = fixture.default;

    // The fixture through the real parse + load: the dense F32 arm (D0).
    const pack = try fixture.fixturePack(a, &g);
    var d0 = try gpu_fixtures.load(a, stream, pack.cfg, pack.st);
    defer d0.deinit(a);

    // The Linears the loader binds, each present in the fixture (a renamed tensor fails here, not
    // silently stays dense).
    const names = try linearNames(a, &g);
    for (names) |name| {
        if (d0.store.header().get(name) == null) return error.FixtureMissingLinear;
    }

    // Quantize every Linear in-process (affine g64, bits by fromSource's name rule) and build the
    // two sibling maps: the quantized triples, and the same triples dequantized back to f32.
    var quant_map = std.StringHashMap(c.mlx_array).init(a);
    var deq_map = std.StringHashMap(c.mlx_array).init(a);
    for (names) |name| {
        const bits = quantBits(name);
        const w = (gpu_fixtures.MapSrc{ .st = &d0.store }).tensor(name);
        const t = try quantizeAffine(w, bits, stream);
        const deq = try dequantizeTo32(t, bits, stream);
        // The siblings go under the STEM (fromSource strips ".weight" then appends ".scales"/".biases",
        // weights.zig:169-175) — under the full name the loader would not see them.
        const stem = if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - ".weight".len] else name;
        try quant_map.put(name, t.w);
        try quant_map.put(try std.fmt.allocPrint(a, "{s}.scales", .{stem}), t.scales);
        try quant_map.put(try std.fmt.allocPrint(a, "{s}.biases", .{stem}), t.biases);
        try deq_map.put(name, deq);
    }
    // Every non-Linear tensor passes through under its own name (raw tables stay dense).
    var hit = d0.store.header();
    var it = hit.iterator();
    while (it.next()) |e| {
        if (quant_map.contains(e.key_ptr.*) or deq_map.contains(e.key_ptr.*)) continue;
        const arr = (gpu_fixtures.MapSrc{ .st = &d0.store }).tensor(e.key_ptr.*);
        try quant_map.put(e.key_ptr.*, arr);
        try deq_map.put(e.key_ptr.*, arr);
    }

    // The quantized arm (Q) and the dequantized-back dense arm (Dq), both through the real parse.
    var qparsed = try gpu_fixtures.parseConfig(pack.cfg);
    defer config_mod.freeParsed(&qparsed);
    const qm = try model_mod.load(config_mod.of(&qparsed).*, gpu_fixtures.ArrayMapSrc{ .map = &quant_map }, stream);
    var dqparsed = try gpu_fixtures.parseConfig(pack.cfg);
    defer config_mod.freeParsed(&dqparsed);
    const dqm = try model_mod.load(config_mod.of(&dqparsed).*, gpu_fixtures.ArrayMapSrc{ .map = &deq_map }, stream);

    // The quantized arm really is quantized: the expert bank affine 4-bit g64 (the gather_qmm
    // path), layer 1 is a MoE layer (first_k_dense_replace = 1).
    switch (qm.layers[1].ffn) {
        .latent => |l| {
            try testing.expect(l.experts.quantized);
            try testing.expectEqual(weights.Mode.affine, l.experts.mode);
            try testing.expectEqual(@as(u32, 4), l.experts.bits);
            try testing.expectEqual(@as(u32, 64), l.experts.group);
        },
        .dense => return error.TestUnexpectedResult,
    }

    // One prefill block + one decode step through the SAME slot state, all three arms.
    const vocab: usize = g.vocab_size;
    const rows = 8;
    const toks = [_]i32{ 16, 17, 18, 19, 20, 21, 22, 23 };
    const dec = [_]i32{24};
    const prefill_ids = c.mlx_array_new_data(&toks, &[_]c_int{ 1, @intCast(rows) }, 2, c.MLX_INT32);
    const decode_ids = c.mlx_array_new_data(&dec, &[_]c_int{ 1, 1 }, 2, c.MLX_INT32);

    const out_d0 = try runArm(d0.m, stream, a, prefill_ids, decode_ids, rows);
    const out_q = try runArm(qm, stream, a, prefill_ids, decode_ids, rows);
    const out_dq = try runArm(dqm, stream, a, prefill_ids, decode_ids, rows);

    for (out_d0.prefill) |v| try testing.expect(std.math.isFinite(v));
    for (out_q.prefill) |v| try testing.expect(std.math.isFinite(v));
    for (out_dq.prefill) |v| try testing.expect(std.math.isFinite(v));

    // PRIMARY: dequantized-back dense vs quantized triples — identical effective weights.
    try expectArmAgreement(out_dq.prefill, out_q.prefill, rows, vocab, "prefill");
    try expectArmAgreement(out_dq.decode, out_q.decode, 1, vocab, "decode");

    // SECONDARY: original dense F32 vs quantized triples — the real quantization error, recorded.
    inline for (.{ .prefill, .decode }) |phase| {
        const want = @field(out_d0, @tagName(phase));
        const got = @field(out_q, @tagName(phase));
        const nrow = if (phase == .prefill) rows else 1;
        const cmp = parity.qwen4CompareRows(got, want, nrow, vocab);
        const ratio = rmsOf(got) / (rmsOf(want) + 1e-30);
        // Bars pinned beside the first measured profile (2026-12-10): min_cos 0.999999..1.000000,
        // rms-ratio deviation <= 8.7e-4 (an earlier fixture read 0.999997 / 8.7e-4 too). Pinned
        // with margin; never widen to pass.
        std.debug.print("ernie55 gpu: quant diff {s} end-to-end (dense f32 vs affine triples): min_cos {d:.6}, rms ratio {d:.5}\n", .{ @tagName(phase), cmp.min_cos, ratio });
        try testing.expect(cmp.min_cos > 0.9999);
        try testing.expect(@abs(ratio - 1.0) < 0.01);
    }
}
