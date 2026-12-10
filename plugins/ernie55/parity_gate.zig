//! The reference-anchored parity gate: the fixture's forward against logits RECORDED ONCE from the
//! LeanZero reference (the plugin's own validation chain, README/NOTICE) running over exactly these
//! fixture bytes (PR #79 comment 7571703611, section 2). Nothing here fabricates a golden: the
//! goldens under `fixtures/golden/` are the reference's real output (tools/dump_fixtures.py
//! records them; meta.json carries the reference's sha256 and the fixture's), and the gate
//! verifies the fixture it serves still matches the goldens' fixture — a stale golden fails by
//! name, never silently.
//!
//! The dump tool (tools/dump_fixtures.py) that records them:
//!   1. exports the fixture pack (dump_fixture.zig — fixture.zig's seeded bytes, the same
//!      conformanceFixture files the gate serves in memory),
//!   2. runs the sha-pinned LeanZero reference over it at the geometry below,
//!   3. writes the goldens below (raw little-endian, row-major, no headers — the spec's format).
//!
//! Golden layout (dir = $ERNIE55_GOLDEN_DIR, default "fixtures/golden" beside this file):
//!   ids_130.bin      int32 [130]            the short prompt (closed HCA group at ratio 128)
//!   logits_130.bin   f32 [130*V]            reference logits, all rows, post-multimax
//!   margins_130.bin  f32 [130]              per-row top-2 logit margin (the acquittal input)
//!   ids_2200.bin / logits_2200.bin / margins_2200.bin   the same at 2200 (crosses the DSA
//!                                            indexer gate topk 2048 + window 128 = 2176)
//!   decode_id.bin    int32 [1]              the decode token (the reference's greedy pick after
//!                                            the 2200 prefill)
//!   logits_step.bin  f32 [V]                its logits through the SAME state at offset 2200
//!   margins_step.bin f32 [1]
//!   meta.json        provenance: reference file + sha256, seed, geometry, the fixture's two
//!                    sha256s (verified against the fixture this gate serves), versions
//!
//! Comparison discipline (ported from our in-tree parity test, mlx-serve ernie5_5_moe
//! parity_test.zig): cos AND rms (cosine cannot see scale), per-row rms extremes asserted,
//! decisive-row argmax agreement acquitted only by the REFERENCE's own top-2 margin.

const std = @import("std");
const c = @import("mlx_c");
const kit = @import("mlx_serve");
const ops = @import("ops.zig");
const state_mod = @import("state.zig");
const fixture = @import("fixture.zig");
const gpu_fixtures = @import("gpu_fixtures.zig");
const parity = kit.testing.parity;

const testing = std.testing;

/// Bars pinned beside the first measured noise profile (2026-12-10, this machine, fixture
/// model sha c787d09d...): min_cos 1.000000 (6 digits) on all three blocks; the worst per-row
/// rms-ratio deviation 9e-5 (2200 block). Pinned with margin; never widen to pass.
const MIN_COS: f64 = 0.99999;
const RMS_BAR: f64 = 0.001;

fn check(rc: c_int) void {
    if (rc != 0) @panic("mlx call failed");
}

fn gpuStream() !c.mlx_stream {
    if (kit.mlx.noGpuBackend() or kit.mlx.virtualGpu()) return error.SkipZigTest;
    var dev = c.mlx_device_new();
    check(c.mlx_get_default_device(&dev));
    var stream = c.mlx_stream_new();
    check(c.mlx_get_default_stream(&stream, dev));
    return stream;
}

fn goldenDir(a: std.mem.Allocator) ![]const u8 {
    if (std.c.getenv("ERNIE55_GOLDEN_DIR")) |d| return std.mem.span(d);
    return try a.dupe(u8, "fixtures/golden");
}

fn readFileAlloc(a: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(1 << 28));
}

fn f32Slice(a: std.mem.Allocator, bytes: []const u8) ![]const f32 {
    if (@mod(bytes.len, 4) != 0) return error.BadGolden;
    const n = bytes.len / 4;
    const out = try a.alloc(f32, n);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

fn i32Slice(a: std.mem.Allocator, bytes: []const u8) ![]const i32 {
    if (@mod(bytes.len, 4) != 0) return error.BadGolden;
    const n = bytes.len / 4;
    const out = try a.alloc(i32, n);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

fn rmsOf(x: []const f32) f64 {
    var s: f64 = 0;
    for (x) |v| s += @as(f64, v) * v;
    return @sqrt(s / @as(f64, @floatFromInt(x.len)));
}

fn sha256hex(bytes: []const u8) [64]u8 {
    var d = std.crypto.hash.sha2.Sha256.init(.{});
    d.update(bytes);
    var out: [32]u8 = undefined;
    d.final(&out);
    var hex: [64]u8 = undefined;
    const letters = "0123456789abcdef";
    for (out, 0..) |b, i| {
        hex[i * 2] = letters[b >> 4];
        hex[i * 2 + 1] = letters[b & 0xf];
    }
    return hex;
}

fn metaString(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

/// One block's parity: finiteness, cos + margin-acquitted argmax, and the rms term (block-level
/// AND per-row extremes — a per-row scale error is what cosine cannot see). Ported from our
/// in-tree parity_test.zig checkBlock.
fn checkBlock(a: std.mem.Allocator, tag: []const u8, ours: []const f32, reference: []const f32, rows: usize, vocab: usize, margins: []const f32) !void {
    _ = a;
    try testing.expectEqual(ours.len, reference.len);
    try testing.expectEqual(rows * vocab, ours.len);
    for (ours) |v| try testing.expect(std.math.isFinite(v));
    for (reference) |v| try testing.expect(std.math.isFinite(v));
    try testing.expectEqual(margins.len, rows);

    const ties = parity.Qwen4Ties{ .qsa_gap = null, .route_gap = null, .logit_margin = margins };
    const cmp = parity.qwen4CompareTied(tag, ours, reference, rows, vocab, 0, ties);
    std.debug.print("[ernie55 parity {s}] rows {d}: min_cos {d:.6}, argmax {d}/{d} decisive ({d} argmax-acquitted)\n", .{ tag, rows, cmp.min_cos, cmp.agree, cmp.decisive, rows - cmp.decisive });
    // Every DECISIVE row's argmax must agree — a top-token flip under the cos bar is a failure.
    try testing.expectEqual(cmp.decisive, cmp.agree);
    // Non-vacuity: the multi-row blocks must carry decisive rows; the single-row decode step may
    // legitimately acquit on its only row.
    if (rows > 1) try testing.expect(cmp.decisive > 0);
    try testing.expect(cmp.min_cos > MIN_COS);

    const r_ours = rmsOf(ours);
    const r_ref = rmsOf(reference);
    var min_ratio: f64 = std.math.inf(f64);
    var max_ratio: f64 = 0;
    var se: f64 = 0;
    for (0..rows) |r| {
        const o = ours[r * vocab ..][0..vocab];
        const rf = reference[r * vocab ..][0..vocab];
        const ratio = rmsOf(o) / (rmsOf(rf) + 1e-30);
        min_ratio = @min(min_ratio, ratio);
        max_ratio = @max(max_ratio, ratio);
        for (o, rf) |ov, rv| {
            const d = @as(f64, ov) - rv;
            se += d * d;
        }
    }
    const rel_err = @sqrt(se / @as(f64, @floatFromInt(ours.len))) / (r_ref + 1e-30);
    const ratio = r_ours / (r_ref + 1e-30);
    std.debug.print("[ernie55 parity {s}] rms ours {d:.4} ref {d:.4} ratio {d:.5} (per-row [{d:.5},{d:.5}]) rel_err {e:.3}\n", .{ tag, r_ours, r_ref, ratio, min_ratio, max_ratio, rel_err });
    try testing.expect(@abs(ratio - 1.0) < RMS_BAR);
    try testing.expect(@abs(min_ratio - 1.0) < RMS_BAR);
    try testing.expect(@abs(max_ratio - 1.0) < RMS_BAR);
}

test "ernie55 gpu: parity gate: the fixture's logits match the recorded LeanZero reference by cos AND rms" {
    // The default stream is NOT freed here (thread-local; a freed stream breaks the next test).
    const stream = try gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = fixture.default;
    const vocab: usize = g.vocab_size;

    const dir = try goldenDir(a);
    // The goldens must ALL be present before any block runs: a stale or partial set fails by name
    // here, never as an out-of-bounds read inside a comparison.
    const needed = [_][]const u8{
        "ids_130.bin", "logits_130.bin", "margins_130.bin",
        "ids_2200.bin", "logits_2200.bin", "margins_2200.bin",
        "decode_id.bin", "logits_step.bin", "margins_step.bin", "meta.json",
    };
    for (needed) |name| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch {
            std.debug.print("ernie55 parity gate: golden {s} missing — run tools/dump_fixtures.py (see this file's header) to record it against the LeanZero reference; no golden is fabricated.\n", .{path});
            return error.GoldenPending;
        };
    }

    // The fixture through the real parse + load.
    const pack = try fixture.fixturePack(a, &g);

    // The goldens were recorded against EXACTLY these fixture bytes: verify meta.json's shas
    // before comparing anything (a geometry or generator change since the recording fails here
    // by name, never as a silent mismatch against stale goldens).
    const meta_bytes = try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "meta.json" }));
    const meta = std.json.parseFromSlice(std.json.Value, a, meta_bytes, .{}) catch return error.BadGoldenMeta;
    const fix = meta.value.object.get("fixture") orelse return error.BadGoldenMeta;
    const want_cfg = metaString(fix.object.get("config_sha256") orelse return error.BadGoldenMeta) orelse return error.BadGoldenMeta;
    const want_st = metaString(fix.object.get("model_sha256") orelse return error.BadGoldenMeta) orelse return error.BadGoldenMeta;
    const got_cfg = sha256hex(pack.cfg);
    const got_st = sha256hex(pack.st);
    if (!std.mem.eql(u8, want_cfg, &got_cfg) or !std.mem.eql(u8, want_st, &got_st)) {
        std.debug.print("ernie55 parity gate: goldens are STALE — the fixture's bytes changed since they were recorded (meta config {s} != served {s}; model {s} != {s}); re-run tools/dump_fixtures.py and re-review.\n", .{ want_cfg, got_cfg, want_st, got_st });
        return error.StaleGolden;
    }

    var fx = try gpu_fixtures.load(a, stream, pack.cfg, pack.st);
    defer fx.deinit(a);

    // [130] the closed-group prompt, a fresh state.
    {
        const ids_bytes = try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "ids_130.bin" }));
        const ids = try i32Slice(a, ids_bytes);
        const ref = try f32Slice(a, try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "logits_130.bin" })));
        const margins = try f32Slice(a, try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "margins_130.bin" })));
        const ids_arr = c.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, c.MLX_INT32);
        var st = try state_mod.State.init(@intCast(fx.m.layers.len));
        var gr = ops.Graph.init(stream);
        defer gr.deinit();
        const out = try fx.m.run(&gr, ids_arr, 0, null, &st, true, null, null);
        const ours = try gpu_fixtures.readF32(a, out, stream);
        try checkBlock(a, "130", ours, ref, ids.len, vocab, margins);
    }

    // [2200] the indexer-gate prompt, then the decode step through the SAME slot state at 2200.
    {
        const ids_bytes = try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "ids_2200.bin" }));
        const ids = try i32Slice(a, ids_bytes);
        const ref = try f32Slice(a, try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "logits_2200.bin" })));
        const margins = try f32Slice(a, try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "margins_2200.bin" })));
        const ids_arr = c.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, c.MLX_INT32);
        var st = try state_mod.State.init(@intCast(fx.m.layers.len));
        var gr = ops.Graph.init(stream);
        defer gr.deinit();
        const out = try fx.m.run(&gr, ids_arr, 0, null, &st, true, null, null);
        st.pos = @intCast(ids.len);
        st.valid = true;
        st.evalAll(&.{});
        const ours = try gpu_fixtures.readF32(a, out, stream);
        try checkBlock(a, "2200", ours, ref, ids.len, vocab, margins);

        const dec_bytes = try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "decode_id.bin" }));
        const dec = try i32Slice(a, dec_bytes);
        const ref_step = try f32Slice(a, try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "logits_step.bin" })));
        const margins_step = try f32Slice(a, try readFileAlloc(a, try std.fs.path.join(a, &.{ dir, "margins_step.bin" })));
        const dec_arr = c.mlx_array_new_data(dec.ptr, &[_]c_int{ 1, 1 }, 2, c.MLX_INT32);
        var gr2 = ops.Graph.init(stream);
        defer gr2.deinit();
        const out_step = try fx.m.run(&gr2, dec_arr, @intCast(ids.len), null, &st, true, null, null);
        const ours_step = try gpu_fixtures.readF32(a, out_step, stream);
        try checkBlock(a, "step", ours_step, ref_step, 1, vocab, margins_step);
    }
    std.debug.print("[ernie55 parity] PASS: the fixture matches the recorded reference by cos AND rms at 130 / 2200 / decode\n", .{});
}
