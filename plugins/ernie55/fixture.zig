//! The tiny conformance fixture: a seeded, fully determined pack in the tensor layout the loader binds
//! (PR #79 comment 7571703611 — the authoritative spec), built in memory so `conformanceFixture` needs
//! no committed pack. Both layer kinds (HCA at ratio 128, DSA at -2), dense F32, multimax head on,
//! YaRN rope on, and HEADLESS: no `dspark.*` tensors and no dspark config keys, so the loader takes
//! its no-draft-head path (`model.zig` `loadDspark` returns null when `dspark.layers.0.attn_norm`
//! is absent) — the Base-refusal-path fixture for free.
//!
//! GEOMETRY IS PARAMETERIZED (decision D1, pending): `Geometry` below is the one place to change.
//! `default` is the recommended middle ground — the geometry-locked keys at their real values
//! (head_dim 512, ratios [128,128,128,-2], window 128, index_topk 2048, index_head_dim 128,
//! kv_lora 512, nope 192 / rope 64 / v 256, YaRN rope_scaling, hc_mult 4, first_k_dense_replace 1)
//! with the WIDTH keys reduced (hidden, heads, q/o lora, moe widths, experts, vocab, 4 layers),
//! which keeps the fixture in the tens of MB. The strict alternative (reduce layers/experts/vocab
//! only, real widths) measures ~1 GB and stays a generated deep oracle, not this fixture.
//!
//! The values are seeded per tensor NAME (Wyhash of the name), so every run rebuilds the identical
//! pack — the golden logits the parity gate compares against are recorded once (by the dump tool,
//! against the LeanZero reference) for exactly these bytes.

const std = @import("std");
const kit = @import("mlx_serve");
const fixture_sdk = kit.sdk.fixture;
const abi = kit.abi.plugin;
pub const config = @import("config.zig");

// ── D1: geometry — the ONE place to change when the geometry is confirmed ──

pub const Geometry = struct {
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    head_dim: u32,
    q_lora_rank: u32,
    o_groups: u32,
    o_lora_rank: u32,
    sliding_window: u32,
    compress_ratios: []const i32,
    hc_mult: u32,
    hc_sinkhorn_iters: u32,
    hc_eps: f32,
    moe_intermediate_size: u32,
    moe_latent_size: u32,
    n_routed_experts: u32,
    n_shared_experts: u32,
    num_experts_per_tok: u32,
    first_k_dense_replace: u32,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    activation_situ_beta: f32,
    activation_situ_linear_beta: f32,
    mla_num_heads: u32,
    mla_kv_lora_rank: u32,
    mla_qk_nope_head_dim: u32,
    mla_qk_rope_head_dim: u32,
    mla_v_head_dim: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    index_topk: u32,
    rope_theta: f32,
    compress_rope_theta: f32,
    max_position_embeddings: u64,
    yarn_factor: f32,
    yarn_orig_max: u32,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    rms_norm_eps: f32 = 1e-6,

    pub fn isDsa(self: *const Geometry, i: u32) bool {
        return i < self.compress_ratios.len and self.compress_ratios[i] <= 0;
    }

    /// The VHA rank: the LeanZero reference hardcodes rank 1 (`VHAPostMix(n_heads, 1)`, U/V
    /// `[heads, 1]` — a rank-1 head mix), and the spec's "r free" holds only for the plugin
    /// (its einsum reads r from the tensor). The fixture emits the reference's rank-1 shape.
    pub fn vhaRank(self: *const Geometry, is_dsa: bool) u32 {
        _ = self;
        _ = is_dsa;
        return 1;
    }

    /// config.json over these dims — every key the plugin's `Raw` reads, at values inside its bounds
    /// and its IMPLEMENTED_SWITCHES table. No dspark keys: the pack loads headless.
    pub fn configJson(self: *const Geometry, a: std.mem.Allocator) ![]u8 {
        var list: std.ArrayList(u8) = .empty;
        const cat = struct {
            fn f(l: *std.ArrayList(u8), al: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
                try l.appendSlice(al, try std.fmt.allocPrint(al, fmt, args));
            }
        }.f;
        try list.appendSlice(a, "{\"model_type\":\"ernie5_5_moe\",");
        try cat(&list, a, "\"vocab_size\":{d},\"hidden_size\":{d},\"intermediate_size\":{d},", .{ self.vocab_size, self.hidden_size, self.intermediate_size });
        try cat(&list, a, "\"num_hidden_layers\":{d},\"num_attention_heads\":{d},\"head_dim\":{d},", .{ self.num_hidden_layers, self.num_attention_heads, self.head_dim });
        try cat(&list, a, "\"rms_norm_eps\":{e},\"rope_theta\":{e},\"compress_rope_theta\":{e},", .{ self.rms_norm_eps, self.rope_theta, self.compress_rope_theta });
        try cat(&list, a, "\"max_position_embeddings\":{d},", .{self.max_position_embeddings});
        // The "type" key: the LeanZero reference enables YaRN only when rope_scaling names it
        // (DeepseekV4RoPE reads type/rope_type); the plugin's Raw ignores the key and YaRN-es on
        // the factor alone — without it the two would run different ropes on this same config.
        try cat(&list, a, "\"rope_scaling\":{{\"type\":\"yarn\",\"factor\":{e},\"original_max_position_embeddings\":{d},\"beta_fast\":{e},\"beta_slow\":{e}}},", .{ self.yarn_factor, self.yarn_orig_max, self.yarn_beta_fast, self.yarn_beta_slow });
        try cat(&list, a, "\"q_lora_rank\":{d},\"o_groups\":{d},\"o_lora_rank\":{d},\"sliding_window\":{d},", .{ self.q_lora_rank, self.o_groups, self.o_lora_rank, self.sliding_window });
        try cat(&list, a, "\"compress_ratios\":[", .{});
        for (self.compress_ratios[0..self.num_hidden_layers], 0..) |r, i| try cat(&list, a, "{s}{d}", .{ if (i == 0) "" else ",", r });
        try cat(&list, a, "],", .{});
        try cat(&list, a, "\"hc_mult\":{d},\"hc_sinkhorn_iters\":{d},\"hc_eps\":{e},", .{ self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps });
        try cat(&list, a, "\"moe_intermediate_size\":{d},\"moe_latent_size\":{d},\"n_routed_experts\":{d},\"n_shared_experts\":{d},", .{ self.moe_intermediate_size, self.moe_latent_size, self.n_routed_experts, self.n_shared_experts });
        try cat(&list, a, "\"num_experts_per_tok\":{d},\"first_k_dense_replace\":{d},", .{ self.num_experts_per_tok, self.first_k_dense_replace });
        try cat(&list, a, "\"norm_topk_prob\":{},\"routed_scaling_factor\":{e},", .{ self.norm_topk_prob, self.routed_scaling_factor });
        try cat(&list, a, "\"activation_situ_beta\":{e},\"activation_situ_linear_beta\":{e},", .{ self.activation_situ_beta, self.activation_situ_linear_beta });
        try cat(&list, a, "\"hybrid_mla_num_attention_heads\":{d},\"hybrid_mla_kv_lora_rank\":{d},", .{ self.mla_num_heads, self.mla_kv_lora_rank });
        try cat(&list, a, "\"hybrid_mla_qk_nope_head_dim\":{d},\"hybrid_mla_qk_rope_head_dim\":{d},\"hybrid_mla_v_head_dim\":{d},", .{ self.mla_qk_nope_head_dim, self.mla_qk_rope_head_dim, self.mla_v_head_dim });
        try cat(&list, a, "\"index_n_heads\":{d},\"index_head_dim\":{d},\"index_topk\":{d},", .{ self.index_n_heads, self.index_head_dim, self.index_topk });
        try cat(&list, a, "\"tie_word_embeddings\":false,\"multimax\":\"lm_head\",", .{});
        try cat(&list, a, "\"bos_token_id\":1,\"eos_token_id\":2,", .{});
        // The reference port's IMPLEMENTED_SWITCHES at the values this plugin implements (config.zig refuseSwitches).
        try list.appendSlice(a, "\"hidden_act\":\"situ\",\"scoring_func\":\"sigmoid\",\"topk_method\":\"noaux_tc\",\"n_group\":1,\"topk_group\":1,\"routed_scaling_factor_learnable\":true}");
        return list.toOwnedSlice(a);
    }
};

/// D1 default — the recommended middle ground (see the module doc). Changing this struct is the
/// whole of the geometry decision; the tests below assert the gate arithmetic still holds for it.
pub const default: Geometry = .{
    .vocab_size = 64,
    .hidden_size = 256,
    .intermediate_size = 128,
    .num_hidden_layers = 4,
    .num_attention_heads = 4,
    .head_dim = 512,
    .q_lora_rank = 128,
    .o_groups = 2,
    .o_lora_rank = 128,
    .sliding_window = 128,
    .compress_ratios = &.{ 128, 128, 128, -2 },
    .hc_mult = 4,
    .hc_sinkhorn_iters = 20,
    .hc_eps = 1e-6,
    .moe_intermediate_size = 128,
    .moe_latent_size = 128,
    .n_routed_experts = 8,
    .n_shared_experts = 1,
    .num_experts_per_tok = 8,
    .first_k_dense_replace = 1,
    .norm_topk_prob = true,
    .routed_scaling_factor = 3.0,
    .activation_situ_beta = 4.0,
    .activation_situ_linear_beta = 25.0,
    .mla_num_heads = 4,
    .mla_kv_lora_rank = 512,
    .mla_qk_nope_head_dim = 192,
    .mla_qk_rope_head_dim = 64,
    .mla_v_head_dim = 256,
    .index_n_heads = 4,
    .index_head_dim = 128,
    .index_topk = 2048,
    .rope_theta = 8000000.0,
    .compress_rope_theta = 160000.0,
    .max_position_embeddings = 1048576,
    .yarn_factor = 16.0,
    .yarn_orig_max = 65536,
};

/// The parity gate's prompt lengths, chosen for the geometry-locked keys: 130 forms a closed HCA
/// group at ratio 128 (floor(130/128) >= 1); 2200 crosses the DSA indexer gate (topk 2048 +
/// window 128 = 2176). A geometry change that moves topk/window must re-derive these (the test
/// below fails loudly instead of letting a stale pair pass vacuously).
pub const prompt_short: usize = 130;
pub const prompt_long: usize = 2200;

// ── tensors ──

/// One fixture tensor's init role: the draw is seeded per NAME and scaled per role so the random
/// model stays conditioned (the dump script's init_param roles: norms near 1, projections
/// fan-in-scaled, VHA near-identity, the rest small).
pub const Role = enum {
    norm,
    projection,
    vha,
    sink,
    ape,
    hc_fn,
    hc_base,
    hc_scale,
    multimax_ranges,
    multimax_ts,
    router,
    router_scale,
    router_bias,
    k_norm_bias,
};

pub const TensorSpec = struct {
    name: []const u8,
    shape: []const u64,
    role: Role,

    pub fn count(self: TensorSpec) u64 {
        var n: u64 = 1;
        for (self.shape) |d| n *= d;
        return n;
    }
};

pub fn seedOf(name: []const u8) u64 {
    return std.hash.Wyhash.hash(0, name);
}

/// The f32 values of one spec: seeded per name, shaped by role. Both the in-Zig fixture and (through
/// the exported pack) the recorded goldens see exactly these bytes.
pub fn tensorData(a: std.mem.Allocator, spec: TensorSpec) ![]f32 {
    const n = spec.count();
    const base = try fixture_sdk.randomF32(a, seedOf(spec.name), @intCast(n), 1.0);
    defer a.free(base);
    const out = try a.alloc(f32, @intCast(n));
    const fan_in: f64 = if (spec.shape.len > 0 and spec.shape[spec.shape.len - 1] > 0)
        @floatFromInt(spec.shape[spec.shape.len - 1])
    else
        1.0;
    for (base, 0..) |v, i| {
        out[i] = switch (spec.role) {
            .norm => 1.0 + 0.05 * v,
            .projection, .router => @floatCast(0.02 * v / @sqrt(fan_in)),
            .vha => 0.02 * v, // rank-1 U/V: a small head-shared mix (the reference's default is zeros)
            .sink, .ape, .router_bias, .k_norm_bias => 0.1 * v,
            .hc_fn => 0.02 * v,
            .hc_base => 0.5 + 0.1 * v,
            .hc_scale, .router_scale => 1.0 + 0.1 * v,
            .multimax_ranges => 0.5 * v,
            .multimax_ts => 0.05 * v,
        };
    }
    return out;
}

const Builder = struct {
    a: std.mem.Allocator,
    list: std.ArrayList(TensorSpec) = .empty,

    fn add(self: *Builder, name: []const u8, shape: []const u64, role: Role) !void {
        try self.list.append(self.a, .{
            .name = try self.a.dupe(u8, name),
            .shape = try self.a.dupe(u64, shape),
            .role = role,
        });
    }
};

/// Every tensor the loader binds for a headless trunk, in the spec's layout (PR #79 comment
/// 7571703611), at `g`'s geometry. No `dspark.*`: the pack loads headless.
pub fn trunkTensors(a: std.mem.Allocator, g: *const Geometry) ![]TensorSpec {
    var b = Builder{ .a = a };
    const h = g.hidden_size;
    const v = g.vocab_size;
    const hc = g.hc_mult;
    const mix = (2 + hc) * hc;
    var nb: [256]u8 = undefined;

    try b.add("model.embed_tokens.weight", &.{ v, h }, .projection);
    try b.add("model.norm.weight", &.{h}, .norm);
    try b.add("model.hc_head.fn", &.{ hc, hc * h }, .hc_fn);
    try b.add("model.hc_head.base", &.{hc}, .hc_base);
    try b.add("model.hc_head.scale", &.{1}, .hc_scale);
    try b.add("lm_head.weight", &.{ v, h }, .projection);
    try b.add("multimax_ranges", &.{4}, .multimax_ranges);
    try b.add("multimax_ts", &.{4}, .multimax_ts);

    for (0..g.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        try b.add(try std.fmt.bufPrint(&nb, "model.layers.{d}.attn_norm.weight", .{l}), &.{h}, .norm);
        try b.add(try std.fmt.bufPrint(&nb, "model.layers.{d}.ffn_norm.weight", .{l}), &.{h}, .norm);
        inline for (.{ "attn_hc", "ffn_hc" }) |part| {
            try b.add(try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}.fn", .{ l, part }), &.{ mix, hc * h }, .hc_fn);
            try b.add(try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}.base", .{ l, part }), &.{mix}, .hc_base);
            try b.add(try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}.scale", .{ l, part }), &.{3}, .hc_scale);
        }
        if (g.isDsa(l)) try appendDsa(&b, &nb, g, l) else try appendHca(&b, &nb, g, l);
        try appendFfn(&b, &nb, g, l);
    }
    return b.list.toOwnedSlice(a);
}

fn appendHca(b: *Builder, nb: []u8, g: *const Geometry, l: u32) !void {
    const hd = g.head_dim;
    const nh = g.num_attention_heads;
    const ql = g.q_lora_rank;
    const h = g.hidden_size;
    const r = g.vhaRank(false);
    const ratio: u64 = @intCast(g.compress_ratios[l]);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.wq_a.weight", .{l}), &.{ ql, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.q_norm.weight", .{l}), &.{ql}, .norm);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.wq_b.weight", .{l}), &.{ nh * hd, ql }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.wkv.weight", .{l}), &.{ hd, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.kv_norm.weight", .{l}), &.{hd}, .norm);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.wo_a.weight", .{l}), &.{ g.o_groups, g.o_lora_rank, (nh / g.o_groups) * hd }, .projection);
    // wo_b/o_gate take the GROUPED width OG*OL, not NH*HD: wo_a's output is [.., OG, L, OL], the
    // transpose+flatten makes it [.., OG*OL], and o_gate multiplies it elementwise (attn.zig
    // outProjOps). The spec's "[NH*HD, QL]" / "[H, OL]" lines are wrong — the real packs agree
    // with the code (BASE layer 0: gate_proj [8192, ..] = [OG*OL, QL], o_proj [4096, ..] = [H, OG*OL]).
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.wo_b.weight", .{l}), &.{ h, g.o_groups * g.o_lora_rank }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.o_gate.weight", .{l}), &.{ g.o_groups * g.o_lora_rank, ql }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.attn_sink", .{l}), &.{nh}, .sink);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.vha.U", .{l}), &.{ nh, r }, .vha);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.vha.V", .{l}), &.{ nh, r }, .vha);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.compressor.wkv.weight", .{l}), &.{ hd, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.compressor.wgate.weight", .{l}), &.{ hd, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.compressor.ape", .{l}), &.{ ratio, hd }, .ape);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.compressor.norm.weight", .{l}), &.{hd}, .norm);
}

fn appendDsa(b: *Builder, nb: []u8, g: *const Geometry, l: u32) !void {
    const ql = g.q_lora_rank;
    const h = g.hidden_size;
    const mh = g.mla_num_heads;
    const kv = g.mla_kv_lora_rank;
    const qn = g.mla_qk_nope_head_dim;
    const qp = g.mla_qk_rope_head_dim;
    const vh = g.mla_v_head_dim;
    const ih = g.index_n_heads;
    const idi = g.index_head_dim;
    const r = g.vhaRank(true);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.q_a_proj.weight", .{l}), &.{ ql, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.q_a_layernorm.weight", .{l}), &.{ql}, .norm);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.q_b_proj.weight", .{l}), &.{ mh * (qn + qp), ql }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.kv_a_proj_with_mqa.weight", .{l}), &.{ kv + qp, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.kv_a_layernorm.weight", .{l}), &.{kv}, .norm);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.embed_q.weight", .{l}), &.{ mh, kv, qn }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.unembed_out.weight", .{l}), &.{ mh, vh, kv }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.o_proj.weight", .{l}), &.{ h, mh * vh }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.o_gate.weight", .{l}), &.{ mh * vh, ql }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.attn_sink", .{l}), &.{mh}, .sink);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.vha.U", .{l}), &.{ mh, r }, .vha);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.vha.V", .{l}), &.{ mh, r }, .vha);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.indexer.wq_b.weight", .{l}), &.{ ih * idi, ql }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.indexer.wk.weight", .{l}), &.{ idi, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.indexer.weights_proj.weight", .{l}), &.{ ih, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.indexer.k_norm.weight", .{l}), &.{idi}, .norm);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.attn.indexer.k_norm.bias", .{l}), &.{idi}, .k_norm_bias);
}

fn appendFfn(b: *Builder, nb: []u8, g: *const Geometry, l: u32) !void {
    const h = g.hidden_size;
    const i_size = g.intermediate_size;
    if (l < g.first_k_dense_replace) {
        try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.gate_proj.weight", .{l}), &.{ i_size, h }, .projection);
        try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.up_proj.weight", .{l}), &.{ i_size, h }, .projection);
        try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.down_proj.weight", .{l}), &.{ h, i_size }, .projection);
        return;
    }
    const e = g.n_routed_experts;
    const mi = g.moe_intermediate_size;
    const ml = g.moe_latent_size;
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.gate.weight", .{l}), &.{ 2 * e, h }, .router);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.gate.routed_scaling_factor_param", .{l}), &.{e}, .router_scale);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.e_score_correction_bias", .{l}), &.{e}, .router_bias);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.latent_norm.weight", .{l}), &.{ml}, .norm);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.fc1_latent_proj.weight", .{l}), &.{ ml, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.fc2_latent_proj.weight", .{l}), &.{ h, ml }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.switch_mlp.gate_proj.weight", .{l}), &.{ e, mi, ml }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.switch_mlp.up_proj.weight", .{l}), &.{ e, mi, ml }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.switch_mlp.down_proj.weight", .{l}), &.{ e, ml, mi }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.shared_experts.gate_proj.weight", .{l}), &.{ i_size, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.shared_experts.up_proj.weight", .{l}), &.{ i_size, h }, .projection);
    try b.add(try std.fmt.bufPrint(nb, "model.layers.{d}.ffn.shared_experts.down_proj.weight", .{l}), &.{ h, i_size }, .projection);
}

pub const generation_config_json = "{\"temperature\":0.6}";

/// The tiny pack the conformance suite runs: config + generation config + one F32 safetensors,
/// all built in memory from `default`'s geometry.
pub fn conformanceFixture(a: std.mem.Allocator) !fixture_sdk.Fixture {
    const pack = try fixturePack(a, &default);
    return .{ .files = try a.dupe(fixture_sdk.File, &.{
        .{ .name = "config.json", .bytes = pack.cfg },
        .{ .name = "generation_config.json", .bytes = generation_config_json },
        .{ .name = "model.safetensors", .bytes = pack.st },
    }) };
}

/// The fixture's files as (config text, safetensors bytes) — what the GPU tests load through the
/// real parse + source path.
pub fn fixturePack(a: std.mem.Allocator, g: *const Geometry) !struct { cfg: []const u8, st: []const u8 } {
    const cfg = try g.configJson(a);
    const specs = try trunkTensors(a, g);
    var tensors = try a.alloc(fixture_sdk.Tensor, specs.len);
    for (specs, 0..) |s, i| tensors[i] = .{ .name = s.name, .shape = s.shape, .data = try tensorData(a, s) };
    return .{ .cfg = cfg, .st = try fixture_sdk.safetensors(a, tensors) };
}

// ── tests (MLX-free) ──

const testing = std.testing;

test "ernie55 fixture: the fixture config parses (full parse) and both layer kinds resolve" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = default;
    const cfg = try g.configJson(a);
    const files = [_]fixture_sdk.File{
        .{ .name = "config.json", .bytes = cfg },
        .{ .name = "generation_config.json", .bytes = generation_config_json },
    };
    const mem: fixture_sdk.MemDir = .{ .files = &files };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), abi.Str.of(cfg), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    const c = config.of(&p);
    try testing.expectEqual(@as(u32, g.num_hidden_layers), c.num_hidden_layers);
    // Both layer kinds: HCA at ratio 128, DSA at -2 (the last layer).
    try testing.expect(!c.isDsa(0) and !c.isDsa(1) and !c.isDsa(2));
    try testing.expect(c.isDsa(3));
    try testing.expectEqual(@as(i32, 128), c.compress_ratios[0]);
    try testing.expectEqual(@as(i32, -2), c.compress_ratios[3]);
    // The YaRN block round-trips through parse (rope.zig's YaRN path is exercised, not skipped).
    try testing.expectApproxEqAbs(@as(f32, g.yarn_factor), c.rope_factor, 1e-6);
    try testing.expectEqual(@as(u32, g.yarn_orig_max), c.rope_original_max);
    try testing.expectApproxEqAbs(@as(f32, 32.0), c.rope_beta_fast, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), c.rope_beta_slow, 1e-6);
    // The multimax head is on (the fixture carries its tensors).
    try testing.expect(c.uses_multimax);
    // Headless: no dspark.
    try testing.expectEqual(@as(u32, 0), c.dspark_block_size);
    try testing.expectEqual(@as(usize, 0), c.dspark_target_layer_ids.len);
    // generation_config.json merged by the full parse.
    try testing.expectApproxEqAbs(@as(f32, 0.6), p.shell.gen.temperature, 1e-6);
}

/// The spec's names, duped into `a`: the list holds slices, and the scratch buffer behind them is
/// reused by every next bufPrint — storing it directly would alias (the builder dupes; so must this).
fn expectAdd(list: *std.ArrayList([]const u8), a: std.mem.Allocator, name: []const u8) !void {
    try list.append(a, try a.dupe(u8, name));
}

test "ernie55 fixture: every tensor the spec names is present at the spec's shape" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = default;
    const specs = try trunkTensors(a, &g);
    // The spec's template (PR #79 comment 7571703611), transcribed independently of the builder:
    // 8 globals + 8 per layer + HCA 15 / DSA 17 per attention kind + dense FFN 3 / MoE FFN 12.
    var expected: std.ArrayList([]const u8) = .empty;
    var nb: [256]u8 = undefined;
    try expected.append(a, "model.embed_tokens.weight");
    try expected.append(a, "model.norm.weight");
    try expected.append(a, "model.hc_head.fn");
    try expected.append(a, "model.hc_head.base");
    try expected.append(a, "model.hc_head.scale");
    try expected.append(a, "lm_head.weight");
    try expected.append(a, "multimax_ranges");
    try expected.append(a, "multimax_ts");
    for (0..g.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.attn_norm.weight", .{l}));
        try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.ffn_norm.weight", .{l}));
        inline for (.{ "attn_hc", "ffn_hc" }) |part| {
            try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}.fn", .{ l, part }));
            try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}.base", .{ l, part }));
            try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}.scale", .{ l, part }));
        }
        if (g.isDsa(l)) {
            inline for (.{
                "q_a_proj.weight",                 "q_a_layernorm.weight",
                "q_b_proj.weight",                "kv_a_proj_with_mqa.weight",
                "kv_a_layernorm.weight",          "embed_q.weight",
                "unembed_out.weight",             "o_proj.weight",
                "o_gate.weight",                  "attn_sink",
                "vha.U",                          "vha.V",
                "indexer.wq_b.weight",            "indexer.wk.weight",
                "indexer.weights_proj.weight",    "indexer.k_norm.weight",
                "indexer.k_norm.bias",
            }) |suf| {
                try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.attn." ++ suf, .{l}));
            }
        } else {
            inline for (.{
                "wq_a.weight",                 "q_norm.weight",
                "wq_b.weight",                 "wkv.weight",
                "kv_norm.weight",              "wo_a.weight",
                "wo_b.weight",                 "o_gate.weight",
                "attn_sink",                   "vha.U",
                "vha.V",                       "compressor.wkv.weight",
                "compressor.wgate.weight",     "compressor.ape",
                "compressor.norm.weight",
            }) |suf| {
                try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.attn." ++ suf, .{l}));
            }
        }
        if (l < g.first_k_dense_replace) {
            inline for (.{ "gate_proj.weight", "up_proj.weight", "down_proj.weight" }) |suf| {
                try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.ffn." ++ suf, .{l}));
            }
        } else {
            inline for (.{
                "gate.weight",                   "gate.routed_scaling_factor_param",
                "e_score_correction_bias",       "latent_norm.weight",
                "fc1_latent_proj.weight",        "fc2_latent_proj.weight",
                "switch_mlp.gate_proj.weight",   "switch_mlp.up_proj.weight",
                "switch_mlp.down_proj.weight",   "shared_experts.gate_proj.weight",
                "shared_experts.up_proj.weight", "shared_experts.down_proj.weight",
            }) |suf| {
                try expectAdd(&expected, a, try std.fmt.bufPrint(&nb, "model.layers.{d}.ffn." ++ suf, .{l}));
            }
        }
    }
    try testing.expectEqual(expected.items.len, specs.len);
    var seen = std.StringHashMap(void).init(a);
    for (specs) |s| try seen.put(s.name, {});
    for (expected.items) |name| {
        if (!seen.contains(name)) return error.TestUnexpectedResult; // a spec name the builder dropped
    }
    // No dspark tensors: the pack loads headless.
    for (specs) |s| {
        if (std.mem.startsWith(u8, s.name, "dspark.")) return error.TestUnexpectedResult;
    }
    // Shapes: every spec's count is positive; the VHA rank is the head count (identity init).
    for (specs) |s| {
        try testing.expect(s.count() > 0);
        if (std.mem.endsWith(u8, s.name, "vha.U") or std.mem.endsWith(u8, s.name, "vha.V")) {
            try testing.expect(s.shape[1] == g.vhaRank(false));
        }
    }
}

test "ernie55 fixture: the safetensors byte count matches the spec" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = default;
    const specs = try trunkTensors(a, &g);
    var tensors = try a.alloc(fixture_sdk.Tensor, specs.len);
    var want: u64 = 0;
    for (specs, 0..) |s, i| {
        tensors[i] = .{ .name = s.name, .shape = s.shape, .data = try tensorData(a, s) };
        want += s.count() * 4;
    }
    const st = try fixture_sdk.safetensors(a, tensors);
    const hdr_len = std.mem.readInt(u64, st[0..8], .little);
    try testing.expectEqual(@as(usize, @intCast(8 + hdr_len + want)), st.len);
}

test "ernie55 fixture: the gate arithmetic holds at the fixture geometry" {
    const g = default;
    // The long prompt must cross the DSA indexer gate (total > topk + window); the short one must
    // form a closed HCA group at the ratio. A geometry change that invalidates either fails here.
    try testing.expect(prompt_long > g.index_topk + g.sliding_window);
    var ratio: u64 = 0;
    for (g.compress_ratios[0..g.num_hidden_layers]) |r| if (r > 0) {
        ratio = @intCast(r);
        break;
    };
    try testing.expect(ratio > 0);
    try testing.expect(prompt_short / ratio >= 1);
}
