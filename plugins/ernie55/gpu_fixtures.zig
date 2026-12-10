//! Shared helpers for the plugin's GPU tests (`quant_diff_test.zig`, `parity_gate.zig`): the
//! conformance fixture read through the real parse + a source, an F32 safetensors store over
//! in-memory bytes (manual header parse — the repo lint rule bans `mlx_load_safetensors` in plugin
//! code, and the kit reader is for packs on disk), an in-memory array-map source for the quantized
//! arms, and logit reads. No goldens live here.

const std = @import("std");
const c = @import("mlx_c");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const config_mod = @import("config.zig");
const model_mod = @import("model.zig");

/// An F32 safetensors file in memory (the fixture's `model.safetensors`), header parsed once.
pub const Store = struct {
    data: []const u8,
    json: std.json.Parsed(std.json.Value),

    pub fn open(a: std.mem.Allocator, bytes: []const u8) !Store {
        if (bytes.len < 8) return error.BadSafetensors;
        const hlen = std.mem.readInt(u64, bytes[0..8], .little);
        if (8 + hlen > bytes.len) return error.BadSafetensors;
        const json = try std.json.parseFromSlice(std.json.Value, a, bytes[8 .. 8 + hlen], .{});
        return .{ .data = bytes[8 + hlen ..], .json = json };
    }

    pub fn header(self: *const Store) std.json.ObjectMap {
        return self.json.value.object;
    }

    pub fn deinit(self: *Store) void {
        self.json.deinit();
    }
};

/// A pack source over `Store`: every tensor wrapped as F32 (the fixture is dense F32; missing names
/// come back empty, which `weights.fromSource` reads as "not present").
pub const MapSrc = struct {
    st: *const Store,

    pub fn tensor(self: MapSrc, name: []const u8) c.mlx_array {
        const v = self.st.header().get(name) orelse return c.mlx_array_new();
        const obj = v.object;
        const offs = obj.get("data_offsets").?.array;
        const start: usize = @intCast(offs.items[0].integer);
        const shp = obj.get("shape").?.array;
        var dims: [8]c_int = undefined;
        for (shp.items, 0..) |it, i| dims[i] = @intCast(it.integer);
        return c.mlx_array_new_data(self.st.data.ptr + start, &dims, @intCast(shp.items.len), c.MLX_FLOAT32);
    }
};

/// A pack source over an in-memory name -> array map (the quantized / dequantized-back arms): a
/// retained reference when present, empty (missing) otherwise.
pub const ArrayMapSrc = struct {
    map: *const std.StringHashMap(c.mlx_array),

    pub fn tensor(self: ArrayMapSrc, name: []const u8) c.mlx_array {
        const found = self.map.get(name) orelse return c.mlx_array_new();
        var r = c.mlx_array_new();
        _ = c.mlx_array_set(&r, found);
        return r;
    }
};

/// One loaded fixture: the parsed config, the tensor store and the model, all alive together.
pub const Fixture = struct {
    parsed: abi.Parsed,
    cfg: config_mod.Config,
    store: Store,
    m: model_mod.Model,

    pub fn deinit(self: *Fixture, a: std.mem.Allocator) void {
        config_mod.freeParsed(&self.parsed);
        self.store.deinit();
        _ = a;
    }
};

/// The fixture's config through the real parse (stub — the GPU tests need no generation defaults).
/// The caller frees with `config_mod.freeParsed`.
pub fn parseConfig(cfg_text: []const u8) !abi.Parsed {
    const files = [_]kit.sdk.fixture.File{.{ .name = "config.json", .bytes = cfg_text }};
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    var parsed: abi.Parsed = .{};
    if (!config_mod.parse(&mem.packDir(), abi.Str.of(cfg_text), .{}, null, true, &parsed).isOk())
        return error.FixtureParseRefused;
    return parsed;
}

/// The fixture's bytes through the real path: parse (stub) then `model_mod.load` over the F32 store.
pub fn load(a: std.mem.Allocator, stream: c.mlx_stream, cfg_text: []const u8, st_bytes: []const u8) !Fixture {
    var parsed = try parseConfig(cfg_text);
    errdefer config_mod.freeParsed(&parsed);
    const cfg = config_mod.of(&parsed).*;
    var store = try Store.open(a, st_bytes);
    errdefer store.deinit();
    const m = try model_mod.load(cfg, MapSrc{ .st = &store }, stream);
    return .{ .parsed = parsed, .cfg = cfg, .store = store, .m = m };
}

/// The fixture's logits as f32 (evaluated, copied). Local over the `c` module: the kit's parity
/// helpers speak the kit's own mlx type, and this plugin's code is all `c.mlx_*`.
pub fn readF32(a: std.mem.Allocator, arr: c.mlx_array, stream: c.mlx_stream) ![]f32 {
    var f = c.mlx_array_new();
    defer _ = c.mlx_array_free(f);
    if (c.mlx_astype(&f, arr, c.MLX_FLOAT32, stream) != 0) return error.MlxCallFailed;
    if (c.mlx_array_eval(f) != 0) return error.MlxCallFailed;
    const n = c.mlx_array_size(f);
    const out = try a.alloc(f32, n);
    @memcpy(out, c.mlx_array_data_float32(f)[0..n]);
    return out;
}
