//! Writes the conformance fixture's pack to a directory — the EXACT bytes `parity_gate.zig` serves
//! (fixture.zig's seeded, deterministic generator) — so `tools/dump_fixtures.py` can record the
//! LeanZero reference's goldens against them and the gate can verify the goldens still match the
//! fixture it serves (meta.json carries the two sha256s). MLX-free.
//!
//!   zig build dump-fixture
//!   ./zig-out/bin/ernie55-dump-fixture <out-dir>

const std = @import("std");
const fixture = @import("fixture.zig");

pub fn main(init: std.process.Init) !void {
    var arena = std.heap.ArenaAllocator.init(init.gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const dir = blk: {
        var it = std.process.Args.Iterator.init(init.minimal.args);
        defer it.deinit();
        _ = it.next(); // argv[0]
        if (it.next()) |d| break :blk d;
        std.debug.print("usage: ernie55-dump-fixture <out-dir>\n", .{});
        std.process.exit(2);
    };
    var out = try std.Io.Dir.cwd().createDirPathOpen(init.io, dir, .{});
    defer out.close(init.io);

    const pack = try fixture.fixturePack(a, &fixture.default);
    try std.Io.Dir.writeFile(out, init.io, .{ .sub_path = "config.json", .data = pack.cfg });
    try std.Io.Dir.writeFile(out, init.io, .{ .sub_path = "model.safetensors", .data = pack.st });
    std.debug.print("dump-fixture: {s}/config.json {d} bytes sha256={s}\n", .{ dir, pack.cfg.len, sha256hex(pack.cfg) });
    std.debug.print("dump-fixture: {s}/model.safetensors {d} bytes sha256={s}\n", .{ dir, pack.st.len, sha256hex(pack.st) });
}

fn sha256hex(bytes: []const u8) [64]u8 {
    var d = std.crypto.hash.sha2.Sha256.init(.{});
    d.update(bytes);
    var out: [32]u8 = undefined;
    var hex: [64]u8 = undefined;
    d.final(&out);
    const letters = "0123456789abcdef";
    for (out, 0..) |b, i| {
        hex[i * 2] = letters[b >> 4];
        hex[i * 2 + 1] = letters[b & 0xf];
    }
    return hex;
}
