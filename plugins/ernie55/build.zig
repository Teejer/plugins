//! Builds this plugin with the mlx-serve plugin kit: `zig build` writes zig-out/lib/libernie55.dylib.
//! - `zig build test`: the kit's MLX-free step over config.zig (and what it imports).
//! - `zig build mlx-free-test` (plugin.json's `test_step`): those and the plugin-rooted MLX-free
//!   tests — the fixture's own checks (parse, tensor coverage, byte counts, gate arithmetic), the
//!   policy and rope tests (the kit's step never reached rope.zig's).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: the GPU tests against the server's own MLX (the directory
//!   holding its libmlx.dylib and libmlxc.dylib), one process: the dense-vs-quant differential.
//!   The parity gate (parity_gate.zig) joins this step when its recorded goldens land — until then
//!   it compiles but is not in `gpu_filters`, and fails by name if run without them.
//! - `zig build check`: the dylib's root and the GPU tests analysed, nothing emitted (no MLX needed).
//! - `mlx-serve plugin check`: the conformance suite on the dylib's fixture — no `--model` needed.

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

/// The MLX-free test names `mlx-free-test` runs (the kit's `test` step joins it).
const mlx_free_filters = [_][]const u8{ "ernie55 config", "policy", "rope freqs", "ernie55 fixture" };

/// The GPU test names `gpu-test` runs: the dense-vs-quant differential and the reference-anchored
/// parity gate (its goldens: fixtures/golden/, recorded by tools/dump_fixtures.py).
const gpu_filters = [_][]const u8{ "ernie55 gpu: quant diff", "ernie55 gpu: parity gate" };

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "ernie55" });
    const root = lib.root_module.import_table.get("plugin").?;

    // The kit's `test` step plus the plugin-rooted MLX-free tests (the dylib's module graph, so the
    // fixture, config, policy and rope tests all run; the GPU tests compile but are filtered out,
    // and unresolved MLX symbols are fine because no GPU test runs here).
    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root, .filters = &mlx_free_filters });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run the MLX-free tests: the kit's and those rooted at the plugin");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);
    mlx_free.dependOn(&b.addRunArtifact(tests).step);

    // Analyse-only: the dylib and the GPU tests compile (and link against nothing), nothing runs.
    const check = b.step("check", "Analyse the plugin root and the GPU tests, emitting nothing");
    check.dependOn(&b.addLibrary(.{ .name = "ernie55-check", .linkage = .dynamic, .root_module = lib.root_module }).step);
    const gpu_check = b.addTest(.{ .name = "gpu-check", .root_module = gpuModule(b, root, null), .filters = &gpu_filters });
    gpu_check.linker_allow_shlib_undefined = true;
    check.dependOn(&gpu_check.step);

    // The fixture exporter the dump tool runs (MLX-free): the conformance pack written to a
    // directory, so the reference records goldens against exactly the bytes the gate serves.
    // (Defined before the gpu-test block: that one returns early without -Dmlx-lib.)
    const dump_exe = b.addExecutable(.{
        .name = "ernie55-dump-fixture",
        .root_module = b.createModule(.{
            .root_source_file = b.path("dump_fixture.zig"),
            .target = root.resolved_target,
            .optimize = .Debug,
            .imports = &.{.{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? }},
        }),
    });
    const dump_install = b.addInstallArtifact(dump_exe, .{});
    const dump_step = b.step("dump-fixture", "Build the fixture exporter (tools/dump_fixtures.py runs it)");
    dump_step.dependOn(&dump_exe.step);
    dump_step.dependOn(&dump_install.step);

    // The GPU tests on the Metal device, against the server's own MLX.
    const run_step = b.step("gpu-test", "Run the GPU tests: -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>");
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test)") orelse {
        run_step.dependOn(&b.addFail("gpu-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>").step);
        return;
    };
    const run = b.addRunArtifact(b.addTest(.{
        .name = "gpu-test",
        .root_module = gpuModule(b, root, mlx_lib),
        .filters = if (b.option([]const u8, "gpu-filter", "gpu-test: only the GPU tests whose names hold this text")) |f|
            b.dupeStrings(&.{f})
        else
            &gpu_filters,
    }));
    run_step.dependOn(&run.step);
}

/// The plugin root as a test module: the dylib's own imports, plus the server's MLX and its shims
/// (the kit's `testHost`) when `mlx_lib` names the server's staged MLX.
fn gpuModule(b: *std.Build, root: *std.Build.Module, mlx_lib: ?[]const u8) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
            .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
        },
    });
    if (mlx_lib) |dir| kit_build.testHost(b, mod, dir);
    return mod;
}
