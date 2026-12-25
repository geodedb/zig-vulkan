// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Tests with fake compilers, which are shell scripts, and with the real ones
//! where they are installed

const std = @import("std");
const builtin = @import("builtin");
const fake = @import("../testing/fake_commands.zig");
const glsl = @import("glsl.zig");
const validation = @import("validation.zig");

const CompileError = glsl.CompileError;
const testing = std.testing;
const add_one =
    \\layout(local_size_x = 1) in;
    \\layout(binding = 0) buffer Data { uint data[]; };
    \\void main() { data[gl_GlobalInvocationID.x] += STEP + EXTRA; }
;

/// A compiler that writes its arguments and its source into its directory
const FakeCompiler = struct {
    tmp: testing.TmpDir,
    dir: []const u8,
    path: []const u8,

    const copy_module = "cp \"$dir/module\" \"$out\"";

    /// `action` is shell code; $dir is the directory, $out the output file.
    fn init(comptime action: []const u8) !FakeCompiler {
        if (builtin.os.tag == .windows) return error.SkipZigTest;
        var tmp = testing.tmpDir(.{ .iterate = true });
        errdefer tmp.cleanup();
        const script =
            \\#!/bin/sh
            \\dir=$(dirname "$0")
            \\echo run >> "$dir/runs"
            \\: > "$dir/arguments"
            \\for argument in "$@"; do
            \\  [ "$previous" = "-o" ] || [ "$previous" = "-Fo" ] && out=$argument
            \\  previous=$argument
            \\  echo "$argument" >> "$dir/arguments"
            \\done
            \\cp "$previous" "$dir/source"
            \\
        ++ action ++ "\n";
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "module", .data = std.mem.sliceAsBytes(&fake.spirv) });
        try tmp.dir.writeFile(testing.io, .{
            .sub_path = "compiler",
            .data = script,
            .flags = .{ .permissions = .fromMode(0o755) },
        });
        const dir = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        errdefer testing.allocator.free(dir);
        return .{ .tmp = tmp, .dir = dir, .path = try std.fmt.allocPrint(testing.allocator, "{s}/compiler", .{dir}) };
    }

    fn deinit(self: *FakeCompiler) void {
        self.tmp.cleanup();
        testing.allocator.free(self.dir);
        testing.allocator.free(self.path);
    }

    fn expectFile(self: *FakeCompiler, name: []const u8, expected: []const u8) !void {
        const actual = try self.tmp.dir.readFileAlloc(testing.io, name, testing.allocator, .unlimited);
        defer testing.allocator.free(actual);
        // The names of the temporary files, at the end, differ each time.
        try testing.expectEqualStrings(expected, actual[0..@min(expected.len, actual.len)]);
    }

    fn runs(self: *FakeCompiler) !usize {
        const text = self.tmp.dir.readFileAlloc(testing.io, "runs", testing.allocator, .unlimited) catch return 0;
        defer testing.allocator.free(text);
        return std.mem.count(u8, text, "\n");
    }
};

const defines = [_]glsl.Define{ .{ .name = "STEP", .value = "1" }, .{ .name = "EXTRA", .value = "2" }, .{ .name = "FLAG" } };

test "ENG-8270 every option reaches glslc" {
    var compiler = try FakeCompiler.init(FakeCompiler.copy_module);
    defer compiler.deinit();
    const glslc = glsl.Compiler.initWithPath(testing.allocator, compiler.path, .glslc);
    var result = try glslc.compile(.{
        .source = "void main() {}",
        .stage = .compute,
        .version = .@"460",
        .debug_info = true,
        .target_vulkan = "1.2",
        .defines = &defines,
        .include_paths = &.{ "a", "b" },
    });
    defer result.deinit();
    try testing.expectEqualSlices(u32, &fake.spirv, result.spirv);
    try compiler.expectFile("arguments", "-fshader-stage=compute\n--target-env=vulkan1.2\n-O\n-g\n" ++
        "-DSTEP=1\n-DEXTRA=2\n-DFLAG\n-Ia\n-Ib\n-o\n");
    try compiler.expectFile("source", "#version 460\n#line 1\nvoid main() {}");

    try testing.expectError(CompileError.InvalidSource, glslc.compile(.{
        .source = "",
        .stage = .compute,
        .entry_point = "other",
    }));
}

test "ENG-8270 every option reaches glslangValidator and dxc" {
    var compiler = try FakeCompiler.init(FakeCompiler.copy_module);
    defer compiler.deinit();
    const glslang = glsl.Compiler.initWithPath(testing.allocator, compiler.path, .glslang_validator);
    var first = try glslang.compile(.{
        .source = " # version 450\nvoid main() {}",
        .stage = .ray_generation,
        .entry_point = "other",
        .optimization = .size,
        .defines = &defines,
    });
    first.deinit();
    try compiler.expectFile("arguments", "-V\n-S\nrgen\n--target-env\nvulkan1.0\n-e\nother\n--source-entrypoint\nmain\n-Os\n" ++
        "-DSTEP=1\n-DEXTRA=2\n-DFLAG\n-o\n");
    try compiler.expectFile("source", " # version 450\nvoid main() {}");

    const dxc = glsl.HlslCompiler.initWithPath(testing.allocator, compiler.path);
    var second = try dxc.compile(.{
        .source = "source",
        .stage = .compute,
        .entry_point = "other",
        .shader_model = .sm_6_2,
        .optimization = .none,
        .debug_info = true,
        .enable_16bit_types = true,
        .row_major_matrices = true,
        .defines = &defines,
    });
    second.deinit();
    try compiler.expectFile("arguments", "-spirv\n-fspv-target-env=vulkan1.0\n-T\ncs_6_2\n-E\nother\n-Od\n-Zi\n" ++
        "-enable-16bit-types\n-Zpr\n-DSTEP=1\n-DEXTRA=2\n-DFLAG\n-Fo\n");
    try compiler.expectFile("source", "source");
}

test "ENG-8270 failures of a compiler are errors" {
    const cases = .{
        .{ "kill -9 $$", CompileError.CompilationFailed },
        .{ "exit 0", CompileError.CompilationFailed }, // no output
        .{ "echo text > \"$out\"", CompileError.CompilationFailed },
        .{ ": > \"$out\"", CompileError.CompilationFailed },
    };
    inline for (cases) |case| {
        var compiler = try FakeCompiler.init(case[0]);
        defer compiler.deinit();
        const glslc = glsl.Compiler.initWithPath(testing.allocator, compiler.path, .glslc);
        try testing.expectError(case[1], glslc.compile(.{ .source = "", .stage = .compute }));
    }
    const missing = glsl.Compiler.initWithPath(testing.allocator, "./no-such-compiler", .glslc);
    try testing.expectError(CompileError.CompilerNotFound, missing.compile(.{ .source = "", .stage = .compute }));
}

test "ENG-8270 a compiler may say more than a pipe holds" {
    var compiler = try FakeCompiler.init("i=0; while [ $i -lt 3000 ]; do\n" ++
        "echo 'a line of text for the pipe'; echo 'and one more' >&2; i=$((i+1)); done; " ++ FakeCompiler.copy_module);
    defer compiler.deinit();
    const glslc = glsl.Compiler.initWithPath(testing.allocator, compiler.path, .glslc);
    var result = try glslc.compile(.{ .source = "", .stage = .compute });
    result.deinit();
}

fn testCache(compiler: *FakeCompiler, config: glsl.ShaderCacheConfig) !glsl.ShaderCache {
    var cache = try glsl.ShaderCache.init(testing.allocator, config);
    cache.glsl_compiler = .initWithPath(testing.allocator, compiler.path, .glslc);
    cache.hlsl_compiler = .initWithPath(testing.allocator, compiler.path);
    return cache;
}

fn cacheDir(compiler: *FakeCompiler, buffer: []u8) ![]const u8 {
    return std.fmt.bufPrint(buffer, "{s}/deep/cache", .{compiler.dir});
}

test "ENG-8270 a cached shader is compiled once for each set of options" {
    var compiler = try FakeCompiler.init(FakeCompiler.copy_module);
    defer compiler.deinit();
    var buffer: [128]u8 = undefined;
    var cache = try testCache(&compiler, .{ .cache_dir = try cacheDir(&compiler, &buffer) });
    defer cache.deinit();

    const base = glsl.CompileOptions{ .source = "a", .stage = .compute };
    var variations: [7]glsl.CompileOptions = @splat(base);
    variations[1].source = "b";
    variations[2].debug_info = true;
    variations[3].optimization = .none;
    variations[4].target_vulkan = "1.1";
    variations[5].defines = defines[0..1];
    variations[6].defines = defines[0..2];
    for (0..2) |_| for (variations) |options| {
        var result = try cache.compileGlsl(options);
        defer result.deinit();
        try testing.expectEqualSlices(u32, &fake.spirv, result.spirv);
    };
    var hlsl = try cache.compileHlsl(.{ .source = "a", .stage = .compute });
    hlsl.deinit();
    try testing.expectEqual(8, try compiler.runs());
    const stats = cache.getStats();
    try testing.expectEqual(7, stats.hits);
    try testing.expectEqual(8, stats.misses);
    try testing.expectEqual(8, stats.compilations);
    try testing.expectEqual(8 * fake.spirv.len * 4, stats.bytes_written);
    try testing.expectEqual(7 * fake.spirv.len * 4, stats.bytes_read);

    // An included file may change without notice.
    var including = base;
    including.include_paths = &.{"."};
    for (0..2) |_| {
        var result = try cache.compileGlsl(including);
        result.deinit();
    }
    try testing.expectEqual(10, try compiler.runs());
}

fn compileInto(cache: *glsl.ShaderCache, source: []const u8) !void {
    var result = try cache.compileGlsl(.{ .source = source, .stage = .compute });
    result.deinit();
}

test "ENG-8270 the cache replaces broken entries and keeps to its size" {
    var compiler = try FakeCompiler.init(FakeCompiler.copy_module);
    defer compiler.deinit();
    var buffer: [128]u8 = undefined;
    const path = try cacheDir(&compiler, &buffer);
    var cache = try testCache(&compiler, .{ .cache_dir = path, .max_cache_size = 2 * fake.spirv.len * 4 });
    defer cache.deinit();
    var dir = try std.Io.Dir.cwd().openDir(testing.io, path, .{ .iterate = true });
    defer dir.close(testing.io);
    // Not made by the cache
    try dir.writeFile(testing.io, .{ .sub_path = "mine.spv", .data = "mine" });

    try compileInto(&cache, "a");
    var iterator = dir.iterate();
    while (try iterator.next(testing.io)) |file| {
        if (std.mem.eql(u8, file.name, "mine.spv")) continue;
        try dir.writeFile(testing.io, .{ .sub_path = file.name, .data = "broken!!" });
    }
    try compileInto(&cache, "a");
    try testing.expectEqual(1, cache.getStats().validation_failures);
    try compileInto(&cache, "a");
    try testing.expectEqual(1, cache.getStats().hits);

    for ([_][]const u8{ "b", "c", "d" }) |source| {
        try testing.io.sleep(.fromMilliseconds(20), .awake); // for different file times
        try compileInto(&cache, source);
    }
    try testing.expectEqual(3, try countFiles(dir));
    cache.resetStats();
    try compileInto(&cache, "d");
    try testing.expectEqual(1, cache.getStats().hits);
    try compileInto(&cache, "a");
    try testing.expectEqual(1, cache.getStats().misses);

    cache.clearCache();
    try testing.expectEqual(1, try countFiles(dir));
    try dir.access(testing.io, "mine.spv", .{});
}

fn countFiles(dir: std.Io.Dir) !usize {
    var count: usize = 0;
    var iterator = dir.iterate();
    while (try iterator.next(testing.io)) |_| count += 1;
    return count;
}

test "ENG-8270 cache entries expire, and a missing cache is no error" {
    var compiler = try FakeCompiler.init(FakeCompiler.copy_module);
    defer compiler.deinit();
    var buffer: [128]u8 = undefined;
    const path = try cacheDir(&compiler, &buffer);
    var cache = try testCache(&compiler, .{ .cache_dir = path, .ttl_seconds = 3600 });
    defer cache.deinit();
    try compileInto(&cache, "a");
    try compileInto(&cache, "a");
    try testing.expectEqual(1, cache.getStats().hits);
    cache.config.ttl_seconds = 1;
    try testing.io.sleep(.fromMilliseconds(1100), .awake);
    try compileInto(&cache, "a");
    try testing.expectEqual(1, cache.getStats().hits);

    var none = try testCache(&compiler, .{ .cache_dir = "no-such-directory", .create_dir = false });
    defer none.deinit();
    try compileInto(&none, "a");
    try compileInto(&none, "a");
    try testing.expectEqual(2, none.getStats().compilations);
}

fn expectModule(result: CompileError!glsl.CompileResult) !void {
    var module = try result;
    defer module.deinit();
    try testing.expectEqual(.valid, validation.validateSpirv(module.spirv));
}

test "ENG-8270 the installed compilers accept all options" {
    var any = false;
    inline for (.{ .{ "glslc", .glslc }, .{ "glslangValidator", .glslang_validator } }) |tool| {
        if (@import("shader_tool.zig").find(testing.allocator, tool[0])) |path| {
            any = true;
            const compiler = glsl.Compiler.initWithPath(testing.allocator, path, tool[1]);
            for (std.enums.values(glsl.OptimizationLevel)) |level| {
                try expectModule(compiler.compile(.{
                    .source = add_one,
                    .stage = .compute,
                    .optimization = level,
                    .debug_info = level == .none,
                    .target_vulkan = "1.1",
                    .defines = &defines,
                }));
            }
            try testing.expectError(CompileError.CompilationFailed, compiler.compile(.{ .source = "error", .stage = .compute }));
        }
    }
    if (glsl.HlslCompiler.init(testing.allocator)) |compiler| {
        any = true;
        for (std.enums.values(glsl.OptimizationLevel)) |level| {
            try expectModule(compiler.compile(.{
                .source = "RWStructuredBuffer<uint> data : register(u0);\n" ++
                    "[numthreads(1, 1, 1)] void add(uint3 id : SV_DispatchThreadID) { data[id.x] += STEP + EXTRA; }",
                .stage = .compute,
                .entry_point = "add",
                .shader_model = .sm_6_2,
                .optimization = level,
                .debug_info = level == .none,
                .enable_16bit_types = true,
                .row_major_matrices = true,
                .defines = &defines,
            }));
        }
    } else |e| try testing.expectEqual(CompileError.CompilerNotFound, e);

    var info = glsl.detectCompilers(testing.allocator);
    defer info.deinit(testing.allocator);
    var unified = glsl.UnifiedCompiler.init(testing.allocator);
    defer unified.deinit();
    const languages = unified.getAvailableLanguages();
    try testing.expectEqual(@as(usize, @intFromBool(info.glsl_available)) + @intFromBool(info.hlsl_available), languages.len);
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try text.writer.print("{f}", .{info});
    if (info.hlsl_available) {
        try testing.expect(info.dxc_version.?.len > 0);
        try testing.expect(info.max_shader_model != null);
        try testing.expect(std.mem.indexOf(u8, text.written(), info.dxc_version.?) != null);
    }
    if (!any) return error.SkipZigTest;
}

test "ENG-8270 a file is compiled with includes next to it" {
    if (!glsl.isCompilerAvailable()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "step.glsl", .data = "#define STEP 1\n#define EXTRA 0\n" });
    try tmp.dir.writeFile(testing.io, .{
        .sub_path = "add.comp",
        .data = "#version 450\n#extension GL_GOOGLE_include_directive : require\n#include \"step.glsl\"\n" ++ add_one,
    });
    const path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/add.comp", .{&tmp.sub_path});
    defer testing.allocator.free(path);
    try expectModule(glsl.compileFile(testing.allocator, path, .compute));
    try testing.expectError(CompileError.IoError, glsl.compileFile(testing.allocator, "missing.comp", .compute));
}
