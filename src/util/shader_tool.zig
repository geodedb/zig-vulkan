// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Finding and running the external shader compilers

const std = @import("std");
const builtin = @import("builtin");
const glsl = @import("glsl.zig");

const CompileError = glsl.CompileError;
const CompileResult = glsl.CompileResult;
const Dir = std.Io.Dir;

/// Largest SPIR-V module that is read
const max_spirv_size = 64 * 1024 * 1024;
/// Most text of a compiler that is kept
const max_output_size = 1024 * 1024;
const is_windows = builtin.os.tag == .windows;

pub fn getIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

/// Where compilers are looked for when they are not in PATH
const install_dirs: []const []const u8 = switch (builtin.os.tag) {
    .linux => &.{ "/usr/bin/", "/usr/local/bin/", "/opt/vulkan/bin/" },
    .macos => &.{ "/usr/local/bin/", "/opt/homebrew/bin/" },
    .windows => &.{"C:\\VulkanSDK\\Bin\\"},
    else => &.{},
};

/// What to spawn for the program `name`: the bare name if it is in PATH, a
/// full path if it is in a common installation directory, or null.
pub fn find(allocator: std.mem.Allocator, comptime name: []const u8) ?[]const u8 {
    const file_name = name ++ if (is_windows) ".exe" else "";
    if (isInPath(allocator, file_name)) return name;
    inline for (install_dirs) |dir| {
        if (isExecutable(dir ++ file_name)) return dir ++ file_name;
    }
    return null;
}

fn isInPath(allocator: std.mem.Allocator, file_name: []const u8) bool {
    const path = getEnv(allocator, "PATH") orelse return false;
    defer allocator.free(path);
    var dirs = std.mem.tokenizeScalar(u8, path, std.fs.path.delimiter);
    while (dirs.next()) |dir| {
        var buffer: [std.fs.max_path_bytes]u8 = undefined;
        const full_path = std.fmt.bufPrint(&buffer, "{s}/{s}", .{ dir, file_name }) catch continue;
        if (isExecutable(full_path)) return true;
    }
    return false;
}

fn isExecutable(path: []const u8) bool {
    const stat = Dir.cwd().statFile(getIo(), path, .{}) catch return false;
    if (stat.kind != .file) return false;
    if (is_windows) return true;
    Dir.cwd().access(getIo(), path, .{ .execute = true }) catch return false;
    return true;
}

fn getEnv(allocator: std.mem.Allocator, comptime name: [:0]const u8) ?[]u8 {
    if (is_windows) return std.process.Environ.getAlloc(.{ .block = .global }, allocator, name) catch null;
    const value = std.c.getenv(name) orelse return null;
    return allocator.dupe(u8, std.mem.span(value)) catch null;
}

/// The arguments of a compiler, with the memory they need
pub const Arguments = struct {
    arena: std.heap.ArenaAllocator,
    list: std.ArrayListUnmanaged([]const u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) Arguments {
        return .{ .arena = .init(allocator) };
    }

    pub fn deinit(self: *Arguments) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// The strings must outlive this struct.
    pub fn add(self: *Arguments, arguments: []const []const u8) CompileError!void {
        try self.list.appendSlice(self.arena.allocator(), arguments);
    }

    pub fn print(self: *Arguments, comptime format: []const u8, values: anytype) CompileError!void {
        const text = try std.fmt.allocPrint(self.arena.allocator(), format, values);
        try self.list.append(self.arena.allocator(), text);
    }

    /// All compilers here take `-Dname=value` and `-Ipath`.
    pub fn addPreprocessor(
        self: *Arguments,
        defines: []const glsl.Define,
        include_paths: []const []const u8,
    ) CompileError!void {
        for (defines) |define| {
            if (define.value) |value| {
                try self.print("-D{s}={s}", .{ define.name, value });
            } else {
                try self.print("-D{s}", .{define.name});
            }
        }
        for (include_paths) |path| try self.print("-I{s}", .{path});
    }
};

pub const Input = struct {
    /// Written one after the other
    source: [2][]const u8,
    /// Extension of the source file, which appears in messages
    extension: []const u8,
    /// The option before the name of the output file
    output_flag: []const u8,
    /// Whether to log what the compiler says when it fails
    log_failure: bool = true,
};

/// Run a compiler on a source and read the SPIR-V that it writes.
///
/// Source and result go through files in a temporary directory, as not every
/// compiler can use pipes. Adds the file names to `arguments`.
pub fn compile(
    allocator: std.mem.Allocator,
    arguments: *Arguments,
    input: Input,
) CompileError!CompileResult {
    var workspace = try Workspace.create(arguments.arena.allocator());
    defer workspace.destroy();

    const source_path = try workspace.join("shader", input.extension);
    const output_path = try workspace.join("shader", ".spv");
    writeFile(source_path, &input.source) catch |e| {
        std.log.warn("[glsl] Cannot write '{s}': {s}", .{ source_path, @errorName(e) });
        return CompileError.IoError;
    };
    try arguments.add(&.{ input.output_flag, output_path, source_path });
    try run(allocator, arguments.list.items, input.log_failure);
    return .{ .spirv = try readSpirv(allocator, output_path), .allocator = allocator };
}

fn writeFile(path: []const u8, parts: []const []const u8) !void {
    const file = try Dir.cwd().createFile(getIo(), path, .{ .exclusive = true });
    defer file.close(getIo());
    for (parts) |part| try file.writeStreamingAll(getIo(), part);
}

fn run(allocator: std.mem.Allocator, argv: []const []const u8, log_failure: bool) CompileError!void {
    const result = spawn(allocator, argv) catch |e| return switch (e) {
        error.OutOfMemory => CompileError.OutOfMemory,
        error.FileNotFound => CompileError.CompilerNotFound,
        else => CompileError.ProcessError,
    };
    defer allocator.free(result.stdout);
    defer allocator.free(result.stderr);

    if (result.term == .exited and result.term.exited == 0) return;
    if (log_failure) std.log.warn("[glsl] {s} failed:\n{s}{s}", .{ argv[0], result.stdout, result.stderr });
    return CompileError.CompilationFailed;
}

/// Run a program and collect its output.
pub fn spawn(allocator: std.mem.Allocator, argv: []const []const u8) std.process.RunError!std.process.RunResult {
    // The global instance can start no process: it has no memory, and an empty
    // environment.
    var threaded: std.Io.Threaded = .init_single_threaded;
    threaded.allocator = allocator;
    if (!is_windows) {
        threaded.environ = .{ .process_environ = .{ .block = .{ .slice = std.mem.span(std.c.environ) } } };
        threaded.environ_initialized = false;
    }
    return std.process.run(allocator, threaded.io(), .{
        .argv = argv,
        .stdout_limit = .limited(max_output_size),
        .stderr_limit = .limited(max_output_size),
    });
}

fn readSpirv(allocator: std.mem.Allocator, path: []const u8) CompileError![]const u32 {
    const bytes = Dir.cwd().readFileAllocOptions(
        getIo(),
        path,
        allocator,
        .limited(max_spirv_size),
        .of(u32),
        null,
    ) catch |e| return switch (e) {
        error.OutOfMemory => CompileError.OutOfMemory,
        // The compiler reported success but wrote nothing.
        error.FileNotFound => CompileError.CompilationFailed,
        else => CompileError.IoError,
    };
    errdefer allocator.free(bytes);
    if (bytes.len % 4 != 0) return CompileError.CompilationFailed;
    const spirv = std.mem.bytesAsSlice(u32, bytes);
    if (!isValidSpirv(spirv)) return CompileError.CompilationFailed;
    return spirv;
}

/// Check the header of a SPIR-V module
pub fn isValidSpirv(spirv: []const u32) bool {
    const magic = 0x07230203;
    if (spirv.len < 5 or spirv[0] != magic) return false;
    const major = (spirv[1] >> 16) & 0xFF;
    const minor = (spirv[1] >> 8) & 0xFF;
    const bound = spirv[3];
    const schema = spirv[4];
    return major == 1 and minor <= 6 and bound != 0 and schema == 0;
}

/// A temporary directory that only this user can enter
const Workspace = struct {
    arena: std.mem.Allocator,
    path: []const u8,

    fn create(arena: std.mem.Allocator) CompileError!Workspace {
        const base = tempDir(arena);
        const permissions: std.Io.File.Permissions = if (is_windows) .default_dir else .fromMode(0o700);
        var random: [16]u8 = undefined;
        getIo().random(&random);
        const path = try std.fmt.allocPrint(arena, "{s}/zig-vulkan-{x}", .{ base, &random });
        Dir.cwd().createDir(getIo(), path, permissions) catch |e| {
            std.log.warn("[glsl] Cannot create '{s}': {s}", .{ path, @errorName(e) });
            return CompileError.IoError;
        };
        return .{ .arena = arena, .path = path };
    }

    fn tempDir(arena: std.mem.Allocator) []const u8 {
        if (is_windows) return getEnv(arena, "TEMP") orelse ".";
        return getEnv(arena, "TMPDIR") orelse "/tmp";
    }

    fn join(self: Workspace, name: []const u8, extension: []const u8) CompileError![]const u8 {
        return std.fmt.allocPrint(self.arena, "{s}/{s}{s}", .{ self.path, name, extension });
    }

    fn destroy(self: *Workspace) void {
        Dir.cwd().deleteTree(getIo(), self.path) catch |e| {
            std.log.warn("[glsl] Cannot delete '{s}': {s}", .{ self.path, @errorName(e) });
        };
        self.* = undefined;
    }
};
