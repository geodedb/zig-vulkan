// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! On-disk cache for compiled shaders

const std = @import("std");
const glsl = @import("glsl.zig");
const shader_tool = @import("shader_tool.zig");

const CompileError = glsl.CompileError;
const CompileOptions = glsl.CompileOptions;
const CompileResult = glsl.CompileResult;
const Compiler = glsl.Compiler;
const Dir = std.Io.Dir;
const HlslCompileOptions = glsl.HlslCompileOptions;
const HlslCompiler = glsl.HlslCompiler;
const Sha256 = std.crypto.hash.sha2.Sha256;
const getIo = shader_tool.getIo;

/// Shader cache configuration
pub const ShaderCacheConfig = struct {
    /// Cache directory path. Must outlive the cache.
    cache_dir: []const u8 = ".shader_cache",
    /// Maximum cache size in bytes (0 = unlimited). The oldest entries go first.
    max_cache_size: u64 = 256 * 1024 * 1024, // 256 MB default
    /// Cache entry TTL in seconds (0 = never expire)
    ttl_seconds: u64 = 0,
    /// Whether to validate cached SPIR-V before returning
    validate_on_load: bool = true,
    /// Whether to create cache directory if missing
    create_dir: bool = true,
};

/// Shader compilation cache for GLSL/HLSL to SPIR-V
///
/// Caches compiled SPIR-V bytecode on disk to avoid repeated compilations.
/// An entry is found by the hash of the source, all options and the path of
/// the compiler. After an update of the compiler, use `clearCache`. Shaders
/// with include paths are not cached, as a change of an included file would go
/// unnoticed. Problems with the cache directory are not errors: the shader is
/// then compiled.
///
/// ## Example
/// ```zig
/// var cache = try ShaderCache.init(allocator, .{});
/// defer cache.deinit();
///
/// // Compile with caching
/// var result = try cache.compileGlsl(.{
///     .source = @embedFile("shader.glsl"),
///     .stage = .compute,
/// });
/// defer result.deinit();
/// ```
pub const ShaderCache = struct {
    allocator: std.mem.Allocator,
    config: ShaderCacheConfig,
    glsl_compiler: ?Compiler = null,
    hlsl_compiler: ?HlslCompiler = null,

    /// Cache statistics
    stats: CacheStats = .{},

    const Self = @This();
    const extension = ".spv";
    const Name = [Sha256.digest_length * 2 + extension.len]u8;

    /// Cache statistics
    pub const CacheStats = struct {
        /// Number of cache hits
        hits: u64 = 0,
        /// Number of cache misses
        misses: u64 = 0,
        /// Number of compilations performed
        compilations: u64 = 0,
        /// Total bytes read from cache
        bytes_read: u64 = 0,
        /// Total bytes written to cache
        bytes_written: u64 = 0,
        /// Number of cache validation failures
        validation_failures: u64 = 0,

        pub fn hitRate(self: CacheStats) f64 {
            const total = self.hits + self.misses;
            if (total == 0) return 1.0;
            return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total));
        }
    };

    /// Initialize shader cache
    pub fn init(allocator: std.mem.Allocator, config: ShaderCacheConfig) !Self {
        if (config.create_dir) {
            Dir.cwd().createDirPath(getIo(), config.cache_dir) catch |e| {
                // Non-fatal - continue without caching
                std.log.warn("[ShaderCache] Failed to create cache directory: {s}", .{@errorName(e)});
            };
        }
        return .{
            .allocator = allocator,
            .config = config,
            .glsl_compiler = Compiler.init(allocator) catch null,
            .hlsl_compiler = HlslCompiler.init(allocator) catch null,
        };
    }

    /// Deinitialize and clean up
    pub fn deinit(self: *Self) void {
        if (self.glsl_compiler) |*c| c.deinit();
        if (self.hlsl_compiler) |*c| c.deinit();
        self.* = undefined;
    }

    /// Compile GLSL to SPIR-V with caching
    pub fn compileGlsl(self: *Self, options: CompileOptions) CompileError!CompileResult {
        const compiler = self.glsl_compiler orelse return CompileError.CompilerNotFound;
        return self.compileCached(compiler, compiler.compiler_path, options);
    }

    /// Compile HLSL to SPIR-V with caching
    pub fn compileHlsl(self: *Self, options: HlslCompileOptions) CompileError!CompileResult {
        const compiler = self.hlsl_compiler orelse return CompileError.CompilerNotFound;
        return self.compileCached(compiler, compiler.dxc_path, options);
    }

    fn compileCached(self: *Self, compiler: anytype, compiler_path: []const u8, options: anytype) CompileError!CompileResult {
        if (options.include_paths.len > 0) {
            self.stats.compilations += 1;
            return compiler.compile(options);
        }
        const name = entryName(compiler_path, options);
        if (self.load(&name)) |spirv| {
            self.stats.hits += 1;
            self.stats.bytes_read += spirv.len * @sizeOf(u32);
            return .{ .spirv = spirv, .allocator = self.allocator };
        }
        self.stats.misses += 1;

        self.stats.compilations += 1;
        const result = try compiler.compile(options);
        self.store(&name, std.mem.sliceAsBytes(result.spirv)) catch |e| {
            std.log.warn("[ShaderCache] Failed to store a shader: {s}", .{@errorName(e)});
        };
        return result;
    }

    /// The file for a compilation: a hash of everything that changes its result
    fn entryName(compiler_path: []const u8, options: anytype) Name {
        var hasher = Sha256.init(.{});
        addToHash(&hasher, @typeName(@TypeOf(options)));
        addToHash(&hasher, compiler_path);
        inline for (@typeInfo(@TypeOf(options)).@"struct".fields) |field| {
            const value = @field(options, field.name);
            switch (field.type) {
                []const u8 => addToHash(&hasher, value),
                bool => addToHash(&hasher, if (value) "1" else "0"),
                []const glsl.Define => {
                    for (value) |define| {
                        addToHash(&hasher, define.name);
                        addToHash(&hasher, if (define.value != null) "=" else "");
                        addToHash(&hasher, define.value orelse "");
                    }
                    addToHash(&hasher, "end of defines");
                },
                []const []const u8 => {}, // include paths: not cached
                else => addToHash(&hasher, @tagName(value)),
            }
        }
        return (std.fmt.bytesToHex(hasher.finalResult(), .lower) ++ extension).*;
    }

    /// With the length, so that text cannot move from one field to the next
    fn addToHash(hasher: *Sha256, bytes: []const u8) void {
        hasher.update(std.mem.asBytes(&@as(u64, bytes.len)));
        hasher.update(bytes);
    }

    /// Whether this cache could have made the file
    fn isEntryName(name: []const u8) bool {
        if (name.len != @typeInfo(Name).array.len or !std.mem.endsWith(u8, name, extension)) return false;
        for (name[0 .. name.len - extension.len]) |c| if (!std.ascii.isHex(c)) return false;
        return true;
    }

    fn load(self: *Self, name: []const u8) ?[]const u32 {
        var dir = Dir.cwd().openDir(getIo(), self.config.cache_dir, .{}) catch return null;
        defer dir.close(getIo());
        if (self.config.ttl_seconds > 0) {
            const stat = dir.statFile(getIo(), name, .{}) catch return null;
            const age = std.Io.Clock.real.now(getIo()).nanoseconds - stat.mtime.nanoseconds;
            if (age > @as(i128, self.config.ttl_seconds) * std.time.ns_per_s) return null;
        }
        const bytes = dir.readFileAllocOptions(getIo(), name, self.allocator, .unlimited, .of(u32), null) catch return null;
        const words = bytes.len / 4;
        const valid = bytes.len % 4 == 0 and words > 0 and
            (!self.config.validate_on_load or shader_tool.isValidSpirv(std.mem.bytesAsSlice(u32, bytes)));
        if (!valid) {
            self.allocator.free(bytes);
            self.stats.validation_failures += 1;
            return null;
        }
        return std.mem.bytesAsSlice(u32, bytes);
    }

    /// Replaces the file at once, so that other processes never see half of it.
    fn store(self: *Self, name: []const u8, bytes: []const u8) !void {
        var dir = try Dir.cwd().openDir(getIo(), self.config.cache_dir, .{ .iterate = true });
        defer dir.close(getIo());
        {
            var file = try dir.createFileAtomic(getIo(), name, .{ .replace = true });
            defer file.deinit(getIo());
            try file.file.writeStreamingAll(getIo(), bytes);
            try file.replace(getIo());
        }
        self.stats.bytes_written += bytes.len;
        if (self.config.max_cache_size > 0) try self.shrink(dir, self.config.max_cache_size);
    }

    const Entry = struct {
        name: Name,
        size: u64,
        modified: i128,

        fn isOlder(_: void, a: Entry, b: Entry) bool {
            return a.modified < b.modified;
        }
    };

    /// Delete the oldest entries until the rest has at most `max_size` bytes.
    fn shrink(self: *Self, dir: Dir, max_size: u64) !void {
        var entries: std.ArrayListUnmanaged(Entry) = .empty;
        defer entries.deinit(self.allocator);
        var total: u64 = 0;
        var iterator = dir.iterate();
        while (try iterator.next(getIo())) |file| {
            if (!isEntryName(file.name)) continue;
            // Another process may have deleted it.
            const stat = dir.statFile(getIo(), file.name, .{}) catch continue;
            try entries.append(self.allocator, .{
                .name = file.name[0..@typeInfo(Name).array.len].*,
                .size = stat.size,
                .modified = stat.mtime.nanoseconds,
            });
            total += stat.size;
        }
        std.mem.sort(Entry, entries.items, {}, Entry.isOlder);
        for (entries.items) |entry| {
            if (total <= max_size) return;
            dir.deleteFile(getIo(), &entry.name) catch |e| if (e != error.FileNotFound) return e;
            total -= entry.size;
        }
    }

    /// Clear all cached shaders. Other files in the directory stay.
    pub fn clearCache(self: *Self) void {
        var dir = Dir.cwd().openDir(getIo(), self.config.cache_dir, .{ .iterate = true }) catch return;
        defer dir.close(getIo());
        self.shrink(dir, 0) catch |e| {
            std.log.warn("[ShaderCache] Failed to clear the cache: {s}", .{@errorName(e)});
        };
    }

    /// Get cache statistics
    pub fn getStats(self: Self) CacheStats {
        return self.stats;
    }

    /// Reset cache statistics
    pub fn resetStats(self: *Self) void {
        self.stats = .{};
    }
};

/// Compile GLSL with a cache in the default directory. To compile many
/// shaders, a `ShaderCache` of your own saves the search for the compiler.
pub fn compileWithCache(allocator: std.mem.Allocator, options: CompileOptions) CompileError!CompileResult {
    var cache = ShaderCache.init(allocator, .{}) catch return CompileError.IoError;
    defer cache.deinit();
    return cache.compileGlsl(options);
}
