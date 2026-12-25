// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Shader Hot-Reload Utility
//!
//! Provides file watching and automatic shader reloading for development workflows.
//! When a SPIR-V shader file changes on disk, this module can detect the change
//! and trigger shader recompilation.
//!
//! ## Features
//!
//! - Poll-based file change detection (cross-platform)
//! - Automatic shader module recreation
//! - Callback-based notification system
//!
//! There is no thread of its own: everything, callbacks included, happens
//! inside `poll`. Use a watcher from one thread at a time.
//!
//! ## Example
//!
//! ```zig
//! const vulkan = @import("vulkan");
//!
//! // Create a shader watcher
//! var watcher = vulkan.ShaderWatcher.init(allocator);
//! defer watcher.deinit();
//!
//! // Watch a shader file
//! try watcher.watch("shaders/compute.spv", .{
//!     .on_change = onShaderChange,
//!     .user_data = &my_context,
//! });
//!
//! // In your main loop
//! while (running) {
//!     _ = try watcher.poll(); // Check for changes
//!     // ... rest of frame
//! }
//! ```

const std = @import("std");

/// Zig 0.16.0 compat: monotonic timestamp (ns)
fn nanoTimestamp() i128 {
    return std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io()).nanoseconds;
}

/// Zig 0.16.0 compat: get a global single-threaded Io instance
fn getIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}
const types = @import("../vk/types.zig");
const loader = @import("../vk/loader.zig");
const err = @import("../vk/error.zig");
const validation = @import("validation.zig");

/// Shader file metadata for change detection
pub const ShaderFileInfo = struct {
    /// Path to the shader file
    path: []const u8,
    /// Last modification time (nanoseconds since epoch)
    last_modified: i128,
    /// Size of the file at last check
    size: u64,
    /// Content hash for validation (optional)
    content_hash: ?u64 = null,

    /// Check if the file has been modified since last check
    pub fn hasChanged(self: ShaderFileInfo, new_info: ShaderFileInfo) bool {
        if (self.last_modified != new_info.last_modified) return true;
        if (self.size != new_info.size) return true;
        if (self.content_hash != null and new_info.content_hash != null) {
            return self.content_hash.? != new_info.content_hash.?;
        }
        return false;
    }
};

/// Callback for shader change notifications, called from `ShaderWatcher.poll`.
/// `path` is valid until the file is unwatched.
pub const ChangeCallback = *const fn (path: []const u8, user_data: ?*anyopaque) void;

/// Watch entry for a single shader file
pub const WatchEntry = struct {
    /// Path to the shader file (owned copy)
    path: []const u8,
    /// Last known file info
    file_info: ShaderFileInfo,
    /// Callback when file changes
    on_change: ?ChangeCallback = null,
    /// User data passed to callback
    user_data: ?*anyopaque = null,
    /// Whether to compute content hash (slower but more reliable)
    use_content_hash: bool = false,
    /// Whether this entry is active
    active: bool = true,
    /// Number of times this shader has been reloaded
    reload_count: u32 = 0,
};

/// Watch options for adding new entries
pub const WatchOptions = struct {
    /// Callback when file changes
    on_change: ?ChangeCallback = null,
    /// User data passed to callback
    user_data: ?*anyopaque = null,
    /// Whether to compute content hash (slower but more reliable)
    use_content_hash: bool = false,
};

/// Shader file watcher for hot-reload functionality
pub const ShaderWatcher = struct {
    /// Watched files
    entries: std.ArrayListUnmanaged(WatchEntry),
    /// Host allocator
    allocator: std.mem.Allocator,
    /// Poll interval in nanoseconds (default 500ms)
    poll_interval_ns: u64 = 500_000_000,
    /// Time of the last poll; null lets the next one run at once. Zero would
    /// not: the clock may start with the computer, less than an interval ago.
    last_poll_ns: ?i128 = null,
    /// Total change events detected
    total_changes: u64 = 0,
    /// Whether watching is paused
    paused: bool = false,

    const Self = @This();

    /// Initialize a new shader watcher
    pub fn init(allocator: std.mem.Allocator) Self {
        return .{
            .entries = .empty,
            .allocator = allocator,
        };
    }

    /// Deinitialize and free all resources
    pub fn deinit(self: *Self) void {
        for (self.entries.items) |entry| {
            self.allocator.free(entry.path);
        }
        self.entries.deinit(self.allocator);
        self.* = undefined;
    }

    /// Add a file to watch
    pub fn watch(self: *Self, path: []const u8, options: WatchOptions) !void {
        // Check if already watching
        for (self.entries.items) |*entry| {
            if (std.mem.eql(u8, entry.path, path)) {
                // Update options for existing entry
                entry.on_change = options.on_change;
                entry.user_data = options.user_data;
                entry.use_content_hash = options.use_content_hash;
                entry.active = true;
                return;
            }
        }

        const owned_path = try self.allocator.dupe(u8, path);
        errdefer self.allocator.free(owned_path);
        const file_info = try self.getFileInfo(owned_path, options.use_content_hash);

        try self.entries.append(self.allocator, .{
            .path = owned_path,
            .file_info = file_info,
            .on_change = options.on_change,
            .user_data = options.user_data,
            .use_content_hash = options.use_content_hash,
        });
    }

    /// Remove a file from watching
    pub fn unwatch(self: *Self, path: []const u8) void {
        for (self.entries.items, 0..) |entry, i| {
            if (std.mem.eql(u8, entry.path, path)) {
                self.allocator.free(entry.path);
                _ = self.entries.swapRemove(i);
                return;
            }
        }
    }

    /// Poll for changes (call periodically in main loop)
    pub fn poll(self: *Self) !u32 {
        if (self.paused) return 0;

        const now = nanoTimestamp();

        // Respect poll interval
        if (self.last_poll_ns) |last| {
            if (now - last < self.poll_interval_ns) return 0;
        }
        self.last_poll_ns = now;

        var changes: u32 = 0;

        // By index, as a callback may watch or unwatch files.
        var i: usize = 0;
        while (i < self.entries.items.len) : (i += 1) {
            const entry = &self.entries.items[i];
            if (!entry.active) continue;

            const current_info = self.getFileInfo(entry.path, entry.use_content_hash) catch |e| switch (e) {
                // The file may be in the middle of being written or replaced.
                error.FileNotFound, error.AccessDenied, error.EndOfStream => {
                    std.log.debug("FileWatcher: skipping '{s}' ({s})", .{ entry.path, @errorName(e) });
                    continue;
                },
                else => return e,
            };
            if (!entry.file_info.hasChanged(current_info)) continue;

            entry.file_info = current_info;
            entry.reload_count += 1;
            changes += 1;
            self.total_changes += 1;
            if (entry.on_change) |callback| callback(entry.path, entry.user_data);
        }

        return changes;
    }

    /// Pause all watching
    pub fn pause(self: *Self) void {
        self.paused = true;
    }

    /// Resume watching (unpause)
    pub fn unpause(self: *Self) void {
        self.paused = false;
        self.last_poll_ns = null; // Force immediate poll on next call
    }

    /// Force reload check (ignores poll interval)
    pub fn forceCheck(self: *Self) !u32 {
        const saved_interval = self.poll_interval_ns;
        self.poll_interval_ns = 0;
        defer self.poll_interval_ns = saved_interval;
        return try self.poll();
    }

    /// Get number of watched files
    pub fn watchCount(self: Self) usize {
        return self.entries.items.len;
    }

    /// Get file info for a path
    fn getFileInfo(self: Self, path: []const u8, compute_hash: bool) !ShaderFileInfo {
        const file = std.Io.Dir.cwd().openFile(getIo(), path, .{}) catch |e| {
            // Preserve specific errors for better diagnostics
            return switch (e) {
                error.FileNotFound => error.FileNotFound,
                error.AccessDenied => error.AccessDenied,
                error.IsDir => error.IsDir,
                error.NoSpaceLeft => error.NoSpaceLeft,
                error.SystemResources => error.SystemResources,
                else => {
                    std.log.debug("FileWatcher.getFileInfo: {s} failed with {s}", .{ path, @errorName(e) });
                    return error.Unexpected;
                },
            };
        };
        defer file.close(getIo());

        const stat = try file.stat(getIo());

        var hash: ?u64 = null;
        if (compute_hash) {
            // Read file and compute hash
            var rbuf: [4096]u8 = undefined;
            var reader = file.reader(getIo(), &rbuf);
            const content = try reader.interface.readAlloc(self.allocator, stat.size); // read entire file
            defer self.allocator.free(content);
            hash = std.hash.Wyhash.hash(0, content);
        }

        return ShaderFileInfo{
            .path = path,
            .last_modified = stat.mtime.nanoseconds,
            .size = stat.size,
            .content_hash = hash,
        };
    }
};

/// Largest shader file that is loaded
const max_shader_size = 100 * 1024 * 1024;

/// Hot-reloadable shader module
/// Combines a ShaderModule with automatic file watching
pub const HotReloadShader = struct {
    /// Current shader module (owned)
    module: ?types.ShaderModule = null,
    /// Path to the shader file (owned)
    path: []const u8,
    /// Device for shader creation
    device: types.Device,
    /// Device dispatch table
    dispatch: loader.DeviceDispatch,
    /// Allocator
    allocator: std.mem.Allocator,
    /// File info for change detection
    file_info: ?ShaderFileInfo = null,
    /// Number of times the shader was loaded, the first time included
    reload_count: u32 = 0,
    /// Last reload error (if any)
    last_error: ?anyerror = null,
    /// Whether to compare the content as well, for file systems whose
    /// modification times are too coarse. Reads the file at every check.
    use_content_hash: bool = false,

    const Self = @This();

    /// Create a hot-reloadable shader
    pub fn init(
        allocator: std.mem.Allocator,
        device: types.Device,
        dispatch: loader.DeviceDispatch,
        path: []const u8,
    ) !Self {
        const owned_path = try allocator.dupe(u8, path);
        errdefer allocator.free(owned_path);
        var self = Self{
            .path = owned_path,
            .device = device,
            .dispatch = dispatch,
            .allocator = allocator,
        };
        try self.reload();
        return self;
    }

    /// Destroy the shader and free resources
    pub fn deinit(self: *Self) void {
        if (self.module) |mod| self.dispatch.vkDestroyShaderModule.?(self.device, mod, null);
        self.allocator.free(self.path);
        self.* = undefined;
    }

    /// Reload the shader from disk. On an error the old module stays. The old
    /// module is destroyed at once, which pipelines made from it survive.
    pub fn reload(self: *Self) !void {
        const loaded = try self.read();
        defer self.allocator.free(loaded.code);
        try self.replace(loaded);
    }

    /// Check if the shader file has changed and reload if necessary
    /// Returns true if shader was reloaded. A file that is not there, as while
    /// an editor replaces it, counts as unchanged. After a failed reload, the
    /// next one waits for another change; see `last_error`.
    pub fn checkAndReload(self: *Self) !bool {
        if (!self.use_content_hash) {
            const stat = std.Io.Dir.cwd().statFile(getIo(), self.path, .{}) catch |e| return ignoreMissing(e);
            if (!self.hasChanged(self.describe(stat, null))) return false;
        }
        const loaded = self.read() catch |e| {
            self.last_error = e;
            return ignoreMissing(e);
        };
        defer self.allocator.free(loaded.code);
        if (!self.hasChanged(loaded.info)) return false;
        self.replace(loaded) catch |e| {
            self.last_error = e;
            self.file_info = loaded.info;
            return e;
        };
        return true;
    }

    fn ignoreMissing(e: anyerror) !bool {
        return if (e == error.FileNotFound or e == error.AccessDenied) false else e;
    }

    fn hasChanged(self: *const Self, info: ShaderFileInfo) bool {
        return if (self.file_info) |known| known.hasChanged(info) else true;
    }

    fn describe(self: *const Self, stat: std.Io.File.Stat, hash: ?u64) ShaderFileInfo {
        return .{
            .path = self.path,
            .last_modified = stat.mtime.nanoseconds,
            .size = stat.size,
            .content_hash = hash,
        };
    }

    const Loaded = struct { code: []align(@alignOf(u32)) const u8, info: ShaderFileInfo };

    fn read(self: *const Self) !Loaded {
        // Ask for the time first: a write in between then shows as a change.
        const stat = try std.Io.Dir.cwd().statFile(getIo(), self.path, .{});
        const code = try std.Io.Dir.cwd().readFileAllocOptions(
            getIo(),
            self.path,
            self.allocator,
            .limited(max_shader_size),
            .of(u32),
            null,
        );
        const hash = if (self.use_content_hash) std.hash.Wyhash.hash(0, code) else null;
        return .{ .code = code, .info = self.describe(stat, hash) };
    }

    fn replace(self: *Self, loaded: Loaded) err.Error!void {
        if (loaded.code.len % 4 != 0) return err.Error.InvalidSpirv;
        const spirv = std.mem.bytesAsSlice(u32, loaded.code);
        if (validation.validateSpirv(spirv) != .valid) return err.Error.InvalidSpirv;

        const create_info = types.ShaderModuleCreateInfo{ .code_size = loaded.code.len, .p_code = spirv.ptr };
        var new_module: types.ShaderModule = undefined;
        const result = self.dispatch.vkCreateShaderModule.?(self.device, &create_info, null, &new_module);
        if (result != .success) return err.fromVkResult(result);

        if (self.module) |old| self.dispatch.vkDestroyShaderModule.?(self.device, old, null);
        self.module = new_module;
        self.reload_count += 1;
        self.last_error = null;
        self.file_info = loaded.info;
    }

    /// Get the current shader module handle
    pub fn getModule(self: Self) ?types.ShaderModule {
        return self.module;
    }

    /// Check if the shader loaded successfully
    pub fn isValid(self: Self) bool {
        return self.module != null;
    }
};

// =============================================================================
// Tests
// =============================================================================

test {
    _ = @import("hot_reload_test.zig");
}

test "ShaderFileInfo change detection" {
    const info1 = ShaderFileInfo{
        .path = "test.spv",
        .last_modified = 1000,
        .size = 100,
    };

    const info2 = ShaderFileInfo{
        .path = "test.spv",
        .last_modified = 1000,
        .size = 100,
    };

    const info3 = ShaderFileInfo{
        .path = "test.spv",
        .last_modified = 2000,
        .size = 100,
    };

    const info4 = ShaderFileInfo{
        .path = "test.spv",
        .last_modified = 1000,
        .size = 200,
    };

    try std.testing.expect(!info1.hasChanged(info2));
    try std.testing.expect(info1.hasChanged(info3));
    try std.testing.expect(info1.hasChanged(info4));
}

test "ShaderFileInfo hash change detection" {
    const info1 = ShaderFileInfo{
        .path = "test.spv",
        .last_modified = 1000,
        .size = 100,
        .content_hash = 12345,
    };

    const info2 = ShaderFileInfo{
        .path = "test.spv",
        .last_modified = 1000,
        .size = 100,
        .content_hash = 12345,
    };

    const info3 = ShaderFileInfo{
        .path = "test.spv",
        .last_modified = 1000,
        .size = 100,
        .content_hash = 67890,
    };

    try std.testing.expect(!info1.hasChanged(info2));
    try std.testing.expect(info1.hasChanged(info3));
}

test "ShaderWatcher initialization" {
    const allocator = std.testing.allocator;
    var watcher = ShaderWatcher.init(allocator);
    defer watcher.deinit();

    try std.testing.expectEqual(@as(usize, 0), watcher.watchCount());
}
