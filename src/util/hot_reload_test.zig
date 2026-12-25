// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const err = @import("../vk/error.zig");
const fake = @import("../testing/fake_commands.zig");
const hot_reload = @import("hot_reload.zig");

const HotReloadShader = hot_reload.HotReloadShader;
const ShaderWatcher = hot_reload.ShaderWatcher;
const testing = std.testing;
const valid = std.mem.sliceAsBytes(&fake.spirv);
/// Two words more, as the size shows a change even with coarse times
const longer = valid ++ [_]u8{ 0, 0, 1, 0 } ** 2;

/// A file in a temporary directory, by its path from the working directory
const TestFile = struct {
    tmp: testing.TmpDir,
    path: []const u8,

    fn init(content: []const u8) !TestFile {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/shader.spv", .{&tmp.sub_path});
        errdefer testing.allocator.free(path);
        var self = TestFile{ .tmp = tmp, .path = path };
        try self.write(content);
        return self;
    }

    fn write(self: *TestFile, content: []const u8) !void {
        try self.tmp.dir.writeFile(testing.io, .{ .sub_path = "shader.spv", .data = content });
    }

    fn deinit(self: *TestFile) void {
        self.tmp.cleanup();
        testing.allocator.free(self.path);
    }
};

test "ENG-8270 a shader follows its file" {
    const ctx = fake.context(testing.allocator);
    var file = try TestFile.init(valid);
    defer file.deinit();
    var shader = try HotReloadShader.init(testing.allocator, ctx.device, ctx.device_dispatch, file.path);
    const first = shader.getModule().?;
    try testing.expect(!try shader.checkAndReload());

    try file.write(longer);
    try testing.expect(try shader.checkAndReload());
    try testing.expect(shader.getModule().? != first);
    try testing.expectEqual(1, fake.state.objects_live);
    try testing.expectEqual(2, shader.reload_count);
    try testing.expect(!try shader.checkAndReload());

    // A broken file keeps the module, and is tried once.
    try file.write("broken!");
    const second = shader.getModule().?;
    try testing.expectError(err.Error.InvalidSpirv, shader.checkAndReload());
    try testing.expectEqual(second, shader.getModule().?);
    try testing.expectEqual(err.Error.InvalidSpirv, shader.last_error.?);
    try testing.expect(!try shader.checkAndReload());

    try file.tmp.dir.deleteFile(testing.io, "shader.spv");
    try testing.expect(!try shader.checkAndReload());
    try testing.expectError(error.FileNotFound, shader.reload());
    try testing.expect(shader.isValid());

    shader.deinit();
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 a failed first load frees everything" {
    const ctx = fake.context(testing.allocator);
    var file = try TestFile.init(valid[0..18]);
    defer file.deinit();
    try testing.expectError(err.Error.InvalidSpirv, HotReloadShader.init(testing.allocator, ctx.device, ctx.device_dispatch, file.path));
    try testing.expectError(error.FileNotFound, HotReloadShader.init(testing.allocator, ctx.device, ctx.device_dispatch, "missing.spv"));
    try file.write(valid);
    fake.state.objects_allowed = 0;
    try testing.expectError(err.Error.OutOfDeviceMemory, HotReloadShader.init(testing.allocator, ctx.device, ctx.device_dispatch, file.path));
}

test "ENG-8270 the content hash finds changes that times and sizes hide" {
    const ctx = fake.context(testing.allocator);
    var file = try TestFile.init(longer);
    defer file.deinit();
    var shader = try HotReloadShader.init(testing.allocator, ctx.device, ctx.device_dispatch, file.path);
    defer shader.deinit();
    shader.use_content_hash = true;
    try shader.reload();
    try testing.expect(!try shader.checkAndReload());

    var changed = longer.*;
    changed[changed.len - 1] = 7;
    try file.write(&changed);
    // As if the clock had not moved
    const stat = try file.tmp.dir.statFile(testing.io, "shader.spv", .{});
    shader.file_info.?.last_modified = stat.mtime.nanoseconds;
    shader.use_content_hash = false;
    try testing.expect(!try shader.checkAndReload());
    shader.use_content_hash = true;
    try testing.expect(try shader.checkAndReload());
}

const Listener = struct {
    watcher: *ShaderWatcher,
    calls: u32 = 0,

    fn stop(path: []const u8, user_data: ?*anyopaque) void {
        const self: *Listener = @ptrCast(@alignCast(user_data.?));
        self.calls += 1;
        self.watcher.unwatch(path);
    }
};

test "ENG-8270 a watcher reports each change once and lets callbacks unwatch" {
    var file = try TestFile.init(valid);
    defer file.deinit();
    var watcher = ShaderWatcher.init(testing.allocator);
    defer watcher.deinit();
    var listener = Listener{ .watcher = &watcher };
    try testing.expectError(error.FileNotFound, watcher.watch("missing.spv", .{}));

    var path_buffer: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, "{s}", .{file.path});
    try watcher.watch(path, .{ .on_change = Listener.stop, .user_data = &listener, .use_content_hash = true });
    @memset(path, 'x'); // The watcher has a copy.
    try testing.expectEqualStrings(file.path, watcher.entries.items[0].file_info.path);
    try testing.expectEqual(0, try watcher.forceCheck());

    try file.write(longer);
    try testing.expectEqual(1, try watcher.forceCheck());
    try testing.expectEqual(1, listener.calls);
    try testing.expectEqual(0, watcher.watchCount());
    try testing.expectEqual(0, try watcher.forceCheck());
}

test "ENG-8270 a watcher waits for its interval and for missing files" {
    var file = try TestFile.init(valid);
    defer file.deinit();
    var watcher = ShaderWatcher.init(testing.allocator);
    defer watcher.deinit();
    // Longer than any computer has been running (ENG-8270)
    watcher.poll_interval_ns = std.math.maxInt(u64);
    try watcher.watch(file.path, .{});
    try testing.expectEqual(0, try watcher.poll());
    try file.write(longer);
    try testing.expectEqual(0, try watcher.poll());
    watcher.pause();
    try testing.expectEqual(0, try watcher.forceCheck());
    watcher.unpause();
    try testing.expectEqual(1, try watcher.poll());

    try file.tmp.dir.deleteFile(testing.io, "shader.spv");
    try testing.expectEqual(0, try watcher.forceCheck());
    try file.write(valid);
    try testing.expectEqual(1, try watcher.forceCheck());
}
