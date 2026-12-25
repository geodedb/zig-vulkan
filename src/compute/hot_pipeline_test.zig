// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const err = @import("../vk/error.zig");
const fake = @import("../testing/fake_commands.zig");
const pipeline = @import("pipeline.zig");
const HotReloadablePipeline = @import("hot_pipeline.zig").HotReloadablePipeline;

const testing = std.testing;
const valid = std.mem.sliceAsBytes(&fake.spirv);
const longer = valid ++ [_]u8{ 0, 0, 1, 0 } ** 2;

const Reloads = struct {
    var good: u32 = 0;
    var bad: u32 = 0;
    fn count(success: bool, _: ?*anyopaque) void {
        if (success) good += 1 else bad += 1;
    }
};

fn write(tmp: testing.TmpDir, data: []const u8) !void {
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "shader.spv", .data = data });
}

test "ENG-8270 a hot pipeline follows its file and survives broken ones" {
    Reloads.good = 0;
    Reloads.bad = 0;
    var ctx = fake.context(testing.allocator);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp, valid);
    var buffer: [64]u8 = undefined;
    const path = try std.fmt.bufPrint(&buffer, ".zig-cache/tmp/{s}/shader.spv", .{&tmp.sub_path});
    var layout = try pipeline.DescriptorSetLayout.init(&ctx, &.{.{ .binding = 0, .descriptor_type = .storage_buffer }});

    var hot = try HotReloadablePipeline.init(&ctx, testing.allocator, layout, .{ .size = 4 }, .{
        .shader_path = path,
        .poll_interval_ns = 0,
        .on_reload = Reloads.count,
    });
    // The two layouts and the pipeline; the shader module is gone.
    try testing.expectEqual(3, fake.state.objects_live);
    const first = hot.getHandle();
    try testing.expectEqual(0, try hot.poll());

    try write(tmp, longer);
    try testing.expectEqual(1, try hot.poll());
    try testing.expect(hot.getHandle() != first);
    try testing.expectEqual(3, fake.state.objects_live);

    const second = hot.getHandle();
    try write(tmp, "broken!");
    try testing.expectEqual(0, try hot.poll());
    try testing.expect(!hot.getStats().last_reload_success);
    try write(tmp, valid);
    hot.pauseWatching();
    try testing.expectEqual(0, try hot.poll());
    hot.resumeWatching();
    // Without knowing that the device is done, the old pipeline must stay.
    fake.state.idle_result = .error_out_of_host_memory;
    try testing.expectEqual(0, try hot.poll());
    try testing.expectEqual(second, hot.getHandle());
    try testing.expectEqual(3, fake.state.objects_live);
    fake.state.idle_result = .error_device_lost;
    try testing.expectEqual(1, hot.reload());
    try testing.expectEqual(2, Reloads.good);
    try testing.expectEqual(2, Reloads.bad);

    const cmd = fake.commandBuffer();
    hot.bindWithDescriptors(cmd, @ptrFromInt(0x9000));
    hot.pushConstants(cmd, u32, &7);
    hot.dispatch(cmd, 1, 2, 3);
    try fake.expectCommands(&.{ .bind_pipeline, .bind_sets, .push_constants, .dispatch });

    hot.deinit();
    layout.deinit();
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 a hot pipeline that cannot start frees everything" {
    var ctx = fake.context(testing.allocator);
    var layout = try pipeline.DescriptorSetLayout.init(&ctx, &.{});
    defer layout.deinit();
    try testing.expectError(error.FileNotFound, HotReloadablePipeline.init(&ctx, testing.allocator, layout, null, .{
        .shader_path = "missing.spv",
    }));
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp, valid);
    var buffer: [64]u8 = undefined;
    const path = try std.fmt.bufPrint(&buffer, ".zig-cache/tmp/{s}/shader.spv", .{&tmp.sub_path});
    // The shader module, then the pipeline layout, then the pipeline
    for (0..3) |allowed| {
        fake.state.objects_allowed = fake.state.objects_created + @as(u32, @intCast(allowed));
        try testing.expectError(err.Error.OutOfDeviceMemory, HotReloadablePipeline.init(&ctx, testing.allocator, layout, null, .{
            .shader_path = path,
        }));
        try testing.expectEqual(1, fake.state.objects_live);
    }
}

test "ENG-8270 a shader module accepts bytes at any address" {
    var ctx = fake.context(testing.allocator);
    var buffer: [valid.len + 1]u8 align(4) = undefined;
    @memcpy(buffer[1..], valid);
    var shader = try pipeline.ShaderModule.initFromBytes(&ctx, buffer[1..]);
    shader.deinit();
}

test "ENG-8270 a pipeline takes many specialization constants" {
    var ctx = fake.context(testing.allocator);
    var shader = try pipeline.ShaderModule.initFromSpirv(&ctx, &fake.spirv);
    defer shader.deinit();
    var layout = try pipeline.DescriptorSetLayout.init(&ctx, &.{});
    defer layout.deinit();
    var data: [40]u32 = undefined;
    var entries: [40]pipeline.SpecializationEntry = undefined;
    for (&data, &entries, 0..) |*value, *entry, i| {
        value.* = @intCast(i);
        entry.* = .{ .id = @intCast(i), .offset = @intCast(i * 4), .size = 4 };
    }
    var result = try pipeline.ComputePipeline.initWithSpecialization(&ctx, shader, "main", layout, null, .{
        .entries = &entries,
        .data = std.mem.sliceAsBytes(&data),
    });
    defer result.deinit();
    try testing.expectEqual(40, fake.state.specialization_entry_count);
    try testing.expectEqual(39 * 4, fake.state.specialization_entries[39].offset);
}

test "ENG-8270 pipeline cache data has the size that the driver wrote" {
    var ctx = fake.context(testing.allocator);
    var cache = try pipeline.PipelineCache.init(&ctx);
    defer cache.deinit();
    // It may shrink or grow between the two questions.
    inline for (.{ .{ 64, 40, 40 }, .{ 64, 100, 64 } }) |sizes| {
        fake.state.cache_sizes = .{ sizes[0], sizes[1] };
        const data = try cache.getData(testing.allocator);
        defer testing.allocator.free(data);
        try testing.expectEqual(sizes[2], data.len);
    }
    try testing.expectError(err.Error.InvalidArgument, cache.merge(cache));
}

test "ENG-8270 saving a pipeline cache replaces the file as a whole" {
    const io = testing.io;
    var ctx = fake.context(testing.allocator);
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/cache", .{tmp.sub_path});
    defer testing.allocator.free(path);
    var persistent = try pipeline.PersistentPipelineCache.init(&ctx, .{ .cache_path = path, .auto_save = false });
    defer persistent.deinit();

    for ([_]bool{ false, true }) |use_persistent| {
        try tmp.dir.writeFile(io, .{ .sub_path = "cache", .data = "old" });
        // Whoever has the old file open keeps it: nothing was written into it.
        const old = try tmp.dir.openFile(io, "cache", .{});
        defer old.close(io);
        fake.state.cache_sizes = .{ 64, 64 };
        if (use_persistent) try persistent.save() else try persistent.getInner().saveToFile(testing.allocator, path);

        try testing.expectEqual(3, (try old.stat(io)).size);
        const saved = try tmp.dir.readFileAlloc(io, "cache", testing.allocator, .unlimited);
        defer testing.allocator.free(saved);
        try testing.expectEqualSlices(u8, &@as([64]u8, @splat(0xAA)), saved);
    }

    // No temporary files stay behind.
    var files: usize = 0;
    var entries = tmp.dir.iterate();
    while (try entries.next(io)) |_| files += 1;
    try testing.expectEqual(1, files);
}
