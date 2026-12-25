// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const err = @import("../vk/error.zig");
const types = @import("../vk/types.zig");
const fake = @import("../testing/fake_commands.zig");
const Context = @import("../compute/context.zig").Context;
const pipeline = @import("../compute/pipeline.zig");
const template = @import("template.zig");

const testing = std.testing;
const layout: types.DescriptorSetLayout = @ptrFromInt(0x100);
const set: types.DescriptorSet = @ptrFromInt(0x200);
const pipeline_layout: types.PipelineLayout = @ptrFromInt(0x300);

fn buffer(n: usize) types.Buffer {
    return @ptrFromInt(0x1000 * (n + 1));
}

test "ENG-8270 template data has the layout that Vulkan reads" {
    inline for (.{ .{ template.BufferData, types.DescriptorBufferInfo }, .{ template.ImageData, types.DescriptorImageInfo } }) |pair| {
        try testing.expectEqual(@sizeOf(pair[1]), @sizeOf(pair[0]));
        inline for (@typeInfo(pair[0]).@"struct".fields, @typeInfo(pair[1]).@"struct".fields) |ours, theirs| {
            try testing.expectEqual(@offsetOf(pair[1], theirs.name), @offsetOf(pair[0], ours.name));
        }
    }
}

test "ENG-8270 a template updates every binding" {
    var ctx = fake.context(testing.allocator);
    var builder = template.TemplateBuilder.init(testing.allocator);
    defer builder.deinit();
    _ = try builder.addBuffer(4, .storage_buffer);
    _ = try builder.addBufferArray(6, .uniform_buffer, 2);
    var update_template = try builder.build(&ctx, layout, "test");
    try testing.expectEqual(builder.getDataSize(), update_template.data_size);
    try testing.expectEqual(4, fake.state.template_entries[0].dst_binding);
    try testing.expectEqual(2, fake.state.template_entries[1].descriptor_count);
    try testing.expectEqual(@sizeOf(template.BufferData), fake.state.template_entries[1].stride);

    var data: [256]u8 align(template.data_alignment) = undefined;
    var writer = template.UpdateDataBuilder.init(&data);
    _ = writer.writeBuffer(buffer(0), 16, 0).writeBuffer(buffer(1), 0, 64).writeBuffer(buffer(2), 0, 64);
    try update_template.update(set, &data);
    try testing.expectEqual(buffer(0), fake.state.template_buffers[0].buffer);
    try testing.expectEqual(16, fake.state.template_buffers[0].offset);
    try testing.expectEqual(types.WHOLE_SIZE, fake.state.template_buffers[0].range);
    try testing.expectEqual(buffer(1), fake.state.template_buffers[1].buffer);

    const invalid = err.Error.InvalidArgument;
    try testing.expectError(invalid, update_template.update(set, data[0 .. update_template.data_size - 1]));
    try testing.expectError(invalid, update_template.update(set, data[1..]));
    update_template.deinit();
    try testing.expectEqual(0, fake.state.objects_live);
}

fn useCache(allocator: std.mem.Allocator, ctx: *Context) !void {
    var cache = template.TemplateCache.init(allocator, ctx);
    defer cache.deinit();
    _ = try cache.getOrCreate("a", layout, &.{.{ .binding = 0, .descriptor_type = .storage_buffer, .offset = 0 }});
}

test "ENG-8270 a template cache finds, checks and removes templates" {
    var ctx = fake.context(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, useCache, .{&ctx});
    try testing.expectEqual(0, fake.state.objects_live);

    var cache = template.TemplateCache.init(testing.allocator, &ctx);
    defer cache.deinit();
    const entries = [_]template.TemplateEntry{.{ .binding = 0, .descriptor_type = .storage_buffer, .offset = 0 }};
    const first = try cache.getOrCreate("a", layout, &entries);
    try testing.expectEqual(first, try cache.getOrCreate("a", layout, &entries));
    const other_layout: types.DescriptorSetLayout = @ptrFromInt(0x900);
    try testing.expectError(err.Error.InvalidArgument, cache.getOrCreate("a", other_layout, &entries));
    fake.state.objects_allowed = 0;
    try testing.expectError(err.Error.OutOfDeviceMemory, cache.getOrCreate("b", layout, &entries));
    try testing.expectEqual(1, cache.count());
    cache.remove("a");
    try testing.expectEqual(null, cache.get("a"));
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 templates need Vulkan 1.1 and sensible entries" {
    var ctx = fake.context(testing.allocator);
    const init = template.UpdateTemplate.init;
    try testing.expectError(err.Error.InvalidArgument, init(testing.allocator, &ctx, layout, &.{}, "a"));
    try testing.expectError(err.Error.InvalidArgument, init(testing.allocator, &ctx, layout, &.{
        .{ .binding = 0, .descriptor_type = .storage_buffer, .offset = 4 },
    }, "a"));
    ctx.api_version = types.API_VERSION_1_0;
    try testing.expectError(err.Error.FeatureNotPresent, init(testing.allocator, &ctx, layout, &.{
        .{ .binding = 0, .descriptor_type = .storage_buffer, .offset = 0 },
    }, "a"));
}

test "ENG-8270 pushed descriptors point at their own data" {
    var ctx = fake.context(testing.allocator);
    var updater = template.PushDescriptorUpdater.init(testing.allocator, &ctx);
    defer updater.deinit();
    // Enough to move the list while it grows
    for (0..7) |i| try updater.pushBuffer(@intCast(i), .storage_buffer, buffer(i), i * 256, 0);
    try updater.pushImage(7, .storage_image, null, @ptrFromInt(0x40), .general);
    try testing.expectError(err.Error.InvalidArgument, updater.pushBuffer(8, .storage_buffer_dynamic, buffer(8), 0, 0));

    const cmd = fake.commandBuffer();
    try testing.expectError(err.Error.FeatureNotPresent, updater.push(cmd, pipeline_layout, 0));
    ctx.options.features.push_descriptor = true;
    try updater.push(cmd, pipeline_layout, 0);
    try testing.expectEqual(8, fake.state.push_count);
    for (fake.state.pushes[0..7], 0..) |push, i| {
        try testing.expectEqual(i, push.binding);
        try testing.expectEqual(buffer(i), push.buffer.?.buffer);
        try testing.expectEqual(i * 256, push.buffer.?.offset);
        try testing.expectEqual(types.WHOLE_SIZE, push.buffer.?.range);
    }
    try testing.expectEqual(.general, fake.state.pushes[7].image.?.image_layout);
    updater.reset();
    fake.state.push_count = 0;
    try updater.push(cmd, pipeline_layout, 0);
    try testing.expectEqual(0, fake.state.push_count);
}

test "ENG-8270 a push descriptor layout needs the feature and has the flag" {
    var ctx = fake.context(testing.allocator);
    const init = pipeline.DescriptorSetLayout.initPushDescriptor;
    try testing.expectError(err.Error.FeatureNotPresent, init(&ctx, &.{}));
    ctx.options.features.push_descriptor = true;
    try testing.expectError(err.Error.InvalidArgument, init(&ctx, &.{.{ .binding = 0, .descriptor_type = .uniform_buffer_dynamic }}));
    var push_layout = try init(&ctx, &.{.{ .binding = 0, .descriptor_type = .storage_buffer }});
    defer push_layout.deinit();
    try testing.expectEqual(1, fake.state.set_layout_flags);
}
