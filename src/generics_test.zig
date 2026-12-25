// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! A reference to a generic function compiles nothing: only a call does. These
//! are calls of the generic functions that no other unit test makes.

const std = @import("std");
const vulkan = @import("lib.zig");
const extensions = @import("compute/extensions.zig");
const fake = @import("testing/fake_commands.zig");
const resource_aliasing = @import("util/resource_aliasing.zig");
const reflection = @import("util/reflection.zig");

const testing = std.testing;

fn expectText(text: *std.Io.Writer.Allocating, parts: []const []const u8) !void {
    for (parts) |part| {
        if (std.mem.indexOf(u8, text.written(), part) == null) {
            std.debug.print("'{s}' is not in:\n{s}\n", .{ part, text.written() });
            return error.TextNotFound;
        }
    }
}

test "ENG-8270 the capabilities can be printed" {
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try extensions.printCapabilitiesSummary(.{
        .subgroup = .{
            .subgroup_size = 32,
            .supported_stages = .{ .compute = true },
            .supported_operations = .{ .ballot = true },
            .quad_operations_in_all_stages = false,
        },
        .descriptor_indexing = null,
        .ray_tracing = null,
        .video = null,
        .cooperative_matrix = .{
            .cooperative_matrix = true,
            .robust_buffer_access = false,
            .configurations = &.{.{
                .m = 8,
                .n = 16,
                .k = 32,
                .a_type = .float16,
                .b_type = @enumFromInt(1000491000), // of a vendor
                .c_type = .float32,
                .result_type = .float32,
                .scope = .subgroup,
            }},
        },
    }, &text.writer);
    try expectText(&text, &.{ "Size: 32", "Ballot: true", "M=8 N=16 K=32 (float16xother->float32)", "Video Queue: Not available" });
}

test "ENG-8270 the memory status can be printed" {
    var status = extensions.MemoryBudgetMonitor.MemoryStatus{
        .budget = std.mem.zeroes(extensions.MemoryBudgetInfo),
        .max_usage_ratio = 0.5,
        .critical_heap_count = 0,
        .warning_heap_count = 0,
        .level = .ok,
    };
    status.budget.heap_count = 1;
    status.budget.heaps[0].usage = 1 << 20;
    status.budget.heaps[0].budget = 2 << 20;
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try text.writer.print("{f}", .{status});
    try expectText(&text, &.{ "OK (max usage: 50.0%)", "Heap 0: 1.0 MB / 2.0 MB (50.0%)" });
}

test "ENG-8270 the reflection and aliasing summaries can be printed" {
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    var reflected = try reflection.ShaderReflection.init(testing.allocator, std.mem.sliceAsBytes(&fake.spirv));
    defer reflected.deinit();
    try reflected.printSummary(&text.writer);
    var pool = resource_aliasing.AliasingPool.init(testing.allocator, .{ .pool_size = 1024 * 1024 });
    defer pool.deinit();
    _ = try pool.allocate(1024, 256, .{ .start = 0, .end = 5 });
    try pool.printSummary(&text.writer);
    try expectText(&text, &.{ "Version: 1.0", "Resources: 1", "size=1024, lifetime=[0,5)" });
}

test "ENG-8270 a check can allow results that are no errors" {
    const allowed = &.{ .timeout, .not_ready };
    try testing.expectEqual(.timeout, try @import("vk/error.zig").checkAllowing(.timeout, allowed));
    try testing.expectEqual(.success, try @import("vk/error.zig").checkAllowing(.success, allowed));
    try testing.expectError(error.DeviceLost, @import("vk/error.zig").checkAllowing(.error_device_lost, allowed));
}

test "ENG-8270 spans take the request types that they document" {
    const Request = struct { method: []const u8, url: []const u8, route: []const u8 };
    const typed = Request{ .method = "GET", .url = "/", .route = "/" };
    // Without a tracer these do nothing.
    vulkan.observability.endClientSpan(vulkan.observability.startClientSpan(typed), 200);
    vulkan.observability.endServerSpan(vulkan.observability.startServerSpan(typed), 200);
}

test "ENG-8270 logged errors come back and are in the trace" {
    const vk_error = @import("vk/error.zig");
    const log = vk_error.ErrorLog.global();
    try testing.expect(log.isEnabled());
    try testing.expectEqual(error.OutOfDeviceMemory, vk_error.logError(error.OutOfDeviceMemory, "no memory", "64 MB"));
    try testing.expectEqualStrings("no memory", log.currentTrace().latest().?.message);
    try testing.expectEqual(error.DeviceLost, vk_error.logVkError(.error_device_lost, "submit", null));
    try testing.expectEqual(.error_device_lost, log.currentTrace().latest().?.vk_result.?);
}

test "ENG-8270 a dispatch with push constants binds and counts" {
    var ctx = fake.context(testing.allocator);
    ctx.device_properties.limits.max_compute_work_group_size = .{ 64, 64, 64 };
    ctx.device_properties.limits.max_compute_work_group_invocations = 64;
    ctx.device_properties.limits.max_compute_work_group_count = .{ 1000, 1000, 1000 };
    const dispatcher = vulkan.ComputeDispatcher.init(&ctx);
    const Push = extern struct { count: u32, add: u32 };
    const pipeline = vulkan.ComputePipeline{
        .pipeline = @ptrFromInt(0x100),
        .layout = @ptrFromInt(0x200),
        .device = ctx.device,
        .device_dispatch = ctx.device_dispatch,
    };
    dispatcher.dispatch1DWithPushConstants(fake.commandBuffer(), pipeline, 129, @ptrFromInt(0x300), Push, &.{ .count = 129, .add = 1 });
    try fake.expectCommands(&.{ .bind_pipeline, .bind_sets, .push_constants, .dispatch });
    try testing.expectEqual(@sizeOf(Push), fake.commands()[2].command.push_constants);
    const groups = dispatcher.calculateDispatch(.dim1D(129), null);
    try testing.expectEqual([3]u32{ groups.groups_x, 1, 1 }, fake.commands()[3].command.dispatch);
}

test "ENG-8270 a summary of the devices can be printed" {
    const multi_device = @import("compute/multi_device.zig");
    var device = std.mem.zeroInit(multi_device.PhysicalDeviceHandle, .{
        .handle = @as(vulkan.vk.types.PhysicalDevice, @ptrFromInt(0x100)),
        .instance = @as(vulkan.vk.types.Instance, @ptrFromInt(0x200)),
        .allocator = testing.allocator,
        .compute_queue_family = @as(?u32, 0),
    });
    device.properties.device_type = .discrete_gpu;
    device.properties.device_name[0..4].* = "fake".*;
    device.memory_properties.memory_heap_count = 1;
    device.memory_properties.memory_heaps[0] = .{ .size = 2 << 20, .flags = .{ .device_local = true } };
    var devices = [_]multi_device.PhysicalDeviceHandle{device};
    var context: multi_device.MultiDeviceContext = undefined;
    context.devices = &devices;
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try context.printSummary(&text.writer);
    try expectText(&text, &.{ "Found 1 Vulkan device(s)", "[0] fake", "discrete_gpu, Memory: 2 MB", "Compute: yes, Timestamps: no" });
}

test "ENG-8270 typed data goes through a pooled buffer" {
    var ctx = fake.context(testing.allocator);
    ctx.device_properties.limits.max_storage_buffer_range = 1 << 20;
    var pool = vulkan.PooledAllocator.init(ctx.device, ctx.device_dispatch, ctx.memory_properties, testing.allocator, .{});
    defer pool.deinit();
    var buffer = try vulkan.PooledBuffer.init(&pool, &ctx, 64, .staging);
    defer buffer.deinit(&pool);
    try buffer.writeSlice(u32, &.{ 1, 2, 3 });
    var values: [3]u32 = undefined;
    try buffer.readSlice(u32, &values);
    try testing.expectEqual([_]u32{ 1, 2, 3 }, values);
    const too_long: [17]u32 = @splat(0);
    try testing.expectError(error.InvalidArgument, buffer.writeSlice(u32, &too_long));
}
