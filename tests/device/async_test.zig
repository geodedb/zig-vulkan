// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Queues, timeline semaphores, the async coordinator and sync points

const std = @import("std");
const vulkan = @import("vulkan");
const kit_mod = @import("kit.zig");
const types = vulkan.vk.types;
const Kit = kit_mod.Kit;
const Access = vulkan.ResourceAccess;
const second_ns = std.time.ns_per_s;

const all_queues = vulkan.DeviceFeatures{ .timeline_semaphore = true, .dedicated_queues = true };

test "ENG-8270 async coordinator with a transfer queue" {
    try kit_mod.onEachDevice(.{ .features = all_queues }, runFrames);
}

test "ENG-8270 async coordinator on the compute queue alone" {
    try kit_mod.onEachDevice(.{ .features = .{ .timeline_semaphore = true } }, runFrames);
}

test "ENG-8270 async coordinator with fences" {
    try kit_mod.onEachDevice(.{}, runFrames);
}

fn runFrames(ctx: *vulkan.Context) !void {
    var kit = try Kit.init(ctx);
    defer kit.deinit();
    var coordinator = try vulkan.AsyncCoordinator.init(ctx, kit_mod.allocator, .{ .frame_count = 3 });
    defer coordinator.deinit();
    var sync = vulkan.SyncManager.init(kit_mod.allocator, &coordinator);
    defer sync.deinit();
    const sets = [_]types.DescriptorSet{ try kit.descriptorSet(0, 1), try kit.descriptorSet(1, 0) };

    // More frames than slots, so that each slot is used again
    for (0..7) |_| {
        try coordinator.beginFrame();
        try coordinator.scheduleTransfer(&kit.staging, &kit.buffers[0], .upload);
        for (0..4) |i| try coordinator.scheduleCompute(.{
            .pipeline = kit.pipeline.pipeline,
            .layout = kit.pipeline.layout,
            .descriptor_sets = &.{sets[i % 2]},
            .push_constants = std.mem.asBytes(&kit_mod.push),
            .workgroups = .{ kit_mod.group_count, 1, 1 },
            .reads = &.{Access.read(kit.buffer(i % 2))},
            .writes = &.{Access.write(kit.buffer((i + 1) % 2))},
        });
        try coordinator.scheduleTransfer(&kit.buffers[0], &kit.buffers[2], .copy);
        try coordinator.scheduleTransfer(&kit.buffers[2], &kit.readback, .download);
        try sync.signal("results");
        try coordinator.endFrame();
        try std.testing.expect(try sync.waitTimeout("results", 10 * second_ns));
        try kit.expectReadback(16, 15);
    }
    try expectCallback(&sync);
    try coordinator.waitAll();
    try std.testing.expectEqual(0, coordinator.framesInFlight());
}

fn expectCallback(sync: *vulkan.SyncManager) !void {
    const Counter = struct {
        fn count(raw: ?*anyopaque) void {
            const calls: *u32 = @ptrCast(@alignCast(raw.?));
            calls.* += 1;
        }
    };
    var calls: u32 = 0;
    try sync.waitAsync("results", Counter.count, &calls);
    try sync.processPendingWaits();
    try sync.processPendingWaits();
    try std.testing.expectEqual(1, calls);
    try std.testing.expectError(error.SyncPointNotFound, sync.wait("nothing"));
}

test "ENG-8270 a buffer written outside goes to the transfer queue" {
    try kit_mod.onEachDevice(.{ .features = all_queues }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var coordinator = try vulkan.AsyncCoordinator.init(ctx, kit_mod.allocator, .{});
            defer coordinator.deinit();
            try kit_mod.runCommands(ctx, step, .{ &kit, try kit.descriptorSet(0, 1) });
            try coordinator.declareOwner(&kit.buffers[1], .compute);
            try coordinator.beginFrame();
            try coordinator.scheduleTransfer(&kit.buffers[1], &kit.readback, .download);
            try coordinator.endFrame();
            try coordinator.waitAll();
            try kit.expectReadback(2, 1);
        }

        fn step(cmd: types.CommandBuffer, kit: *Kit, set: types.DescriptorSet) !void {
            const dispatch = kit.ctx.device_dispatch;
            vulkan.Transfer.copy(dispatch, cmd, kit.staging, kit.buffers[0], null);
            vulkan.Transfer.barrierTransferToCompute(dispatch, cmd, kit.buffers[0]);
            kit.pipeline.bind(cmd);
            kit.pipeline.bindDescriptorSet(cmd, set);
            kit.pipeline.pushConstants(cmd, kit_mod.Push, &kit_mod.push);
            kit.pipeline.dispatch(cmd, kit_mod.group_count, 1, 1);
        }
    }.run);
}

test "ENG-8270 an uploaded buffer is read by a shader and as arguments" {
    try kit_mod.onEachDevice(.{ .features = all_queues }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var coordinator = try vulkan.AsyncCoordinator.init(ctx, kit_mod.allocator, .{});
            defer coordinator.deinit();
            // The arguments of the second dispatch, and the input of the first
            var words: [kit_mod.item_count]u32 = undefined;
            for (&words, 0..) |*word, i| word.* = @intCast(i);
            words[0..3].* = .{ kit_mod.group_count, 1, 1 };
            try kit.staging.writeSlice(u32, &words);
            const sets = [_]types.DescriptorSet{ try kit.descriptorSet(0, 1), try kit.descriptorSet(1, 2) };

            try coordinator.beginFrame();
            try coordinator.scheduleTransfer(&kit.staging, &kit.buffers[0], .upload);
            try coordinator.scheduleCompute(.{
                .pipeline = kit.pipeline.pipeline,
                .layout = kit.pipeline.layout,
                .descriptor_sets = &.{sets[0]},
                .push_constants = std.mem.asBytes(&kit_mod.push),
                .workgroups = .{ kit_mod.group_count, 1, 1 },
                .reads = &.{Access.read(kit.buffer(0))},
                .writes = &.{Access.write(kit.buffer(1))},
            });
            const cmd = try coordinator.beginCompute(&.{&.{
                Access.read(kit.buffer(1)),
                Access.write(kit.buffer(2)),
                .{
                    .resource = .{ .buffer = kit.buffer(0) },
                    .stage = .{ .draw_indirect = true },
                    .access = .{ .indirect_command_read = true },
                },
            }});
            kit.pipeline.bind(cmd);
            kit.pipeline.bindDescriptorSet(cmd, sets[1]);
            kit.pipeline.pushConstants(cmd, kit_mod.Push, &kit_mod.push);
            ctx.device_dispatch.vkCmdDispatchIndirect.?(cmd, kit.buffer(0), 0);
            try coordinator.scheduleTransfer(&kit.buffers[2], &kit.readback, .download);
            try coordinator.endFrame();
            try coordinator.waitAll();

            var values: [kit_mod.item_count]u32 = undefined;
            try kit.readback.readSlice(u32, &values);
            for (values, words) |value, word| try std.testing.expectEqual(word * 4 + 3, value);
        }
    }.run);
}

test "ENG-8270 a coordinator can be freed while frames run" {
    try kit_mod.onEachDevice(.{ .features = all_queues }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var coordinator = try vulkan.AsyncCoordinator.init(ctx, kit_mod.allocator, .{});
            defer coordinator.deinit();
            for (0..2) |_| {
                try coordinator.beginFrame();
                try coordinator.scheduleTransfer(&kit.staging, &kit.buffers[0], .upload);
                try coordinator.scheduleTransfer(&kit.buffers[0], &kit.buffers[1], .copy);
                try coordinator.endFrame();
            }
        }
    }.run);
}

test "ENG-8270 timeline semaphore: values and timeouts" {
    try kit_mod.onEachDevice(.{ .features = .{ .timeline_semaphore = true } }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var timeline = try vulkan.TimelineSemaphore.init(ctx, 5);
            defer timeline.deinit();
            try std.testing.expectEqual(5, try timeline.getValue());
            try std.testing.expect(try timeline.wait(5, 0));
            try std.testing.expect(!try timeline.wait(6, std.time.ns_per_ms));
            try timeline.signal(6);
            try std.testing.expect(try timeline.wait(6, 0));
            try std.testing.expectEqual(6, try timeline.getValue());
        }
    }.run);
}

test "ENG-8270 a timeline semaphore needs the feature" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            try std.testing.expectError(error.FeatureNotPresent, vulkan.TimelineSemaphore.init(ctx, 0));
        }
    }.run);
}

test "ENG-8270 a buffer changes to the transfer queue and back" {
    try kit_mod.onEachDevice(.{ .features = .{ .dedicated_queues = true } }, handOverAndBack);
}

test "ENG-8270 queue manager without other queues" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var queues = try vulkan.QueueManager.init(ctx);
            const capabilities = queues.getCapabilities();
            queues.deinit();
            try std.testing.expect(!capabilities.has_dedicated_transfer);
            try std.testing.expect(!capabilities.has_async_compute);
            try handOverAndBack(ctx);
        }
    }.run);
}

const Commands = [4]vulkan.CommandBuffer;

fn handOverAndBack(ctx: *vulkan.Context) !void {
    var kit = try Kit.init(ctx);
    defer kit.deinit();
    var queues = try vulkan.QueueManager.init(ctx);
    defer queues.deinit();
    var coordinator = vulkan.CrossQueueCoordinator.init(&queues, kit_mod.allocator);
    defer coordinator.deinit();

    var commands: Commands = undefined;
    for (&commands, [_]vulkan.QueueType{ .transfer, .compute, .transfer, .async_compute }) |*cmd, queue| {
        cmd.* = try queues.allocateCommandBuffer(queue);
        try cmd.begin();
    }
    defer for (&commands) |*cmd| cmd.deinit();
    try recordRoundTrip(&kit, &coordinator, &commands);
    for (&commands) |*cmd| try cmd.end();

    var fence = try vulkan.Fence.init(ctx, false);
    defer fence.deinit();
    // One semaphore carries both changes, one after the other.
    const semaphore = try coordinator.getSemaphore(ctx);
    try queues.submitTransfer(commands[0], null, semaphore, null);
    try queues.submitCompute(commands[1], semaphore, null, null);
    try queues.waitAll();
    try queues.submitAsyncCompute(commands[3], null, null, null);
    try queues.waitAll();
    try kit_mod.runCommands(ctx, recordRelease, .{ &kit, &queues });
    try queues.submitTransfer(commands[2], null, null, fence);
    try std.testing.expect(try fence.wait(10 * second_ns));
    try queues.waitAll();
    try kit.expectReadback(2, 1);
}

/// Upload on the transfer queue, one step on the compute queue, download on the
/// transfer queue again. The last hand-over is recorded in `recordRelease`.
fn recordRoundTrip(kit: *Kit, coordinator: *vulkan.CrossQueueCoordinator, commands: *Commands) !void {
    const dispatch = kit.ctx.device_dispatch;
    vulkan.Transfer.copy(dispatch, commands[0].handle, kit.staging, kit.buffers[0], null);
    try coordinator.transferToComputeQueue(kit.ctx, kit.buffer(0), &commands[0], &commands[1]);
    const cmd = commands[1].handle;
    kit.pipeline.bind(cmd);
    kit.pipeline.bindDescriptorSet(cmd, try kit.descriptorSet(0, 1));
    kit.pipeline.pushConstants(cmd, kit_mod.Push, &kit_mod.push);
    kit.pipeline.dispatch(cmd, kit_mod.group_count, 1, 1);

    try acquireForTransfer(kit, coordinator.queue_manager, &commands[2]);
    vulkan.Transfer.copy(dispatch, commands[2].handle, kit.buffers[1], kit.readback, null);
    vulkan.Transfer.barrier(dispatch, commands[2].handle, kit.readback, .{ .transfer = true }, .{ .host = true }, .{ .transfer_write = true }, .{ .host_read = true });
}

fn toTransferQueue(kit: *Kit, queues: *vulkan.QueueManager) !vulkan.QueueSync {
    var sync = vulkan.QueueSync.init(kit_mod.allocator);
    errdefer sync.deinit();
    try sync.addBufferTransfer(.{
        .src_queue_family = kit.ctx.compute_queue_family,
        .dst_queue_family = queues.getCapabilities().transfer_queue_family,
        .buffer = kit.buffer(1),
        .offset = 0,
        .size = types.WHOLE_SIZE,
    });
    return sync;
}

fn acquireForTransfer(kit: *Kit, queues: *vulkan.QueueManager, cmd: *vulkan.CommandBuffer) !void {
    var sync = try toTransferQueue(kit, queues);
    defer sync.deinit();
    sync.recordAcquireBarriers(cmd, .{ .shader_write = true }, .{ .transfer_read = true }, .{ .compute_shader = true }, .{ .transfer = true });
}

fn recordRelease(handle: types.CommandBuffer, kit: *Kit, queues: *vulkan.QueueManager) !void {
    var sync = try toTransferQueue(kit, queues);
    defer sync.deinit();
    var cmd = vulkan.CommandBuffer{
        .handle = handle,
        .pool = kit.ctx.command_pool,
        .device = kit.ctx.device,
        .dispatch = kit.ctx.device_dispatch,
    };
    // Without a change of the queue family there is nothing to release.
    if (!sync.hasPendingTransfers()) vulkan.Transfer.barrierComputeToTransfer(kit.ctx.device_dispatch, handle, kit.buffers[1]);
    sync.recordReleaseBarriers(&cmd, .{ .shader_write = true }, .{ .transfer_read = true }, .{ .compute_shader = true }, .{ .transfer = true });
}
