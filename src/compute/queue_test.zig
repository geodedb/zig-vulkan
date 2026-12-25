// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("context.zig").Context;
const command = @import("command.zig");
const queue = @import("queue.zig");
const fake = @import("../testing/fake_commands.zig");

const testing = std.testing;
const buffer: types.Buffer = @ptrFromInt(0xa000);
const image: types.Image = @ptrFromInt(0xb000);
const written = types.AccessFlags{ .shader_write = true };
const read = types.AccessFlags{ .transfer_read = true };
const compute = types.PipelineStageFlags{ .compute_shader = true };
const transfer = types.PipelineStageFlags{ .transfer = true };

fn commandBuffer(ctx: *Context) command.CommandBuffer {
    return .{ .handle = fake.commandBuffer(), .pool = ctx.command_pool, .device = ctx.device, .dispatch = ctx.device_dispatch };
}

fn semaphore(ctx: *Context, address: usize) command.Semaphore {
    return .{ .handle = @ptrFromInt(address), .device = ctx.device, .dispatch = ctx.device_dispatch };
}

/// With three queue families
fn threeQueues() Context {
    var ctx = fake.asyncContext(testing.allocator);
    ctx.async_compute_queue_family = fake.async_compute_family;
    return ctx;
}

const Half = enum { release, acquire };

/// What Vulkan requires of the halves of an ownership transfer
fn expectHalf(half: Half, barrier: fake.Barrier) !void {
    try testing.expectEqual(fake.compute_family, barrier.src_family);
    try testing.expectEqual(fake.transfer_family, barrier.dst_family);
    switch (half) {
        .release => {
            try testing.expectEqual(compute, barrier.src_stage);
            try testing.expectEqual(written, barrier.src_access);
            try testing.expectEqual(types.PipelineStageFlags{ .bottom_of_pipe = true }, barrier.dst_stage);
            try testing.expectEqual(types.AccessFlags{}, barrier.dst_access);
        },
        .acquire => {
            // Any earlier stage could come before the semaphore.
            try testing.expectEqual(types.PipelineStageFlags{ .all_commands = true }, barrier.src_stage);
            try testing.expectEqual(types.AccessFlags{}, barrier.src_access);
            try testing.expectEqual(transfer, barrier.dst_stage);
            try testing.expectEqual(read, barrier.dst_access);
        },
    }
}

test "ENG-8270 QueueSync records matching halves of a transfer" {
    var ctx = fake.context(testing.allocator);
    var cmd = commandBuffer(&ctx);
    var sync = queue.QueueSync.init(testing.allocator);
    defer sync.deinit();
    // More than fit into one command, and an image
    for (0..17) |_| try sync.addBufferTransfer(.{
        .src_queue_family = fake.compute_family,
        .dst_queue_family = fake.transfer_family,
        .buffer = buffer,
        .offset = 0,
        .size = types.WHOLE_SIZE,
    });
    try sync.addImageTransfer(.{
        .src_queue_family = fake.compute_family,
        .dst_queue_family = fake.transfer_family,
        .image = image,
        .old_layout = .general,
        .new_layout = .transfer_src_optimal,
        .subresource_range = std.mem.zeroes(types.ImageSubresourceRange),
    });
    sync.recordReleaseBarriers(&cmd, written, read, compute, transfer);
    sync.recordAcquireBarriers(&cmd, written, read, compute, transfer);

    try testing.expectEqual(6, fake.count(.barrier));
    for ([_]Half{ .release, .acquire }, 0..) |half, i| {
        for ([_]u32{ 16, 1, 1 }, 0..) |count, j| {
            const barrier = fake.barrier(i * 3 + j).?;
            try expectHalf(half, barrier);
            try testing.expectEqual(count, barrier.count);
            try testing.expectEqual(if (j < 2) buffer else null, barrier.buffer);
            try testing.expectEqual(if (j < 2) null else image, barrier.image);
        }
    }
    sync.clear();
    try testing.expect(!sync.hasPendingTransfers());
}

test "ENG-8270 the queue manager submits to its queues with the semaphores" {
    var ctx = threeQueues();
    {
        var queues = try queue.QueueManager.init(&ctx);
        defer queues.deinit();
        const cmd = commandBuffer(&ctx);
        const wait = semaphore(&ctx, 0x100);
        const signal = semaphore(&ctx, 0x200);
        const fence = command.Fence{ .handle = @ptrFromInt(0x300), .device = ctx.device, .dispatch = ctx.device_dispatch };
        try queues.submitCompute(cmd, wait, signal, fence);
        try queues.submitTransfer(cmd, wait, signal, fence);
        try queues.submitAsyncCompute(cmd, wait, signal, fence);
        const expected = [_]types.Queue{ fake.compute_queue, fake.transfer_queue, fake.async_compute_queue };
        try testing.expectEqual(expected.len, fake.submits().len);
        for (expected, fake.submits()) |target, submit| {
            try testing.expectEqual(target, submit.queue);
            try testing.expectEqual(cmd.handle, submit.cmd.?);
            try testing.expectEqual(wait.handle, submit.wait.?);
            try testing.expectEqual(types.PipelineStageFlags{ .all_commands = true }, submit.wait_stage);
            try testing.expectEqual(signal.handle, submit.signal.?);
            try testing.expectEqual(fence.handle, submit.fence.?);
        }
        try queues.submitCompute(cmd, null, null, null);
        const plain = fake.submits()[3];
        try testing.expect(plain.wait == null and plain.signal == null and plain.fence == null);

        try queues.waitAll();
        try testing.expectEqualSlices(types.Queue, &expected, fake.state.idle_queues[0..fake.state.idle_queue_count]);
        fake.state.submit_result = .error_device_lost;
        try testing.expectError(err.Error.DeviceLost, queues.submitTransfer(cmd, null, null, null));
    }
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 the queue manager has a command pool for each queue family" {
    var ctx = threeQueues();
    {
        var queues = try queue.QueueManager.init(&ctx);
        defer queues.deinit();
        const capabilities = queues.getCapabilities();
        try testing.expect(capabilities.has_dedicated_transfer and capabilities.has_async_compute);
        try testing.expectEqual(fake.transfer_family, capabilities.transfer_queue_family);
        try testing.expectEqual(fake.async_compute_family, capabilities.async_compute_queue_family);
        for ([_]struct { queue.QueueType, ?u32 }{ .{ .transfer, fake.transfer_family }, .{ .async_compute, fake.async_compute_family } }) |case| {
            var cmd = try queues.allocateCommandBuffer(case[0]);
            defer cmd.deinit();
            try testing.expectEqual(case[1], fake.poolFamily(cmd.pool));
        }
        var cmd = try queues.allocateCommandBuffer(.compute);
        defer cmd.deinit();
        try testing.expectEqual(ctx.command_pool, cmd.pool);
    }
    try testing.expectEqual(0, fake.state.objects_live);

    // The second pool fails, and the first is freed.
    ctx = threeQueues();
    fake.state.objects_allowed = 1;
    try testing.expectError(err.Error.OutOfDeviceMemory, queue.QueueManager.init(&ctx));
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 without other queues everything goes to the compute queue" {
    var ctx = fake.context(testing.allocator);
    var queues = try queue.QueueManager.init(&ctx);
    defer queues.deinit();
    const cmd = commandBuffer(&ctx);
    try queues.submitTransfer(cmd, null, null, null);
    try queues.submitAsyncCompute(cmd, null, null, null);
    for (fake.submits()) |submit| try testing.expectEqual(fake.compute_queue, submit.queue);
    try queues.waitAll();
    try testing.expectEqual(1, fake.state.idle_queue_count);

    // One barrier in place of a transfer
    var coordinator = queue.CrossQueueCoordinator.init(&queues, testing.allocator);
    defer coordinator.deinit();
    var src = cmd;
    var dst = cmd;
    try coordinator.transferToTransferQueue(&ctx, buffer, &src, &dst);
    try testing.expectEqual(1, fake.count(.barrier));
    const barrier = fake.barrier(0).?;
    try testing.expectEqual(types.QUEUE_FAMILY_IGNORED, barrier.src_family);
    try testing.expectEqual(compute, barrier.src_stage);
    try testing.expectEqual(written, barrier.src_access);
    try testing.expectEqual(transfer, barrier.dst_stage);
}

test "ENG-8270 the cross-queue coordinator hands buffers over in both directions" {
    var ctx = threeQueues();
    {
        var queues = try queue.QueueManager.init(&ctx);
        defer queues.deinit();
        var coordinator = queue.CrossQueueCoordinator.init(&queues, testing.allocator);
        defer coordinator.deinit();
        var src = commandBuffer(&ctx);
        var dst = src;
        dst.handle = @ptrFromInt(0x7100);
        try coordinator.transferToTransferQueue(&ctx, buffer, &src, &dst);
        try coordinator.transferToComputeQueue(&ctx, buffer, &src, &dst);
        for (fake.commands(), 0..) |entry, i| {
            const barrier = entry.command.barrier;
            const is_release = i % 2 == 0;
            try testing.expectEqual(if (is_release) src.handle else dst.handle, entry.cmd);
            const families = if (i < 2) [_]u32{ fake.compute_family, fake.transfer_family } else [_]u32{ fake.transfer_family, fake.compute_family };
            try testing.expectEqual(families, [_]u32{ barrier.src_family, barrier.dst_family });
            const used_stage = if ((i < 2) == is_release) compute else transfer;
            try testing.expectEqual(used_stage, if (is_release) barrier.src_stage else barrier.dst_stage);
        }
        try testing.expectEqual(4, fake.count(.barrier));

        const first = try coordinator.getSemaphore(&ctx);
        try testing.expectEqual(first.handle, (try coordinator.getSemaphore(&ctx)).handle);
    }
    try testing.expectEqual(0, fake.state.objects_live);
}
