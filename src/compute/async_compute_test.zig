// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Buffer = @import("buffer.zig").Buffer;
const AsyncCoordinator = @import("async_compute.zig").AsyncCoordinator;
const sync_events = @import("sync_events.zig");
const fake = @import("../testing/fake_commands.zig");

const testing = std.testing;
const pipeline: types.Pipeline = @ptrFromInt(0xc000);

fn buffer(address: usize) Buffer {
    var result: Buffer = undefined;
    result.handle = @ptrFromInt(address);
    result.size = 64;
    return result;
}

test "ENG-8270 the transfer and compute queues hand buffers over" {
    var ctx = fake.asyncContext(testing.allocator);
    const staging = buffer(0xa000);
    const gpu = buffer(0xb000);
    const readback = buffer(0xd000);
    {
        var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
        defer coordinator.deinit();
        try testing.expect(coordinator.hasAsyncTransfer());
        try coordinator.beginFrame();
        try coordinator.scheduleTransfer(&staging, &gpu, .upload);
        try coordinator.scheduleCompute(.{ .pipeline = pipeline, .writes = &.{.write(gpu.handle)} });
        try coordinator.scheduleTransfer(&gpu, &readback, .download);
        try coordinator.endFrame();

        // The compute queue needs a buffer that the transfer queue owns, so
        // the transfer queue releases it, and the other way round.
        const submits = fake.submits();
        try testing.expectEqual(3, submits.len);
        try testing.expectEqual(fake.transfer_queue, submits[0].queue);
        try testing.expectEqual(fake.compute_queue, submits[1].queue);
        try testing.expectEqual(fake.transfer_queue, submits[2].queue);
        try testing.expectEqual(null, submits[0].wait_value);
        try testing.expectEqual(submits[0].signal_value, submits[1].wait_value);
        try testing.expectEqual(submits[1].signal_value, submits[2].wait_value);
        try testing.expectEqual(2, submits[2].signal_value.?);
        // Each queue has a timeline, and waits for the other's in every stage.
        try testing.expect(submits[0].signal.? != submits[1].signal.?);
        try testing.expectEqual(submits[0].signal, submits[2].signal);
        try testing.expectEqual(submits[0].signal, submits[1].wait);
        try testing.expectEqual(submits[1].signal, submits[2].wait);
        for (submits[1..]) |submit| try testing.expect(submit.wait_stage.all_commands);

        const release = fake.barrier(0).?;
        const acquire = fake.barrier(1).?;
        try testing.expectEqual(types.AccessFlags{ .transfer_write = true }, release.src_access);
        try testing.expectEqual(types.AccessFlags{}, release.dst_access);
        try testing.expect(acquire.src_stage.all_commands);
        // Whatever uses the buffer next on this queue follows the acquire.
        try testing.expect(acquire.dst_stage.all_commands);
        try testing.expect(acquire.dst_access.memory_read and acquire.dst_access.memory_write);
        for ([_]fake.Barrier{ release, acquire }) |half| {
            try testing.expectEqual(gpu.handle, half.buffer.?);
            try testing.expectEqual(fake.transfer_family, half.src_family);
            try testing.expectEqual(fake.compute_family, half.dst_family);
        }
        // Release and acquire for the download, then the host may read.
        try testing.expect(fake.barrier(4).?.dst_access.host_read);
        try testing.expectEqual(5, fake.count(.barrier));
        try testing.expectEqual(1, coordinator.framesInFlight());
        try coordinator.waitCurrentFrame();
        try testing.expectEqual(0, coordinator.framesInFlight());
    }
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 work without shared buffers does not wait for the other queue" {
    var ctx = fake.asyncContext(testing.allocator);
    const staging = buffer(0xa000);
    const next_input = buffer(0xb000);
    const input = buffer(0xd000);
    var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
    defer coordinator.deinit();
    try coordinator.beginFrame();
    try coordinator.scheduleCompute(.{ .pipeline = pipeline, .writes = &.{.write(input.handle)} });
    try coordinator.scheduleTransfer(&staging, &next_input, .upload);
    try coordinator.endFrame();
    for (fake.submits()) |submit| try testing.expectEqual(null, submit.wait_value);
    try testing.expectEqual(0, fake.count(.barrier));

    // The next frame gives the buffer back and waits for the transfer.
    try coordinator.beginFrame();
    try coordinator.reclaim(&next_input);
    try coordinator.endFrame();
    try testing.expectEqual(4, fake.submits().len);
    try testing.expectEqual(2, fake.submits()[3].wait_value.?);
    coordinator.forget(&next_input);
}

test "ENG-8270 reads in several stages follow a buffer's acquire" {
    var ctx = fake.asyncContext(testing.allocator);
    const staging = buffer(0xa000);
    const gpu = buffer(0xb000);
    var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
    defer coordinator.deinit();
    try coordinator.beginFrame();
    try coordinator.scheduleTransfer(&staging, &gpu, .upload);
    try coordinator.scheduleCompute(.{ .pipeline = pipeline, .reads = &.{.read(gpu.handle)} });
    try testing.expectEqual(2, fake.count(.barrier));
    _ = try coordinator.beginCompute(&.{&.{.{
        .resource = .{ .buffer = gpu.handle },
        .stage = .{ .draw_indirect = true },
        .access = .{ .indirect_command_read = true },
    }}});

    // No barrier of its own, so the acquire has to cover it.
    try testing.expectEqual(2, fake.count(.barrier));
    const acquire = fake.barrier(1).?;
    try testing.expectEqual(gpu.handle, acquire.buffer.?);
    try testing.expect(acquire.dst_stage.all_commands and acquire.dst_access.memory_read);

    // A write waits for both readers.
    _ = try coordinator.beginCompute(&.{&.{.write(gpu.handle)}});
    const write = fake.barrier(2).?;
    try testing.expect(write.src_stage.compute_shader and write.src_stage.draw_indirect);
    try coordinator.endFrame();
}

test "ENG-8270 a declared owner hands its buffer over" {
    var ctx = fake.asyncContext(testing.allocator);
    const filled = buffer(0xa000);
    const readback = buffer(0xb000);
    var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
    defer coordinator.deinit();
    // The compute queue filled it outside the coordinator.
    try coordinator.declareOwner(&filled, .compute);
    try testing.expectError(err.Error.InvalidArgument, coordinator.declareOwner(&filled, .transfer));
    try coordinator.beginFrame();
    try coordinator.scheduleTransfer(&filled, &readback, .download);
    try coordinator.endFrame();

    const release = fake.barrier(0).?;
    const acquire = fake.barrier(1).?;
    try testing.expect(release.src_stage.all_commands and release.src_access.memory_write);
    for ([_]fake.Barrier{ release, acquire }) |half| {
        try testing.expectEqual(filled.handle, half.buffer.?);
        try testing.expectEqual(fake.compute_family, half.src_family);
        try testing.expectEqual(fake.transfer_family, half.dst_family);
    }
    const submits = fake.submits();
    try testing.expectEqual(2, submits.len);
    try testing.expectEqual(fake.compute_queue, submits[0].queue);
    try testing.expectEqual(submits[0].signal, submits[1].wait);
    try testing.expectEqual(submits[0].signal_value, submits[1].wait_value);

    // Nothing is known any more, so that it can be declared again.
    coordinator.forget(&filled);
    try coordinator.declareOwner(&filled, .transfer);
}

test "ENG-8270 a declared owner's own work comes first" {
    var ctx = fake.context(testing.allocator);
    const filled = buffer(0xa000);
    var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
    defer coordinator.deinit();
    try testing.expectError(err.Error.InvalidArgument, coordinator.declareOwner(&filled, .transfer));
    try coordinator.declareOwner(&filled, .compute);
    try coordinator.beginFrame();
    try coordinator.scheduleCompute(.{ .pipeline = pipeline, .reads = &.{.read(filled.handle)} });
    const first = fake.barrier(0).?;
    try testing.expect(first.src_stage.all_commands and first.src_access.memory_write);
    try testing.expect(first.dst_access.shader_read);
    try coordinator.endFrame();
}

test "ENG-8270 without a transfer queue one fence covers the frame" {
    var ctx = fake.context(testing.allocator);
    const a = buffer(0xa000);
    const b = buffer(0xb000);
    var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{ .frame_count = 1 });
    defer coordinator.deinit();
    try testing.expect(!coordinator.hasAsyncTransfer());
    try coordinator.beginFrame();
    try coordinator.scheduleTransfer(&a, &b, .upload);
    try coordinator.scheduleCompute(.{ .pipeline = pipeline, .writes = &.{.write(b.handle)} });
    try coordinator.scheduleTransfer(&b, &a, .download);
    try coordinator.endFrame();
    try testing.expectEqual(1, fake.submits().len);
    try testing.expect(fake.submits()[0].fence != null);
    // b for the shader, both for the copy, a for the host
    try testing.expectEqual(3, fake.count(.barrier));
    try testing.expectEqual(null, fake.barrier(0).?.buffer);

    // An empty frame also signals its fence.
    try coordinator.beginFrame();
    try coordinator.endFrame();
    try testing.expect(fake.submits()[1].fence != null);
}

test "ENG-8270 the coordinator refuses invalid calls" {
    var ctx = fake.context(testing.allocator);
    const a = buffer(0xa000);
    const b = buffer(0xb000);
    const invalid = err.Error.InvalidArgument;
    try testing.expectError(invalid, AsyncCoordinator.init(&ctx, testing.allocator, .{ .frame_count = 0 }));
    var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
    defer coordinator.deinit();
    try testing.expectError(err.Error.NotReady, coordinator.scheduleTransfer(&a, &b, .copy));
    try testing.expectError(err.Error.NotReady, coordinator.endFrame());
    try coordinator.beginFrame();
    try testing.expectError(invalid, coordinator.beginFrame());
    try testing.expectError(invalid, coordinator.scheduleTransfer(&a, &a, .copy));
    try testing.expectError(invalid, coordinator.scheduleTransferRegion(&a, &b, .copy, 60, 8));
    try testing.expectError(invalid, coordinator.scheduleTransferRegion(&a, &b, .copy, std.math.maxInt(u64), 8));
    try testing.expectError(invalid, coordinator.scheduleCompute(.{}));
    const image = types.Image;
    try testing.expectError(invalid, coordinator.scheduleCompute(.{ .pipeline = pipeline, .reads = &.{.{
        .resource = .{ .image = @as(image, @ptrFromInt(0x100)) },
        .access = .{ .shader_read = true },
    }} }));
    try testing.expectEqual(0, fake.commands().len);
}

test "ENG-8270 a failed init frees everything" {
    var allowed: u32 = 0;
    while (true) : (allowed += 1) {
        var ctx = fake.asyncContext(testing.allocator);
        fake.state.objects_allowed = allowed;
        var coordinator = AsyncCoordinator.init(&ctx, testing.allocator, .{}) catch |e| {
            try testing.expectEqual(err.Error.OutOfDeviceMemory, e);
            try testing.expectEqual(0, fake.state.objects_live);
            continue;
        };
        coordinator.deinit();
        try testing.expectEqual(0, fake.state.objects_live);
        break;
    }
    // Two semaphores, a pool and two fences.
    try testing.expectEqual(5, allowed);
}

const Counter = struct {
    var calls: u32 = 0;
    fn call(_: ?*anyopaque) void {
        calls += 1;
    }
};

test "ENG-8270 sync points follow the coordinator's work" {
    inline for (.{ fake.context, fake.asyncContext }) |makeContext| {
        var ctx = makeContext(testing.allocator);
        var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
        defer coordinator.deinit();
        var sync = sync_events.SyncManager.init(testing.allocator, &coordinator);
        defer sync.deinit();
        const has_timelines = coordinator.timelines != null;

        try testing.expectError(error.SyncPointNotFound, sync.wait("done"));
        try testing.expectError(error.SyncPointNotFound, sync.waitAsync("done", Counter.call, null));
        try coordinator.beginFrame();
        const a = buffer(0xa000);
        const b = buffer(0xb000);
        try coordinator.scheduleTransfer(&a, &b, .copy);
        try sync.signal("done");
        // The same point twice keeps one key.
        try sync.signal("done");
        Counter.calls = 0;
        try sync.waitAsync("done", Counter.call, null);

        // A fence only completes with its frame. Waiting must not hang.
        try testing.expectEqual(has_timelines, sync.isSignaled("done"));
        if (!has_timelines) try testing.expectError(err.Error.NotReady, sync.wait("done"));
        try sync.processPendingWaits();
        try testing.expectEqual(@intFromBool(has_timelines), Counter.calls);

        try coordinator.endFrame();
        try sync.wait("done");
        try sync.processPendingWaits();
        try testing.expectEqual(1, Counter.calls);
        sync.remove("done");
        try testing.expect(!sync.isSignaled("done"));
    }
}
