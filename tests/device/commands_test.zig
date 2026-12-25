// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Batches, reusable command buffers, events, dispatch helpers and labels

const std = @import("std");
const vulkan = @import("vulkan");
const kit_mod = @import("kit.zig");
const types = vulkan.vk.types;
const Kit = kit_mod.Kit;
const Access = vulkan.ResourceAccess;

const compute = types.PipelineStageFlags{ .compute_shader = true };

test "ENG-8270 batch: copies, fills and dispatches wait for each other" {
    try kit_mod.onEachDevice(.{ .enable_debug_utils = true }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            try kit_mod.runCommands(ctx, recordBatch, .{&kit});
            // x -> 2x + 1, three times
            try kit.expectReadback(8, 7);
        }
    }.run);
}

fn recordBatch(cmd: types.CommandBuffer, kit: *Kit) !void {
    var recorder = vulkan.BatchRecorder.init(kit_mod.allocator, kit.ctx, cmd);
    defer recorder.deinit();
    const groups = vulkan.DispatchIndirectCommand{ .x = kit_mod.group_count, .y = 1, .z = 1 };
    _ = recorder.enableLabels();
    // The fill and the update have to come before what overwrites or reads them.
    _ = try recorder.fillBuffer(kit.buffer(1), 0, types.WHOLE_SIZE, 0xffff);
    _ = try recorder.updateBuffer(kit.buffer(3), 0, std.mem.asBytes(&groups));
    _ = try recorder.copyBuffer(kit.staging.handle, kit.buffer(0), 0, 0, kit_mod.byte_size);
    _ = try recorder.dispatch(.{
        .pipeline = kit.pipeline.pipeline,
        .layout = kit.pipeline.layout,
        .descriptor_sets = &.{try kit.descriptorSet(0, 1)},
        .push_constants = std.mem.asBytes(&kit_mod.push),
        .workgroups = .{ kit_mod.group_count, 1, 1 },
        .reads = &.{Access.read(kit.buffer(0))},
        .writes = &.{Access.write(kit.buffer(1))},
        .label = "first step",
    });
    // The pipeline, the layout and the push constants stay bound.
    _ = try recorder.dispatchIndirect(.{
        .descriptor_sets = &.{try kit.descriptorSet(1, 2)},
        .indirect_buffer = kit.buffer(3),
        .reads = &.{Access.read(kit.buffer(1))},
        .writes = &.{Access.write(kit.buffer(2))},
    });
    _ = try recorder.dispatch(.{
        .descriptor_sets = &.{try kit.descriptorSet(2, 0)},
        .workgroups = .{ kit_mod.group_count, 1, 1 },
        .reads = &.{Access.read(kit.buffer(2))},
        .writes = &.{Access.write(kit.buffer(0))},
    });
    _ = try recorder.copyBuffer(kit.buffer(0), kit.readback.handle, 0, 0, kit_mod.byte_size);
    _ = recorder.barrier(.{ .transfer = true }, .{ .host = true }, .{ .transfer_write = true }, .{ .host_read = true });
    try std.testing.expectEqual(3, recorder.getStats().dispatch_count);
}

test "ENG-8270 a reusable command buffer runs several times" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            try kit_mod.runCommands(ctx, recordUpload, .{&kit});

            var reusable = try vulkan.ReusableCommandBuffer.init(ctx, ctx.command_pool);
            defer reusable.deinit();
            _ = try reusable.begin();
            try recordTwoStepsInPlace(reusable.getBuffer(), &kit);
            const cmd = try reusable.end();
            for (0..3) |_| try submitHandle(ctx, cmd);
            // Six steps in all
            try kit.expectReadback(64, 63);

            // A recording that was given up halfway does no harm.
            _ = try reusable.begin();
            _ = try reusable.beginOneTime();
            try recordTwoStepsInPlace(reusable.getBuffer(), &kit);
            try submitHandle(ctx, try reusable.end());
            try kit.expectReadback(256, 255);
        }
    }.run);
}

fn submitHandle(ctx: *vulkan.Context, handle: types.CommandBuffer) !void {
    const cmd = vulkan.CommandBuffer{
        .handle = handle,
        .pool = ctx.command_pool,
        .device = ctx.device,
        .dispatch = ctx.device_dispatch,
    };
    try vulkan.Submission.submitAndWait(ctx, cmd);
}

fn recordUpload(cmd: types.CommandBuffer, kit: *Kit) !void {
    vulkan.Transfer.copy(kit.ctx.device_dispatch, cmd, kit.staging, kit.buffers[0], null);
    vulkan.Transfer.barrierTransferToCompute(kit.ctx.device_dispatch, cmd, kit.buffers[0]);
}

fn recordTwoStepsInPlace(cmd: types.CommandBuffer, kit: *Kit) !void {
    var recorder = vulkan.BatchRecorder.init(kit_mod.allocator, kit.ctx, cmd);
    defer recorder.deinit();
    // The recorder does not know what the submissions before did.
    _ = recorder.barrier(
        .{ .compute_shader = true, .transfer = true },
        .{ .compute_shader = true },
        .{ .shader_write = true, .transfer_write = true },
        .{ .shader_read = true, .shader_write = true },
    );
    _ = try recorder.dispatchMultiple(.{
        .pipeline = kit.pipeline.pipeline,
        .layout = kit.pipeline.layout,
        .descriptor_sets = &.{try kit.descriptorSet(0, 0)},
        .push_constants = std.mem.asBytes(&kit_mod.push),
        .workgroups = .{ kit_mod.group_count, 1, 1 },
        .reads = &.{Access.read(kit.buffer(0))},
        .writes = &.{Access.write(kit.buffer(0))},
    }, 2);
    _ = try recorder.copyBuffer(kit.buffer(0), kit.readback.handle, 0, 0, kit_mod.byte_size);
    _ = recorder.barrier(.{ .transfer = true }, .{ .host = true }, .{ .transfer_write = true }, .{ .host_read = true });
}

fn step(cmd: types.CommandBuffer, kit: *Kit, src: usize, dst: usize) !void {
    kit.pipeline.bind(cmd);
    kit.pipeline.bindDescriptorSet(cmd, try kit.descriptorSet(src, dst));
    kit.pipeline.pushConstants(cmd, kit_mod.Push, &kit_mod.push);
    kit.pipeline.dispatch(cmd, kit_mod.group_count, 1, 1);
}

fn recordReadback(cmd: types.CommandBuffer, kit: *Kit, src: usize) void {
    const dispatch = kit.ctx.device_dispatch;
    vulkan.Transfer.barrierComputeToTransfer(dispatch, cmd, kit.buffers[src]);
    vulkan.Transfer.copy(dispatch, cmd, kit.buffers[src], kit.readback, null);
    vulkan.Transfer.barrier(dispatch, cmd, kit.readback, .{ .transfer = true }, .{ .host = true }, .{ .transfer_write = true }, .{ .host_read = true });
}

test "ENG-8270 events order work inside a command buffer" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var event = try vulkan.GpuEvent.init(ctx, kit_mod.allocator, "step");
            defer event.deinit();
            var events = vulkan.compute.GpuEventBatch.init(kit_mod.allocator);
            defer events.deinit();
            for ([_][]const u8{ "a", "b" }) |name| _ = try events.createAndAdd(ctx, name);

            try event.setHost();
            try std.testing.expect(try event.getStatus());
            try event.resetHost();
            try std.testing.expect(!try event.getStatus());

            try kit_mod.runCommands(ctx, recordEvents, .{ &kit, event, events });
            try kit.expectReadback(8, 7);
            try std.testing.expect(try event.getStatus());
            try std.testing.expect(try events.events.items[1].getStatus());
        }
    }.run);
}

fn recordEvents(cmd: types.CommandBuffer, kit: *Kit, event: vulkan.GpuEvent, events: vulkan.compute.GpuEventBatch) !void {
    const memory = types.MemoryBarrier{
        .src_access_mask = .{ .shader_write = true },
        .dst_access_mask = .{ .shader_read = true, .shader_write = true },
    };
    try recordUpload(cmd, kit);
    try step(cmd, kit, 0, 1);
    event.cmdSet(cmd, compute);
    event.cmdWaitWithBarrier(cmd, compute, compute, &.{memory}, null, null);
    try step(cmd, kit, 1, 2);
    // Events without barriers order the work, and a barrier makes it visible.
    events.cmdSetAll(cmd, compute);
    events.cmdWaitAll(cmd, compute, compute);
    vulkan.ComputeDispatcher.init(kit.ctx).barrierComputeToCompute(cmd);
    try step(cmd, kit, 2, 3);
    recordReadback(cmd, kit, 3);
}

test "ENG-8270 dispatch helpers and their barriers" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            try kit_mod.runCommands(ctx, recordHelpers, .{&kit});
            try kit.expectReadback(4, 3);
        }
    }.run);
}

fn recordHelpers(cmd: types.CommandBuffer, kit: *Kit) !void {
    const dispatcher = vulkan.ComputeDispatcher.init(kit.ctx);
    const items = vulkan.DispatchDimensions.dim1D(kit_mod.item_count);
    const local = vulkan.WorkgroupSize.size1D(64);
    vulkan.Transfer.barrierHostToCompute(kit.ctx.device_dispatch, cmd, kit.staging);
    try recordUpload(cmd, kit);
    kit.pipeline.pushConstants(cmd, kit_mod.Push, &kit_mod.push);
    dispatcher.dispatchWithWorkgroup(cmd, kit.pipeline, items, local, try kit.descriptorSet(0, 1));
    dispatcher.barrierComputeToCompute(cmd);
    dispatcher.dispatchWithWorkgroup(cmd, kit.pipeline, items, local, try kit.descriptorSet(1, 2));
    dispatcher.barrierFull(cmd);
    vulkan.Transfer.copy(kit.ctx.device_dispatch, cmd, kit.buffers[2], kit.readback, null);
    dispatcher.barrierFull(cmd);
}

test "ENG-8270 debug labels, names and tags" {
    try kit_mod.onEachDevice(.{ .enable_debug_utils = true }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var debug = vulkan.DebugUtils.init(ctx);
            try std.testing.expect(debug.isEnabled());
            debug.setBufferName(kit.buffer(0), "input");
            debug.setPipelineName(kit.pipeline.pipeline, "x2");
            debug.setShaderModuleName(kit.shader.handle, "affine");
            debug.setQueueName(ctx.compute_queue, "compute");
            debug.setObjectTag(.buffer, @intFromPtr(kit.buffer(0)), 7, "some bytes");
            debug.beginQueueLabel(ctx.compute_queue, "frame", .compute);
            defer debug.endQueueLabel(ctx.compute_queue);
            debug.insertQueueLabel(ctx.compute_queue, "now", .custom);
            try kit_mod.runCommands(ctx, recordLabels, .{ &kit, &debug });
            try kit.expectReadback(4, 3);
        }
    }.run);
}

fn recordLabels(cmd: types.CommandBuffer, kit: *Kit, debug: *vulkan.DebugUtils) !void {
    debug.setCommandBufferName(cmd, "labels");
    const scope = vulkan.ScopedLabel.init(debug, cmd, "everything", .custom);
    defer scope.deinit();
    try recordUpload(cmd, kit);
    var recorder = vulkan.LabeledRecorder.init(debug, cmd);
    _ = recorder.begin("steps", .compute).marker("start", .custom);
    try step(cmd, kit, 0, 1);
    _ = recorder.labeledBarrier("between", compute, compute, .{ .shader_write = true }, .{ .shader_read = true, .shader_write = true });
    kit.pipeline.bindDescriptorSet(cmd, try kit.descriptorSet(1, 2));
    _ = recorder.labeledDispatch("second", kit_mod.group_count, 1, 1).begin("open", .barrier);
    recorder.endAll();
    recordReadback(cmd, kit, 2);
}
