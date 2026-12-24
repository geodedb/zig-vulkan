// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const batch = @import("batch.zig");
const fake = @import("../testing/fake_commands.zig");

const BatchRecorder = batch.BatchRecorder;
const testing = std.testing;

const buffer_a: types.Buffer = @ptrFromInt(0xa000);
const buffer_b: types.Buffer = @ptrFromInt(0xb000);
const pipeline: types.Pipeline = @ptrFromInt(0xc000);
const layout: types.PipelineLayout = @ptrFromInt(0xd000);
const sets = [_]types.DescriptorSet{@ptrFromInt(0xe000)};

test "ENG-8270 a second reader at another stage waits for the write too" {
    var ctx = fake.context(testing.allocator);
    var recorder = BatchRecorder.init(testing.allocator, &ctx, fake.commandBuffer());
    defer recorder.deinit();

    _ = try recorder.dispatch(.{ .pipeline = pipeline, .writes = &.{.write(buffer_a)} });
    _ = try recorder.dispatch(.{ .reads = &.{.read(buffer_a)} });
    _ = try recorder.copyBuffer(buffer_a, buffer_b, 0, 0, 16);
    _ = try recorder.fillBuffer(buffer_a, 0, 16, 7);
    try fake.expectCommands(&.{ .bind_pipeline, .dispatch, .barrier, .dispatch, .barrier, .copy, .barrier, .fill });

    const for_copy = fake.barrier(1).?;
    try testing.expectEqual(types.PipelineStageFlags{ .compute_shader = true }, for_copy.src_stage);
    try testing.expectEqual(types.AccessFlags{ .shader_write = true }, for_copy.src_access);
    try testing.expect(for_copy.dst_stage.transfer and for_copy.dst_access.transfer_read);
    // The fill waits for the shader and the copy that read the buffer.
    const for_fill = fake.barrier(2).?;
    try testing.expectEqual(types.PipelineStageFlags{ .compute_shader = true, .transfer = true }, for_fill.src_stage);
    try testing.expectEqual(3, recorder.getStats().barrier_count);
    try testing.expectEqual(2, recorder.getStats().tracked_resources);
}

test "ENG-8270 one dispatch that lists a buffer twice does not wait for itself" {
    var ctx = fake.context(testing.allocator);
    var recorder = BatchRecorder.init(testing.allocator, &ctx, fake.commandBuffer());
    defer recorder.deinit();
    const config = batch.DispatchConfig{
        .pipeline = pipeline,
        .reads = &.{.read(buffer_a)},
        .writes = &.{ .write(buffer_a), .write(buffer_b) },
    };
    _ = try recorder.dispatch(config);
    try testing.expectEqual(0, fake.count(.barrier));
    // Both buffers share one barrier.
    _ = try recorder.dispatch(config);
    try testing.expectEqual(1, fake.count(.barrier));
}

test "ENG-8270 repeated dispatches bind once and wait for each other" {
    var ctx = fake.context(testing.allocator);
    var recorder = BatchRecorder.init(testing.allocator, &ctx, fake.commandBuffer());
    defer recorder.deinit();
    _ = try recorder.enableLabels().dispatchMultiple(.{
        .pipeline = pipeline,
        .layout = layout,
        .descriptor_sets = &sets,
        .push_constants = &@as([4]u8, @splat(0)),
        .writes = &.{.write(buffer_a)},
        .label = "loop",
    }, 3);
    try fake.expectCommands(&.{
        .begin_label, .bind_pipeline, .bind_sets, .push_constants, .dispatch,
        .barrier,     .dispatch,      .barrier,   .dispatch,       .end_label,
    });
    try testing.expectEqual(3, recorder.getStats().dispatch_count);
    _ = try recorder.dispatchMultiple(.{}, 0);
    try testing.expectEqual(3, recorder.getStats().dispatch_count);
}

test "ENG-8270 an indirect dispatch waits for its parameters" {
    var ctx = fake.context(testing.allocator);
    var recorder = BatchRecorder.init(testing.allocator, &ctx, fake.commandBuffer());
    defer recorder.deinit();
    _ = try recorder.dispatch(.{ .pipeline = pipeline, .writes = &.{.write(buffer_a)} });
    _ = try recorder.dispatchIndirect(.{ .indirect_buffer = buffer_a, .indirect_offset = 16 });
    const parameters = fake.barrier(0).?;
    try testing.expect(parameters.dst_stage.draw_indirect and parameters.dst_access.indirect_command_read);
    try testing.expectEqual(16, fake.commands()[3].command.dispatch_indirect);
}

test "ENG-8270 a refused command records nothing" {
    var ctx = fake.context(testing.allocator);
    var recorder = BatchRecorder.init(testing.allocator, &ctx, fake.commandBuffer());
    defer recorder.deinit();
    const invalid = err.Error.InvalidArgument;
    _ = recorder.enableLabels();
    try testing.expectError(invalid, recorder.dispatch(.{ .label = "no pipeline" }));
    try testing.expectError(invalid, recorder.dispatch(.{ .pipeline = pipeline, .descriptor_sets = &sets }));
    try testing.expectError(invalid, recorder.dispatch(.{ .pipeline = pipeline, .layout = layout, .push_constants = "abc" }));
    try testing.expectError(invalid, recorder.dispatchIndirect(.{ .pipeline = pipeline, .indirect_buffer = buffer_a, .indirect_offset = 2, .label = "odd" }));
    try testing.expectError(invalid, recorder.fillBuffer(buffer_a, 0, 3, 0));
    try testing.expectError(invalid, recorder.updateBuffer(buffer_a, 0, "abc"));
    try testing.expectError(invalid, recorder.copyBuffer(buffer_a, buffer_a, 0, 8, 16));
    try fake.expectCommands(&.{});

    var no_memory = BatchRecorder.init(testing.failing_allocator, &ctx, fake.commandBuffer());
    defer no_memory.deinit();
    try testing.expectError(err.Error.OutOfHostMemory, no_memory.fillBuffer(buffer_a, 0, 16, 0));
    try fake.expectCommands(&.{});
}

test "ENG-8270 large updates are split" {
    var ctx = fake.context(testing.allocator);
    var recorder = BatchRecorder.init(testing.allocator, &ctx, fake.commandBuffer());
    defer recorder.deinit();
    const data: [65536 + 8]u8 = @splat(1);
    _ = try recorder.updateBuffer(buffer_a, 4, &data);
    try fake.expectCommands(&.{ .update, .update });
    try testing.expectEqual(65540, fake.commands()[1].command.update.offset);
    try testing.expectEqual(8, fake.commands()[1].command.update.size);
}

test "ENG-8270 explicit barriers keep their masks" {
    var ctx = fake.context(testing.allocator);
    var recorder = BatchRecorder.init(testing.allocator, &ctx, fake.commandBuffer());
    defer recorder.deinit();
    _ = recorder.computeBarrier().bufferBarrier(
        buffer_a,
        0,
        16,
        .{ .transfer = true },
        .{ .host = true },
        .{ .transfer_write = true },
        .{ .host_read = true },
    );
    try testing.expect(fake.barrier(0).?.dst_access.shader_write);
    try testing.expectEqual(buffer_a, fake.barrier(1).?.buffer.?);
    try testing.expectEqual(2, recorder.getStats().barrier_count);
}

test "ENG-8270 a reusable command buffer resets before each recording" {
    var ctx = fake.context(testing.allocator);
    var reusable = try batch.ReusableCommandBuffer.init(&ctx, ctx.command_pool);
    _ = try reusable.begin();
    // Again without an end, as after a failed recording.
    _ = try reusable.beginOneTime();
    try testing.expectEqual(reusable.getBuffer(), try reusable.end());
    try fake.expectCommands(&.{ .reset, .begin, .reset, .begin, .end });
    try testing.expect(!fake.commands()[1].command.begin.one_time_submit);
    try testing.expect(fake.commands()[3].command.begin.one_time_submit);
    reusable.deinit();
    try testing.expectEqual(0, fake.state.objects_live);

    fake.state.objects_allowed = 0;
    try testing.expectError(err.Error.OutOfDeviceMemory, batch.ReusableCommandBuffer.init(&ctx, ctx.command_pool));
}
