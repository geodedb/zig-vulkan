// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("context.zig").Context;
const graph_mod = @import("graph.zig");
const fake = @import("../testing/fake_commands.zig");
const AsyncCoordinator = @import("async_compute.zig").AsyncCoordinator;

const ComputeGraph = graph_mod.ComputeGraph;
const ResourceUsage = graph_mod.ResourceUsage;
const testing = std.testing;

test "ComputeGraph queue hints" {
    var graph = ComputeGraph.init(testing.allocator, undefined);
    defer graph.deinit();
    const a = try graph.registerResource("a", null, 1024);
    _ = try graph.addTask(.{ .name = "compute", .resources = &.{.{ .handle = a, .access = .write }} });
    _ = try graph.addTransferTask(.{ .name = "transfer", .callback = noCommands });
    _ = try graph.addTask(.{ .name = "auto", .queue_hint = .auto });
    const stats = graph.getQueueStats();
    try testing.expectEqual(1, stats.compute_tasks);
    try testing.expectEqual(1, stats.transfer_tasks);
    try testing.expectEqual(1, stats.auto_tasks);
}

fn noCommands(_: *Context, _: types.CommandBuffer, _: ?*anyopaque) void {}

fn copyCommand(ctx: *Context, cmd: types.CommandBuffer, _: ?*anyopaque) void {
    const region = types.BufferCopy{ .src_offset = 0, .dst_offset = 0, .size = 16 };
    ctx.device_dispatch.vkCmdCopyBuffer.?(cmd, @ptrFromInt(0x100), @ptrFromInt(0x200), 1, @ptrCast(&region));
}

test "ENG-8270 the execution order may differ from the order of addition" {
    var ctx = fake.context(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    const a = try graph.registerResource("a", null, 16);
    const b = try graph.registerResource("b", null, 16);
    // The last task is on the first level, after which came all barriers of
    // later tasks, and none were recorded.
    _ = try graph.addTask(.{ .name = "write a", .workgroups = .{ 1, 1, 1 }, .resources = &.{.{ .handle = a, .access = .write }} });
    _ = try graph.addTask(.{ .name = "read a", .workgroups = .{ 2, 1, 1 }, .resources = &.{.{ .handle = a, .access = .read }} });
    _ = try graph.addTask(.{ .name = "read a too", .workgroups = .{ 3, 1, 1 }, .resources = &.{.{ .handle = a, .access = .read }} });
    _ = try graph.addTask(.{ .name = "write b", .workgroups = .{ 4, 1, 1 }, .resources = &.{.{ .handle = b, .access = .write }} });
    try graph.execute(fake.commandBuffer());
    try fake.expectCommands(&.{ .dispatch, .dispatch, .barrier, .dispatch, .dispatch });
    try testing.expectEqual(4, fake.commands()[1].command.dispatch[0]);
    const barrier = fake.barrier(0).?;
    try testing.expectEqual(types.AccessFlags{ .shader_write = true }, barrier.src_access);
    try testing.expectEqual(types.AccessFlags{ .shader_read = true }, barrier.dst_access);

    // Compiling again gives the same result.
    try graph.compile();
    try testing.expectEqual(2, graph.levels.items.len);
    try testing.expectEqual(1, graph.tasks.items[1].dependencies.items.len);
}

test "ENG-8270 a task that reads and writes one resource is no cycle" {
    var ctx = fake.context(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    const a = try graph.registerResource("a", null, 16);
    const both = [_]ResourceUsage{ .{ .handle = a, .access = .read }, .{ .handle = a, .access = .write } };
    _ = try graph.addTask(.{ .name = "first", .resources = &both });
    _ = try graph.addTask(.{ .name = "second", .resources = &both });
    try graph.compile();
    const stats = graph.getStats();
    try testing.expectEqual(2, stats.level_count);
    try testing.expectEqual(1, stats.barrier_count);
}

test "ENG-8270 barriers follow the stage of the use" {
    var ctx = fake.context(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    const a = try graph.registerResource("a", null, 16);
    _ = try graph.addTransferTask(.{
        .name = "upload",
        .resources = &.{.{ .handle = a, .access = .write, .stage = .{ .transfer = true } }},
        .callback = copyCommand,
    });
    _ = try graph.addTask(.{ .name = "parameters", .resources = &.{.{ .handle = a, .access = .read, .stage = .{ .draw_indirect = true } }} });
    try graph.execute(fake.commandBuffer());
    const barrier = fake.barrier(0).?;
    try testing.expectEqual(types.PipelineStageFlags{ .transfer = true }, barrier.src_stage);
    try testing.expectEqual(types.AccessFlags{ .transfer_write = true }, barrier.src_access);
    try testing.expectEqual(types.AccessFlags{ .indirect_command_read = true }, barrier.dst_access);

    const general = ResourceUsage{ .handle = a, .access = .read_write, .stage = .{ .all_commands = true } };
    try testing.expectEqual(types.AccessFlags{ .memory_read = true, .memory_write = true }, general.use().access);
}

test "ENG-8270 an explicit dependency orders tasks without shared resources" {
    var ctx = fake.context(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    const first = try graph.addTask(.{ .name = "first" });
    const second = try graph.addTask(.{ .name = "second" });
    try graph.addDependency(second, first);
    try graph.addDependency(second, first);
    try graph.execute(fake.commandBuffer());
    try testing.expectEqualSlices(u32, &.{ second, first }, graph.execution_order.items);
    try testing.expect(fake.barrier(0).?.src_access.memory_write);

    try testing.expectError(error.InvalidTaskId, graph.addDependency(first, first));
    try testing.expectError(error.InvalidTaskId, graph.addDependency(first, 99));
    try graph.addDependency(first, second);
    try testing.expectError(error.CyclicDependency, graph.compile());
    try testing.expect(!graph.compiled);
}

test "ENG-8270 an explicit dependency covers more than the shared resources" {
    var ctx = fake.context(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    const shared = try graph.registerResource("shared", null, 16);
    // The first also writes something that no resource names.
    const first = try graph.addTask(.{ .name = "first", .resources = &.{.{ .handle = shared, .access = .read }} });
    const second = try graph.addTask(.{ .name = "second", .resources = &.{.{ .handle = shared, .access = .write }} });
    try graph.addDependency(first, second);
    try graph.execute(fake.commandBuffer());
    try testing.expectEqual(1, fake.count(.barrier));
    const barrier = fake.barrier(0).?;
    try testing.expect(barrier.src_stage.all_commands and barrier.src_access.memory_write);
    try testing.expect(barrier.dst_stage.all_commands);
    try testing.expect(barrier.dst_access.memory_read and barrier.dst_access.memory_write);
}

test "ENG-8270 submit orders the graph after earlier work and before the host" {
    var ctx = fake.context(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    _ = try graph.addTask(.{ .name = "task" });
    _ = try graph.submit(.{});
    try fake.expectCommands(&.{ .begin, .barrier, .dispatch, .barrier, .end });
    const before = fake.barrier(0).?;
    const after = fake.barrier(1).?;
    for ([_]fake.Barrier{ before, after }) |barrier| {
        try testing.expect(barrier.src_stage.all_commands and barrier.src_access.memory_write);
    }
    try testing.expect(before.dst_stage.all_commands);
    try testing.expect(before.dst_access.memory_read and before.dst_access.memory_write);
    try testing.expectEqual(types.PipelineStageFlags{ .host = true }, after.dst_stage);
    try testing.expectEqual(types.AccessFlags{ .host_read = true }, after.dst_access);
}

test "ENG-8270 the graph copies what it is given and refuses old handles" {
    var ctx = fake.context(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    var name = "name".*;
    var usage = [_]ResourceUsage{.{ .handle = try graph.registerResource(&name, null, 16), .access = .write }};
    _ = try graph.addTask(.{ .name = &name, .resources = &usage });
    name = "xxxx".*;
    usage[0].access = .read;
    try testing.expectEqualStrings("name", graph.tasks.items[0].name);
    try testing.expectEqual(.write, graph.tasks.items[0].resources[0].access);

    graph.clear();
    try testing.expectError(error.InvalidResource, graph.addTask(.{ .name = "old", .resources = &usage }));
    try testing.expectError(error.MissingPipelineLayout, graph.addTask(.{ .name = "no layout", .push_constants = "abcd" }));
    try testing.expectEqual(0, graph.getStats().task_count);
    // An empty graph is valid.
    try graph.execute(fake.commandBuffer());
    try testing.expectEqual(0, graph.getStats().level_count);
}

test "ENG-8270 submit keeps running work until it has finished" {
    var ctx = fake.context(testing.allocator);
    {
        var graph = ComputeGraph.init(testing.allocator, &ctx);
        defer graph.deinit();
        _ = try graph.addTask(.{ .name = "task" });
        const fence: types.Fence = @ptrFromInt(0xf000);
        const result = try graph.submit(.{ .wait_for_completion = false, .fence = fence });
        try testing.expectEqual(1, result.tasks_executed);
        try testing.expectEqual(null, result.gpu_time_ns);
        try testing.expectEqual(1, graph.pending.items.len);
        // The caller's fence follows in a submission without commands.
        try testing.expectEqual(2, fake.submits().len);
        try testing.expectEqual(fence, fake.submits()[1].fence.?);
        try testing.expectEqual(null, fake.submits()[1].cmd);
        try testing.expectError(err.Error.InvalidArgument, graph.submitN(2, .{ .fence = fence }));

        const total = try graph.submitN(3, .{});
        try testing.expectEqual(3, total.tasks_executed);
        try testing.expectEqual(0, graph.pending.items.len);
        try testing.expectEqual(0, fake.state.objects_live);

        fake.state.submit_result = .error_device_lost;
        try testing.expectError(err.Error.DeviceLost, graph.submit(.{}));
        try testing.expectEqual(0, fake.state.objects_live);
    }
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 profiles have one entry for each task, however many" {
    var ctx = fake.context(testing.allocator);
    {
        var graph = ComputeGraph.init(testing.allocator, &ctx);
        defer graph.deinit();
        try testing.expect(!graph.isProfilingEnabled());
        _ = try graph.addTask(.{ .name = "first" });
        _ = try graph.addTask(.{ .name = "second" });
        // Session 100 to 200, first 110 to 120, second 130 to 170; 2 ns each.
        // A float loses the last digits of such large values.
        const base: u64 = 1 << 60;
        fake.state.ticks[0..6].* = .{ base + 100, base + 200, base + 110, base + 120, base + 130, base + 170 };
        const result = try graph.submit(.{ .enable_profiling = true });
        try testing.expectEqual(200, result.gpu_time_ns.?);

        var profile = graph.getLastProfileResults().?;
        defer profile.deinit();
        try testing.expectEqual(2, profile.tasks.len);
        try testing.expectEqualStrings("second", profile.tasks[1].name);
        try testing.expectEqual(80, profile.tasks[1].durationNs());
        var text: [256]u8 = undefined;
        var writer = std.Io.Writer.fixed(&text);
        try profile.print(&writer);
        try testing.expect(std.mem.indexOf(u8, writer.buffered(), "second: 0.080 us") != null);

        // One more task than the profiler has room for.
        try testing.expectEqual(2, graph.profiler.?.maxTasks());
        _ = try graph.addTask(.{ .name = "third" });
        _ = try graph.submit(.{});
        try testing.expectEqual(3, graph.profiler.?.maxTasks());
        graph.disableProfiling();
        try testing.expectEqual(null, graph.getLastProfileResults());

        ctx.timestamp_valid_bits = 0;
        try testing.expectError(err.Error.FeatureNotPresent, graph.submit(.{ .enable_profiling = true }));
    }
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 a profile can be read only after its submission" {
    var ctx = fake.context(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    _ = try graph.addTask(.{ .name = "task" });
    try graph.enableProfiling();
    // Reading would wait for queries that no device will ever write.
    fake.state.submit_result = .error_out_of_device_memory;
    try testing.expectError(err.Error.OutOfDeviceMemory, graph.submit(.{}));
    try testing.expectEqual(null, graph.getLastProfileResults());
    fake.state.submit_result = .success;
    _ = try graph.submit(.{ .wait_for_completion = false });
    var profile = graph.getLastProfileResults().?;
    profile.deinit();

    // A session that the caller records and submits
    const profiler = &graph.profiler.?;
    profiler.begin(fake.commandBuffer());
    profiler.markSubmitted();
    try testing.expectError(err.Error.NotReady, profiler.readResults());
    profiler.end(fake.commandBuffer());
    try testing.expectError(err.Error.NotReady, profiler.readResults());
    profiler.markSubmitted();
    var manual = try profiler.readResults();
    manual.deinit();
}

test "ENG-8270 a profile in a coordinator's frame can be read once that is submitted" {
    inline for (.{ fake.context, fake.asyncContext }) |makeContext| {
        var ctx = makeContext(testing.allocator);
        var graph = ComputeGraph.init(testing.allocator, &ctx);
        defer graph.deinit();
        var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
        defer coordinator.deinit();
        graph.attachCoordinator(&coordinator);
        _ = try graph.addTask(.{ .name = "task" });
        try graph.enableProfiling();

        try coordinator.beginFrame();
        _ = try graph.submitAsync();
        try testing.expectEqual(null, graph.getLastProfileResults());
        try coordinator.endFrame();
        // Also with the coordinator gone.
        graph.detachCoordinator();
        var joined = graph.getLastProfileResults().?;
        joined.deinit();

        graph.attachCoordinator(&coordinator);
        _ = try graph.submitAsync();
        var own = graph.getLastProfileResults().?;
        own.deinit();

        // Detached too early, nobody can tell whether the frame ever ended.
        try coordinator.beginFrame();
        _ = try graph.submitAsync();
        graph.detachCoordinator();
        try coordinator.endFrame();
        try testing.expectEqual(null, graph.getLastProfileResults());
    }
}

test "ENG-8270 a graph joins the frame of its coordinator" {
    var ctx = fake.asyncContext(testing.allocator);
    var graph = ComputeGraph.init(testing.allocator, &ctx);
    defer graph.deinit();
    try testing.expectError(error.NoCoordinatorAttached, graph.submitAsync());
    try testing.expectError(error.NoCoordinatorAttached, graph.submitAsyncAndWait());

    var coordinator = try AsyncCoordinator.init(&ctx, testing.allocator, .{});
    defer coordinator.deinit();
    graph.attachCoordinator(&coordinator);
    try testing.expectEqual(&coordinator, graph.getCoordinator().?);
    const a = try graph.registerResource("a", @ptrFromInt(0xa000), 16);
    _ = try graph.addTask(.{ .name = "task", .resources = &.{.{ .handle = a, .access = .write }} });

    const result = try graph.submitAsyncAndWait();
    try testing.expectEqual(1, result.tasks_executed);
    try testing.expectEqual(1, fake.submits().len);

    try coordinator.beginFrame();
    try testing.expectError(err.Error.NotReady, graph.submitAsyncAndWait());
    try testing.expectEqual(1, try graph.submitAsync());
    try testing.expect(coordinator.recording);
    try coordinator.endFrame();
    try testing.expectEqual(2, fake.submits().len);
    graph.detachCoordinator();
    try testing.expect(!graph.hasCoordinator());
}

test "ENG-8270 DOT export keeps long names and escapes quotes" {
    var graph = ComputeGraph.init(testing.allocator, undefined);
    defer graph.deinit();
    const a = try graph.registerResource("say \"a\"", null, 16);
    _ = try graph.addTask(.{ .name = "x" ** 300, .resources = &.{.{ .handle = a, .access = .write }} });
    _ = try graph.addTask(.{ .name = "reader", .resources = &.{.{ .handle = a, .access = .read }} });
    try graph.compile();
    const dot = try graph.exportDot();
    defer testing.allocator.free(dot);
    for ([_][]const u8{ "x" ** 300, "say \\\"a\\\"", "T0 -> T1;", "T0 -> R0", "R0 -> T1" }) |part| {
        try testing.expect(std.mem.indexOf(u8, dot, part) != null);
    }

    var text: [1024]u8 = undefined;
    var writer = std.Io.Writer.fixed(&text);
    try graph.debugPrint(&writer);
    try testing.expect(std.mem.indexOf(u8, writer.buffered(), "Barriers: 1") != null);
}

test "ENG-8270 a graph survives any failed allocation" {
    var ctx = fake.context(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, buildAndCompile, .{&ctx});
}

fn buildAndCompile(allocator: std.mem.Allocator, ctx: *Context) !void {
    var graph = ComputeGraph.init(allocator, ctx);
    defer graph.deinit();
    const a = try graph.registerResource("a", null, 16);
    const first = try graph.addTask(.{ .name = "first", .resources = &.{.{ .handle = a, .access = .write }} });
    const second = try graph.addTask(.{ .name = "second", .resources = &.{.{ .handle = a, .access = .read_write }} });
    try graph.addDependency(first, second);
    try graph.compile();
    allocator.free(try graph.exportDot());
}
