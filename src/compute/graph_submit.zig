// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Submission of a compute graph: the bodies of `ComputeGraph.submit` and its
//! relatives

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const command = @import("command.zig");
const batch = @import("../command/batch.zig");
const graph_mod = @import("graph.zig");
const GpuProfiler = @import("graph_profiler.zig").GpuProfiler;
const ComputeGraph = graph_mod.ComputeGraph;
const ExecutionResult = ComputeGraph.ExecutionResult;

/// A submission that nobody has waited for
pub const Pending = struct {
    cmd: command.CommandBuffer,
    fence: command.Fence,

    pub fn deinit(self: *Pending) void {
        self.fence.deinit();
        self.cmd.deinit();
        self.* = undefined;
    }
};

fn nanoTimestamp() i96 {
    return std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io()).nanoseconds;
}

pub fn submit(graph: *ComputeGraph, options: ComputeGraph.SubmitOptions) !ExecutionResult {
    const start_time = nanoTimestamp();
    if (!graph.compiled) try graph.compile();
    try reclaimFinished(graph);
    if (options.enable_profiling or graph.profiler != null) try fitProfiler(graph);
    try graph.pending.ensureUnusedCapacity(graph.allocator, 1);

    var pending = blk: {
        var cmd = try command.CommandBuffer.init(graph.ctx);
        errdefer cmd.deinit();
        break :blk Pending{ .cmd = cmd, .fence = try command.Fence.init(graph.ctx, false) };
    };
    {
        errdefer pending.deinit();
        try pending.cmd.begin();
        try recordSession(graph, pending.cmd.handle);
        try pending.cmd.end();
        try queueSubmit(graph, pending);
    }
    // From here on the device may use the command buffer.
    graph.pending.appendAssumeCapacity(pending);
    if (graph.profiler) |*profiler| profiler.markSubmitted();
    if (options.fence) |fence| {
        // A submission without batches signals once all earlier ones are done.
        const result = graph.ctx.device_dispatch.vkQueueSubmit.?(graph.ctx.compute_queue, 0, &[_]types.SubmitInfo{}, fence);
        if (result != .success) return err.fromVkResult(result);
    }
    if (options.wait_for_completion) try waitPending(graph);
    return executionResult(graph, start_time, options.wait_for_completion);
}

fn queueSubmit(graph: *ComputeGraph, pending: Pending) err.Error!void {
    const submit_info = types.SubmitInfo{
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&pending.cmd.handle),
    };
    const result = graph.ctx.device_dispatch.vkQueueSubmit.?(graph.ctx.compute_queue, 1, @ptrCast(&submit_info), pending.fence.handle);
    if (result != .success) return err.fromVkResult(result);
}

fn executionResult(graph: *ComputeGraph, start_time: i96, finished: bool) !ExecutionResult {
    var gpu_time_ns: ?u64 = null;
    if (finished) if (graph.profiler) |*profiler| {
        var results = try profiler.readResults();
        defer results.deinit();
        gpu_time_ns = results.total_gpu_ns;
    };
    return .{
        .total_time_ns = @intCast(@max(0, nanoTimestamp() - start_time)),
        .gpu_time_ns = gpu_time_ns,
        .tasks_executed = @intCast(graph.tasks.items.len),
        .barriers_inserted = @intCast(graph.barriers.items.len),
    };
}

/// Record the whole graph between barriers against everything around it.
fn recordSession(graph: *ComputeGraph, cmd: types.CommandBuffer) !void {
    graph.profile_marker = null;
    // Earlier work on this queue, such as the last run of the same graph.
    recordBarrier(graph, cmd, .{ .all_commands = true }, .{ .memory_read = true, .memory_write = true });
    if (graph.profiler) |*profiler| profiler.begin(cmd);
    try graph.execute(cmd);
    if (graph.profiler) |*profiler| profiler.end(cmd);
    // The host may read results in mapped memory after the fence.
    recordBarrier(graph, cmd, .{ .host = true }, .{ .host_read = true });
}

fn recordBarrier(graph: *ComputeGraph, cmd: types.CommandBuffer, dst_stage: types.PipelineStageFlags, dst_access: types.AccessFlags) void {
    const barrier = types.MemoryBarrier{ .src_access_mask = .{ .memory_write = true }, .dst_access_mask = dst_access };
    graph.ctx.device_dispatch.vkCmdPipelineBarrier.?(cmd, .{ .all_commands = true }, dst_stage, .{}, 1, @ptrCast(&barrier), 0, null, 0, null);
}

/// Have a profiler with room for every task.
fn fitProfiler(graph: *ComputeGraph) !void {
    const needed: u32 = @intCast(graph.tasks.items.len);
    if (graph.profiler) |*profiler| {
        if (profiler.maxTasks() >= needed) return;
    }
    const larger = try GpuProfiler.initCapacity(graph.ctx, graph.allocator, needed);
    if (graph.profiler) |*profiler| {
        // Earlier runs may still write to its queries.
        waitPending(graph) catch |e| {
            var unused = larger;
            unused.deinit();
            return e;
        };
        profiler.deinit();
    }
    graph.profiler = larger;
}

/// Free what the device has finished with, without waiting.
fn reclaimFinished(graph: *ComputeGraph) err.Error!void {
    while (graph.pending.items.len > 0) {
        if (!try graph.pending.items[0].fence.wait(0)) return;
        var finished = graph.pending.orderedRemove(0);
        finished.deinit();
    }
}

pub fn waitPending(graph: *ComputeGraph) err.Error!void {
    while (graph.pending.items.len > 0) {
        try graph.pending.items[0].fence.waitForever();
        var finished = graph.pending.orderedRemove(0);
        finished.deinit();
    }
}

pub fn submitAsync(graph: *ComputeGraph) !u32 {
    const coordinator = graph.coordinator orelse return error.NoCoordinatorAttached;
    if (!graph.compiled) try graph.compile();
    if (graph.profiler != null) try fitProfiler(graph);

    var accesses: std.ArrayListUnmanaged(batch.ResourceAccess) = .empty;
    defer accesses.deinit(graph.allocator);
    try collectAccesses(graph, &accesses);

    const joins_frame = coordinator.recording;
    if (!joins_frame) try coordinator.beginFrame();
    const frame = coordinator.getCurrentFrame();
    const cmd = try coordinator.beginCompute(&.{accesses.items});
    try recordSession(graph, cmd);
    graph.profile_marker = coordinator.recordingMarker();
    if (!joins_frame) try coordinator.endFrame();
    return frame;
}

/// Everything that the graph does with each buffer, for the coordinator.
fn collectAccesses(graph: *ComputeGraph, accesses: *std.ArrayListUnmanaged(batch.ResourceAccess)) !void {
    for (graph.tasks.items) |task| {
        for (task.resources) |usage| {
            const buffer = graph.resources.items[usage.handle.id].buffer orelse continue;
            const use = usage.use();
            try accesses.append(graph.allocator, .{
                .resource = .{ .buffer = buffer },
                .stage = use.stage,
                .access = use.access,
            });
        }
    }
}

pub fn submitAsyncAndWait(graph: *ComputeGraph) !ExecutionResult {
    const start_time = nanoTimestamp();
    const coordinator = graph.coordinator orelse return error.NoCoordinatorAttached;
    // Its own frame has to end before anybody can wait for it.
    if (coordinator.recording) return err.Error.NotReady;
    _ = try submitAsync(graph);
    try coordinator.waitCurrentFrame();
    graph.settleProfile();
    return executionResult(graph, start_time, true);
}
