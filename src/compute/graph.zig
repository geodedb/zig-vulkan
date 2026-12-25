// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Compute Graph
//!
//! DAG-based compute task scheduling with automatic barrier insertion.
//! Allows defining compute operations as a graph of dependencies, with
//! the system automatically determining the execution order and inserting
//! memory barriers where needed.
//!
//! Features:
//! - Declarative task graph definition
//! - Automatic topological sorting
//! - Memory barrier insertion based on resource usage
//! - Independent tasks share a level, without barriers between them, so that
//!   the device can run them in parallel
//!
//! Tasks that use the same resource run in the order in which they were added,
//! unless both only read it. The whole graph runs on the compute queue.

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("context.zig").Context;
const access_state = @import("access_state.zig");
const graph_dot = @import("graph_dot.zig");
const graph_profiler = @import("graph_profiler.zig");
const graph_submit = @import("graph_submit.zig");
const async_compute = @import("async_compute.zig");
const AsyncCoordinator = async_compute.AsyncCoordinator;

pub const GpuProfiler = graph_profiler.GpuProfiler;
pub const ProfileResults = graph_profiler.ProfileResults;
pub const TaskProfile = graph_profiler.TaskProfile;

/// Resource access mode for dependency tracking
pub const AccessMode = enum {
    read,
    write,
    read_write,

    pub fn isRead(self: AccessMode) bool {
        return self == .read or self == .read_write;
    }

    pub fn isWrite(self: AccessMode) bool {
        return self == .write or self == .read_write;
    }
};

/// Resource handle for graph tracking
pub const ResourceHandle = struct {
    id: u32,
    /// How often the graph had been cleared when it made the handle
    generation: u32 = 0,
};

/// Resource usage declaration
pub const ResourceUsage = struct {
    handle: ResourceHandle,
    access: AccessMode,
    /// The stages that use the resource, for example `.transfer` for copies
    stage: types.PipelineStageFlags = .{ .compute_shader = true },

    /// The matching masks of a barrier
    pub fn use(self: ResourceUsage) access_state.Use {
        const reads = self.access.isRead();
        const writes = self.access.isWrite();
        const known = types.PipelineStageFlags{ .compute_shader = true, .transfer = true, .host = true, .draw_indirect = true };
        const others = @as(u32, @bitCast(self.stage)) & ~@as(u32, @bitCast(known)) != 0;
        return .{ .stage = self.stage, .access = .{
            .shader_read = reads and self.stage.compute_shader,
            .shader_write = writes and self.stage.compute_shader,
            .transfer_read = reads and self.stage.transfer,
            .transfer_write = writes and self.stage.transfer,
            .host_read = reads and self.stage.host,
            .host_write = writes and self.stage.host,
            .indirect_command_read = reads and self.stage.draw_indirect,
            .memory_read = reads and others,
            .memory_write = writes and others,
        } };
    }
};

/// Task callback type
pub const TaskCallback = *const fn (
    ctx: *Context,
    cmd: types.CommandBuffer,
    user_data: ?*anyopaque,
) void;

/// What kind of queue suits a task
///
/// The graph itself records everything for the compute queue; it only counts
/// and draws the hints. The functions help callers that split work themselves.
pub const TaskQueueHint = enum {
    /// Use the compute queue (default)
    compute,
    /// Use a dedicated transfer queue if available, else compute
    transfer,
    /// No preference
    auto,

    pub fn getQueue(self: TaskQueueHint, ctx: *Context) types.Queue {
        return switch (self) {
            .compute, .auto => ctx.compute_queue,
            .transfer => ctx.transfer_queue orelse ctx.compute_queue,
        };
    }

    pub fn getQueueFamily(self: TaskQueueHint, ctx: *Context) u32 {
        return switch (self) {
            .compute, .auto => ctx.compute_queue_family,
            .transfer => ctx.transfer_queue_family orelse ctx.compute_queue_family,
        };
    }

    pub fn needsQueueOwnershipTransfer(self: TaskQueueHint, other: TaskQueueHint, ctx: *Context) bool {
        return self.getQueueFamily(ctx) != other.getQueueFamily(ctx);
    }
};

/// Compute task node in the graph
pub const TaskNode = struct {
    /// Unique task identifier
    id: u32,
    /// Human-readable name for debugging
    name: []const u8,
    /// Queue hint for this task
    queue_hint: TaskQueueHint = .compute,
    /// Pipeline to bind (optional, may use previously bound)
    pipeline: ?types.Pipeline = null,
    /// Pipeline layout for this task
    layout: ?types.PipelineLayout = null,
    /// Descriptor sets to bind
    descriptor_sets: []const types.DescriptorSet = &.{},
    /// Push constant data
    push_constants: ?[]const u8 = null,
    /// Dispatch dimensions
    workgroups: [3]u32 = .{ 1, 1, 1 },
    /// Resources this task uses
    resources: []const ResourceUsage = &.{},
    /// Optional callback for custom operations
    callback: ?TaskCallback = null,
    user_data: ?*anyopaque = null,

    /// Dependencies from `ComputeGraph.addDependency`
    explicit_dependencies: std.ArrayListUnmanaged(u32) = .empty,
    /// Computed by `ComputeGraph.compile`
    dependencies: std.ArrayListUnmanaged(u32) = .empty,
    dependents: std.ArrayListUnmanaged(u32) = .empty,
    /// Topological level for parallel execution
    level: u32 = 0,

    fn deinit(self: *TaskNode, allocator: std.mem.Allocator) void {
        self.explicit_dependencies.deinit(allocator);
        self.dependencies.deinit(allocator);
        self.dependents.deinit(allocator);
    }
};

/// The barrier before a level
pub const BarrierInfo = struct {
    level: u32,
    src_stage: types.PipelineStageFlags,
    dst_stage: types.PipelineStageFlags,
    src_access: types.AccessFlags,
    dst_access: types.AccessFlags,
};

/// Compute graph for task scheduling
pub const ComputeGraph = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,
    /// Copies of what the caller passes in
    arena: std.heap.ArenaAllocator,

    /// All tasks in the graph, by id
    tasks: std.ArrayListUnmanaged(TaskNode) = .empty,
    /// Registered resources, by id
    resources: std.ArrayListUnmanaged(ResourceInfo) = .empty,
    /// Counts the calls of `clear`, which make old handles invalid
    generation: u32 = 0,

    /// Computed execution order, level by level
    execution_order: std.ArrayListUnmanaged(u32) = .empty,
    /// Required barriers, at most one for each level
    barriers: std.ArrayListUnmanaged(BarrierInfo) = .empty,
    /// Execution levels for parallel scheduling
    levels: std.ArrayListUnmanaged(std.ArrayListUnmanaged(u32)) = .empty,
    compiled: bool = false,

    /// Optional GPU profiler for timestamp queries
    profiler: ?GpuProfiler = null,
    /// Optional async coordinator for frame-based execution
    coordinator: ?*AsyncCoordinator = null,
    /// What the coordinator has to submit before there is a profile
    profile_marker: ?async_compute.Marker = null,
    /// Submissions that the device may still run
    pending: std.ArrayListUnmanaged(graph_submit.Pending) = .empty,

    const ResourceInfo = struct {
        name: []const u8,
        buffer: ?types.Buffer = null,
        size: u64 = 0,
        /// Last task that wrote, while compiling
        last_write: ?u32 = null,
        /// Tasks that read since then, while compiling
        readers: std.ArrayListUnmanaged(u32) = .empty,
        /// What the levels so far did, while compiling
        state: access_state.AccessState = .{},
    };

    pub fn init(allocator: std.mem.Allocator, ctx: *Context) Self {
        return .{ .allocator = allocator, .ctx = ctx, .arena = .init(allocator) };
    }

    /// Waits for what `submit` left running.
    pub fn deinit(self: *Self) void {
        self.waitPending() catch |e| {
            std.log.warn("ComputeGraph.deinit: waiting failed: {s}", .{@errorName(e)});
            for (self.pending.items) |*pending| pending.deinit();
        };
        self.pending.deinit(self.allocator);
        if (self.profiler) |*profiler| profiler.deinit();
        self.freeNodes();
        self.tasks.deinit(self.allocator);
        self.resources.deinit(self.allocator);
        self.execution_order.deinit(self.allocator);
        self.barriers.deinit(self.allocator);
        self.levels.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    fn freeNodes(self: *Self) void {
        self.reset();
        for (self.tasks.items) |*task| task.deinit(self.allocator);
        for (self.resources.items) |*resource| resource.readers.deinit(self.allocator);
    }

    /// Enable GPU timestamp profiling for this graph
    /// Returns FeatureNotPresent if the compute queue has no timestamps
    pub fn enableProfiling(self: *Self) err.Error!void {
        if (self.profiler == null) self.profiler = try GpuProfiler.init(self.ctx, self.allocator);
    }

    /// Disable GPU profiling and free resources. The device must have finished
    /// all command buffers with this graph in them.
    pub fn disableProfiling(self: *Self) void {
        if (self.profiler) |*profiler| profiler.deinit();
        self.profiler = null;
    }

    /// Check if profiling is enabled
    pub fn isProfilingEnabled(self: Self) bool {
        return self.profiler != null;
    }

    /// Check if async transfer queue is available
    pub fn hasAsyncTransfer(self: Self) bool {
        return self.ctx.transfer_queue != null and self.getTransferQueueFamily() != self.ctx.compute_queue_family;
    }

    /// Get the transfer queue family index (or compute queue as fallback)
    pub fn getTransferQueueFamily(self: Self) u32 {
        return self.ctx.transfer_queue_family orelse self.ctx.compute_queue_family;
    }

    /// Count the queue hints
    pub fn getQueueStats(self: Self) struct {
        compute_tasks: u32,
        transfer_tasks: u32,
        auto_tasks: u32,
    } {
        var counts = std.EnumArray(TaskQueueHint, u32).initFill(0);
        for (self.tasks.items) |task| counts.getPtr(task.queue_hint).* += 1;
        return .{
            .compute_tasks = counts.get(.compute),
            .transfer_tasks = counts.get(.transfer),
            .auto_tasks = counts.get(.auto),
        };
    }

    /// Attach an async coordinator for `submitAsync`
    pub fn attachCoordinator(self: *Self, coord: *AsyncCoordinator) void {
        self.detachCoordinator();
        self.coordinator = coord;
    }

    /// Detach the async coordinator. After `submitAsync` into an open frame, end
    /// the frame first, or there is no profile of that run.
    pub fn detachCoordinator(self: *Self) void {
        self.settleProfile();
        self.profile_marker = null;
        self.coordinator = null;
    }

    /// Release the profile if the coordinator has submitted its commands. The
    /// functions that need this call it themselves.
    pub fn settleProfile(self: *Self) void {
        const marker = self.profile_marker orelse return;
        if (!self.coordinator.?.isSubmitted(marker)) return;
        if (self.profiler) |*profiler| profiler.markSubmitted();
        self.profile_marker = null;
    }

    /// Check if a coordinator is attached
    pub fn hasCoordinator(self: Self) bool {
        return self.coordinator != null;
    }

    /// Get the attached coordinator (if any)
    pub fn getCoordinator(self: *Self) ?*AsyncCoordinator {
        return self.coordinator;
    }

    /// Register a resource for tracking. Only `submitAsync` needs the buffer.
    pub fn registerResource(self: *Self, name: []const u8, buffer: ?types.Buffer, size: u64) !ResourceHandle {
        const id: u32 = @intCast(self.resources.items.len);
        try self.resources.append(self.allocator, .{
            .name = try self.arena.allocator().dupe(u8, name),
            .buffer = buffer,
            .size = size,
        });
        return .{ .id = id, .generation = self.generation };
    }

    /// Add a compute task to the graph, which copies everything but
    /// `user_data`. `resources` must name whatever the task shares with others.
    pub fn addTask(self: *Self, config: struct {
        name: []const u8,
        queue_hint: TaskQueueHint = .compute,
        pipeline: ?types.Pipeline = null,
        layout: ?types.PipelineLayout = null,
        descriptor_sets: []const types.DescriptorSet = &.{},
        push_constants: ?[]const u8 = null,
        workgroups: [3]u32 = .{ 1, 1, 1 },
        resources: []const ResourceUsage = &.{},
        callback: ?TaskCallback = null,
        user_data: ?*anyopaque = null,
    }) !u32 {
        for (config.resources) |usage| {
            if (usage.handle.id >= self.resources.items.len or usage.handle.generation != self.generation) {
                return error.InvalidResource;
            }
        }
        const needs_layout = config.descriptor_sets.len > 0 or config.push_constants != null;
        if (needs_layout and config.layout == null) return error.MissingPipelineLayout;

        const id: u32 = @intCast(self.tasks.items.len);
        const arena = self.arena.allocator();
        try self.tasks.append(self.allocator, .{
            .id = id,
            .name = try arena.dupe(u8, config.name),
            .queue_hint = config.queue_hint,
            .pipeline = config.pipeline,
            .layout = config.layout,
            .descriptor_sets = try arena.dupe(types.DescriptorSet, config.descriptor_sets),
            .push_constants = if (config.push_constants) |data| try arena.dupe(u8, data) else null,
            .workgroups = config.workgroups,
            .resources = try arena.dupe(ResourceUsage, config.resources),
            .callback = config.callback,
            .user_data = config.user_data,
        });
        self.compiled = false;
        return id;
    }

    /// Add a task that records copies and the like in `callback`. Pass
    /// `.stage = .{ .transfer = true }` with its resources.
    pub fn addTransferTask(self: *Self, config: struct {
        name: []const u8,
        resources: []const ResourceUsage = &.{},
        callback: TaskCallback,
        user_data: ?*anyopaque = null,
    }) !u32 {
        return self.addTask(.{
            .name = config.name,
            .queue_hint = .transfer,
            .resources = config.resources,
            .callback = config.callback,
            .user_data = config.user_data,
        });
    }

    /// Have the task `to` wait for `from` and see all that it wrote, for what
    /// their resources do not tell. It gets a barrier against all commands.
    /// Note: Self-dependencies (from == to) are not allowed and will return InvalidTaskId
    /// Duplicate dependencies are silently ignored (idempotent operation)
    pub fn addDependency(self: *Self, from: u32, to: u32) !void {
        if (from >= self.tasks.items.len or to >= self.tasks.items.len or from == to) return error.InvalidTaskId;
        const explicit = &self.tasks.items[to].explicit_dependencies;
        if (std.mem.indexOfScalar(u32, explicit.items, from) != null) return;
        try explicit.append(self.allocator, from);
        self.compiled = false;
    }

    /// Compile the graph - compute dependencies and execution order
    pub fn compile(self: *Self) !void {
        self.reset();
        errdefer self.reset();
        for (self.tasks.items) |task| {
            for (task.explicit_dependencies.items) |from| try self.link(from, task.id);
        }
        try self.computeResourceDependencies();
        try self.computeLevels();
        try self.computeBarriers();
        self.compiled = true;
    }

    fn link(self: *Self, from: u32, to: u32) !void {
        const dependencies = &self.tasks.items[to].dependencies;
        // A task that uses a resource twice does not wait for itself.
        if (from == to or std.mem.indexOfScalar(u32, dependencies.items, from) != null) return;
        try dependencies.append(self.allocator, from);
        errdefer _ = dependencies.pop();
        try self.tasks.items[from].dependents.append(self.allocator, to);
    }

    fn computeResourceDependencies(self: *Self) !void {
        for (self.tasks.items) |task| {
            for (task.resources) |usage| {
                const resource = &self.resources.items[usage.handle.id];
                if (resource.last_write) |writer| try self.link(writer, task.id);
                if (usage.access.isWrite()) {
                    for (resource.readers.items) |reader| try self.link(reader, task.id);
                    resource.readers.clearRetainingCapacity();
                    resource.last_write = task.id;
                } else if (resource.last_write != task.id) {
                    try resource.readers.append(self.allocator, task.id);
                }
            }
        }
    }

    /// Put each task on the first level after all of its dependencies.
    fn computeLevels(self: *Self) !void {
        const remaining = try self.allocator.alloc(usize, self.tasks.items.len);
        defer self.allocator.free(remaining);
        var ready: std.ArrayListUnmanaged(u32) = .empty;
        defer ready.deinit(self.allocator);
        for (self.tasks.items, remaining) |task, *count| {
            count.* = task.dependencies.items.len;
            if (count.* == 0) try ready.append(self.allocator, task.id);
        }

        while (ready.items.len > 0) {
            const level: u32 = @intCast(self.levels.items.len);
            try self.levels.ensureUnusedCapacity(self.allocator, 1);
            self.levels.appendAssumeCapacity(ready);
            ready = .empty;
            for (self.levels.items[level].items) |id| {
                try self.execution_order.append(self.allocator, id);
                const task = &self.tasks.items[id];
                task.level = level;
                for (task.dependents.items) |dependent| {
                    remaining[dependent] -= 1;
                    if (remaining[dependent] == 0) try ready.append(self.allocator, dependent);
                }
            }
        }

        if (self.execution_order.items.len != self.tasks.items.len) {
            self.reportCycle(remaining);
            return error.CyclicDependency;
        }
    }

    fn reportCycle(self: *const Self, remaining: []const usize) void {
        std.log.warn("[ComputeGraph] Cyclic dependency: these tasks wait for each other or for one that does", .{});
        for (self.tasks.items, remaining) |task, count| {
            if (count == 0) continue;
            std.log.warn("  - Task {d}: '{s}'", .{ task.id, task.name });
        }
    }

    fn computeBarriers(self: *Self) !void {
        for (self.levels.items, 0..) |level, index| {
            var dependency = access_state.Dependency{};
            for (level.items) |id| {
                const task = self.tasks.items[id];
                // It may be about more than the resources that the tasks share.
                if (task.explicit_dependencies.items.len > 0) dependency = dependency.merge(full_dependency);
                for (task.resources, 0..) |usage, i| {
                    if (isListedBefore(task.resources, i)) continue;
                    const state = &self.resources.items[usage.handle.id].state;
                    const step = state.next(combinedUse(task.resources, usage.handle.id));
                    state.* = step.state;
                    dependency = dependency.merge(step.dependency);
                }
            }
            if (dependency.isEmpty()) continue;
            try self.barriers.append(self.allocator, .{
                .level = @intCast(index),
                .src_stage = dependency.src.stage,
                .dst_stage = dependency.dst.stage,
                .src_access = dependency.src.access,
                .dst_access = dependency.dst.access,
            });
        }
    }

    const full_dependency = access_state.Dependency{
        .src = .{ .stage = .{ .all_commands = true }, .access = .{ .memory_write = true } },
        .dst = .{ .stage = .{ .all_commands = true }, .access = .{ .memory_read = true, .memory_write = true } },
    };

    /// Record the graph, which compiles it if needed. Work before and after it
    /// needs its own barriers; `submit` adds those itself.
    pub fn execute(self: *Self, cmd: types.CommandBuffer) !void {
        try self.executeWithLevels(cmd, null);
    }

    /// Like `execute`, but tells `level_callback` about each level before
    /// recording it. The device may run the tasks of a level in parallel.
    pub fn executeWithLevels(
        self: *Self,
        cmd: types.CommandBuffer,
        level_callback: ?*const fn (level: u32, task_count: usize) void,
    ) !void {
        if (!self.compiled) try self.compile();
        var barriers: []const BarrierInfo = self.barriers.items;
        var bound: ?types.Pipeline = null;
        for (self.levels.items, 0..) |level, index| {
            if (level_callback) |callback| callback(@intCast(index), level.items.len);
            if (barriers.len > 0 and barriers[0].level == index) {
                self.recordBarrier(cmd, barriers[0]);
                barriers = barriers[1..];
            }
            for (level.items) |id| {
                const task = &self.tasks.items[id];
                if (self.profiler) |*profiler| try profiler.beginTask(cmd, task.name);
                self.recordTask(cmd, task, &bound);
                if (self.profiler) |*profiler| profiler.endTask(cmd);
            }
        }
    }

    fn recordBarrier(self: *Self, cmd: types.CommandBuffer, info: BarrierInfo) void {
        const barrier = types.MemoryBarrier{ .src_access_mask = info.src_access, .dst_access_mask = info.dst_access };
        self.ctx.device_dispatch.vkCmdPipelineBarrier.?(cmd, info.src_stage, info.dst_stage, .{}, 1, @ptrCast(&barrier), 0, null, 0, null);
    }

    fn recordTask(self: *Self, cmd: types.CommandBuffer, task: *const TaskNode, bound: *?types.Pipeline) void {
        if (task.callback) |callback| {
            callback(self.ctx, cmd, task.user_data);
            bound.* = null; // It may have bound anything.
            return;
        }
        const table = self.ctx.device_dispatch;
        if (task.pipeline) |pipeline| {
            if (bound.* != pipeline) table.vkCmdBindPipeline.?(cmd, .compute, pipeline);
            bound.* = pipeline;
        }
        const sets = task.descriptor_sets;
        if (sets.len > 0) table.vkCmdBindDescriptorSets.?(cmd, .compute, task.layout.?, 0, @intCast(sets.len), sets.ptr, 0, null);
        if (task.push_constants) |data| {
            table.vkCmdPushConstants.?(cmd, task.layout.?, .{ .compute = true }, 0, @intCast(data.len), data.ptr);
        }
        table.vkCmdDispatch.?(cmd, task.workgroups[0], task.workgroups[1], task.workgroups[2]);
    }

    /// Get graph statistics
    pub fn getStats(self: Self) struct {
        task_count: usize,
        resource_count: usize,
        barrier_count: usize,
        level_count: usize,
        max_parallelism: usize,
    } {
        var max_parallelism: usize = 0;
        for (self.levels.items) |level| max_parallelism = @max(max_parallelism, level.items.len);
        return .{
            .task_count = self.tasks.items.len,
            .resource_count = self.resources.items.len,
            .barrier_count = self.barriers.items.len,
            .level_count = self.levels.items.len,
            .max_parallelism = max_parallelism,
        };
    }

    /// Print graph for debugging
    pub fn debugPrint(self: Self, writer: anytype) !void {
        try writer.print("Compute Graph ({d} tasks, {d} resources):\n", .{ self.tasks.items.len, self.resources.items.len });
        for (self.levels.items, 0..) |level, index| {
            try writer.print("  Level {d}:\n", .{index});
            for (level.items) |id| {
                const task = self.tasks.items[id];
                const size = task.workgroups;
                try writer.print("    [{d}] {s} ({d}x{d}x{d})\n", .{ id, task.name, size[0], size[1], size[2] });
            }
        }
        try writer.print("  Barriers: {d}\n", .{self.barriers.items.len});
    }

    // =========================================================================
    // High-Level Execution API
    // =========================================================================

    /// Execution result with timing information
    pub const ExecutionResult = struct {
        /// Time that the call took on the host, in nanoseconds
        total_time_ns: u64 = 0,
        /// GPU time in nanoseconds (if profiling is enabled and the call waited)
        gpu_time_ns: ?u64 = null,
        /// Number of tasks executed
        tasks_executed: u32 = 0,
        /// Number of barriers between the levels
        barriers_inserted: u32 = 0,
    };

    /// Submit options for graph execution
    pub const SubmitOptions = struct {
        /// Enable GPU profiling (requires timestamp queries)
        enable_profiling: bool = false,
        /// Wait for completion before returning
        wait_for_completion: bool = true,
        /// An unsignaled fence to signal on completion
        fence: ?types.Fence = null,
    };

    /// Record, submit, and optionally wait for graph execution. The graph runs
    /// after all earlier work on the compute queue, and the host may read its
    /// results from mapped memory once it has finished. A graph that is still
    /// running may be submitted again.
    pub fn submit(self: *Self, options: SubmitOptions) !ExecutionResult {
        return graph_submit.submit(self, options);
    }

    /// Wait for what `submit` left running
    pub fn waitPending(self: *Self) err.Error!void {
        return graph_submit.waitPending(self);
    }

    /// Get detailed profiling results from the last execution, and wait for it
    /// if it is still running. Free them with `ProfileResults.deinit`. Null if
    /// profiling is off or the last run was not submitted, because that failed
    /// or because the coordinator's frame has not ended.
    pub fn getLastProfileResults(self: *Self) ?ProfileResults {
        self.settleProfile();
        const profiler = if (self.profiler) |*profiler| profiler else return null;
        return profiler.readResults() catch |e| {
            if (e != err.Error.NotReady) std.log.warn("ComputeGraph: cannot read the profile: {s}", .{@errorName(e)});
            return null;
        };
    }

    /// Submit the graph as a frame of the attached coordinator, or record it
    /// into the coordinator's frame if one has begun; then `endFrame` submits
    /// it. The coordinator orders the graph after its transfers of buffers that
    /// were registered with a handle. Returns the index of the frame.
    pub fn submitAsync(self: *Self) !u32 {
        return graph_submit.submitAsync(self);
    }

    /// `submitAsync` in a frame of its own, and wait for it
    pub fn submitAsyncAndWait(self: *Self) !ExecutionResult {
        return graph_submit.submitAsyncAndWait(self);
    }

    /// Execute graph multiple times (for benchmarking), and sum up the results
    pub fn submitN(self: *Self, count: u32, options: SubmitOptions) !ExecutionResult {
        // One fence cannot be signaled more than once.
        if (options.fence != null and count > 1) return err.Error.InvalidArgument;
        var total = ExecutionResult{};
        for (0..count) |_| {
            const result = try self.submit(options);
            total.total_time_ns += result.total_time_ns;
            if (result.gpu_time_ns) |gpu_ns| total.gpu_time_ns = (total.gpu_time_ns orelse 0) + gpu_ns;
            total.tasks_executed += result.tasks_executed;
            total.barriers_inserted += result.barriers_inserted;
        }
        return total;
    }

    /// Forget what `compile` computed. Tasks, resources and explicit
    /// dependencies stay.
    pub fn reset(self: *Self) void {
        for (self.tasks.items) |*task| {
            task.dependencies.clearRetainingCapacity();
            task.dependents.clearRetainingCapacity();
            task.level = 0;
        }
        for (self.resources.items) |*resource| {
            resource.last_write = null;
            resource.readers.clearRetainingCapacity();
            resource.state = .{};
        }
        self.execution_order.clearRetainingCapacity();
        self.barriers.clearRetainingCapacity();
        for (self.levels.items) |*level| level.deinit(self.allocator);
        self.levels.clearRetainingCapacity();
        self.compiled = false;
    }

    /// Clear all tasks and resources. Old handles become invalid.
    pub fn clear(self: *Self) void {
        self.freeNodes();
        self.tasks.clearRetainingCapacity();
        self.resources.clearRetainingCapacity();
        _ = self.arena.reset(.retain_capacity);
        self.generation += 1;
    }

    /// Export graph to DOT format for visualization with GraphViz
    ///
    /// Returns a DOT-formatted string that can be rendered with `dot -Tpng graph.dot -o graph.png`
    /// Compile the graph first to see the dependencies.
    ///
    /// ## Example
    /// ```zig
    /// const dot = try graph.exportDot();
    /// defer graph.allocator.free(dot);
    /// ```
    pub fn exportDot(self: *Self) ![]const u8 {
        var output: std.Io.Writer.Allocating = .init(self.allocator);
        defer output.deinit();
        graph_dot.write(self, &output.writer) catch return error.OutOfMemory;
        return output.toOwnedSlice();
    }

    /// Export graph to DOT file
    pub fn exportDotToFile(self: *Self, path: []const u8) !void {
        const dot = try self.exportDot();
        defer self.allocator.free(dot);
        const io = std.Io.Threaded.global_single_threaded.io();
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = dot });
    }
};

fn isListedBefore(usages: []const ResourceUsage, index: usize) bool {
    for (usages[0..index]) |usage| if (usage.handle.id == usages[index].handle.id) return true;
    return false;
}

/// Everything that a task does with one resource
fn combinedUse(usages: []const ResourceUsage, id: u32) access_state.Use {
    var result = access_state.Use{ .stage = .{}, .access = .{} };
    for (usages) |usage| {
        if (usage.handle.id == id) result = result.merge(usage.use());
    }
    return result;
}

test {
    _ = @import("graph_test.zig");
}
