// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! GPU timestamps for the tasks of a compute graph

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("context.zig").Context;
const command = @import("command.zig");

/// GPU profiling result for a single task
pub const TaskProfile = struct {
    name: []const u8,
    /// Time since the start of the session
    start_ns: u64,
    end_ns: u64,

    pub fn durationNs(self: TaskProfile) u64 {
        return self.end_ns -| self.start_ns;
    }

    pub fn durationUs(self: TaskProfile) f64 {
        return @as(f64, @floatFromInt(self.durationNs())) / 1000.0;
    }

    pub fn durationMs(self: TaskProfile) f64 {
        return @as(f64, @floatFromInt(self.durationNs())) / 1_000_000.0;
    }
};

/// GPU profiler using timestamp queries
///
/// A task's time runs from the end of all earlier commands to the end of the
/// task. Tasks that overlap on the device therefore share their time.
pub const GpuProfiler = struct {
    const Self = @This();
    const default_tasks = 127;

    allocator: std.mem.Allocator,
    /// Query 0 is the session's start, 1 its end, then two for each task
    queries: command.TimestampQuery,
    /// Owned names of the tasks so far
    task_names: std.ArrayListUnmanaged([]const u8) = .empty,
    session: Session = .none,

    /// How far the last session has come
    const Session = enum { none, recording, recorded, submitted };

    /// Create a GPU profiler for up to 127 tasks
    pub fn init(ctx: *Context, allocator: std.mem.Allocator) err.Error!Self {
        return initCapacity(ctx, allocator, default_tasks);
    }

    /// Create a GPU profiler for up to `max_tasks` tasks. Returns
    /// FeatureNotPresent if the compute queue has no timestamps.
    pub fn initCapacity(ctx: *Context, allocator: std.mem.Allocator, max_tasks: u32) err.Error!Self {
        if (max_tasks > std.math.maxInt(u32) / 2 - 1) return err.Error.InvalidArgument;
        var queries = try command.TimestampQuery.init(ctx, max_tasks * 2 + 2);
        errdefer queries.deinit();
        var self = Self{ .allocator = allocator, .queries = queries };
        self.task_names.ensureTotalCapacityPrecise(allocator, max_tasks) catch return err.Error.OutOfHostMemory;
        return self;
    }

    /// Destroy the profiler
    pub fn deinit(self: *Self) void {
        self.clearNames();
        self.task_names.deinit(self.allocator);
        self.queries.deinit();
        self.* = undefined;
    }

    fn clearNames(self: *Self) void {
        for (self.task_names.items) |name| self.allocator.free(name);
        self.task_names.clearRetainingCapacity();
    }

    /// The most tasks that a session can have
    pub fn maxTasks(self: Self) u32 {
        return (self.queries.query_count - 2) / 2;
    }

    /// Begin profiling session - reset queries. `ComputeGraph.submit` and
    /// `submitAsync` do this and all that follows. To record a session yourself,
    /// call `begin` and `end` around the tasks, submit the command buffer, and
    /// then call `markSubmitted`.
    pub fn begin(self: *Self, cmd: types.CommandBuffer) void {
        self.clearNames();
        self.session = .recording;
        self.queries.reset(cmd, 0, self.queries.query_count);
        self.queries.writeTimestamp(cmd, .{ .top_of_pipe = true }, 0);
    }

    /// Record start of a task. End it before the next one begins.
    pub fn beginTask(self: *Self, cmd: types.CommandBuffer, name: []const u8) err.Error!void {
        if (self.session != .recording) return;
        if (self.task_names.items.len >= self.maxTasks()) return err.Error.TooManyObjects;
        const owned = self.allocator.dupe(u8, name) catch return err.Error.OutOfHostMemory;
        self.task_names.appendAssumeCapacity(owned);
        self.queries.writeTimestamp(cmd, .{ .bottom_of_pipe = true }, self.queryCount() - 2);
    }

    /// Record end of a task
    pub fn endTask(self: *Self, cmd: types.CommandBuffer) void {
        if (self.session != .recording) return;
        self.queries.writeTimestamp(cmd, .{ .bottom_of_pipe = true }, self.queryCount() - 1);
    }

    /// End profiling session
    pub fn end(self: *Self, cmd: types.CommandBuffer) void {
        if (self.session != .recording) return;
        self.queries.writeTimestamp(cmd, .{ .bottom_of_pipe = true }, 1);
        self.session = .recorded;
    }

    /// Say that the commands of the session were submitted successfully. Only
    /// then are there results to wait for.
    pub fn markSubmitted(self: *Self) void {
        if (self.session == .recorded) self.session = .submitted;
    }

    /// Read back the results of the last session, and wait for the device if it
    /// has not finished. NotReady if the session was not submitted.
    pub fn readResults(self: *Self) err.Error!ProfileResults {
        if (self.session != .submitted) return err.Error.NotReady;
        const ticks = try self.queries.getTicks(self.allocator, 0, self.queryCount());
        defer self.allocator.free(ticks);
        const session = ticks[0];

        var results = ProfileResults{
            .total_gpu_ns = self.queries.ticksToNs(session, ticks[1]),
            .tasks = &.{},
            .allocator = self.allocator,
        };
        results.tasks = self.copyTasks(session, ticks[2..]) catch return err.Error.OutOfHostMemory;
        return results;
    }

    fn copyTasks(self: *Self, session: u64, ticks: []const u64) std.mem.Allocator.Error![]const TaskProfile {
        var tasks: std.ArrayListUnmanaged(TaskProfile) = .empty;
        errdefer {
            for (tasks.items) |task| self.allocator.free(task.name);
            tasks.deinit(self.allocator);
        }
        try tasks.ensureTotalCapacityPrecise(self.allocator, self.task_names.items.len);
        for (self.task_names.items, 0..) |name, i| tasks.appendAssumeCapacity(.{
            .name = try self.allocator.dupe(u8, name),
            .start_ns = self.queries.ticksToNs(session, ticks[i * 2]),
            .end_ns = self.queries.ticksToNs(session, ticks[i * 2 + 1]),
        });
        return tasks.toOwnedSlice(self.allocator);
    }

    /// Get number of queries used
    pub fn queryCount(self: Self) u32 {
        return @intCast(2 + 2 * self.task_names.items.len);
    }
};

/// Profiling results from a graph execution
pub const ProfileResults = struct {
    total_gpu_ns: u64,
    /// In order of execution. Owns the names.
    tasks: []const TaskProfile,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *ProfileResults) void {
        for (self.tasks) |task| self.allocator.free(task.name);
        self.allocator.free(self.tasks);
        self.* = undefined;
    }

    pub fn totalGpuUs(self: ProfileResults) f64 {
        return @as(f64, @floatFromInt(self.total_gpu_ns)) / 1000.0;
    }

    pub fn totalGpuMs(self: ProfileResults) f64 {
        return @as(f64, @floatFromInt(self.total_gpu_ns)) / 1_000_000.0;
    }

    /// Print profiling summary
    pub fn print(self: ProfileResults, writer: anytype) !void {
        try writer.print("GPU Profile Results:\n", .{});
        try writer.print("  Total GPU time: {d:.3} ms\n", .{self.totalGpuMs()});
        try writer.print("  Tasks:\n", .{});
        for (self.tasks) |task| {
            try writer.print("    {s}: {d:.3} us\n", .{ task.name, task.durationUs() });
        }
    }
};
