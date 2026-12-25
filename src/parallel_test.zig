// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! ENG-8274: every operation of `parallel` writes every result, however many
//! items there are and however full the thread pool is.

const std = @import("std");
const testing = std.testing;
const tp = @import("thread_pool");
const parallel = @import("parallel.zig");

/// Around the limits for using the pool and for 64 chunks
const lengths = [_]usize{ 0, 1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 191, 1000 };
const max_length = 1000;

/// Holds places in the pool until something opens it, or its time is over.
const Gate = struct {
    var is_open: std.atomic.Value(bool) = .init(true);
    var deadline: i96 = 0;

    fn now() i96 {
        return std.Io.Clock.awake.now(testing.io).nanoseconds;
    }

    fn closeFor(seconds: i96) void {
        deadline = now() + seconds * std.time.ns_per_s;
        is_open.store(false, .release);
    }

    fn hold(_: *anyopaque, _: *tp.TaskContext) void {
        while (!is_open.load(.acquire) and now() < deadline) std.Thread.yield() catch {};
    }

    /// Each operation calls it, also for the items that the pool has no place for.
    fn open() void {
        is_open.store(true, .release);
    }
};

fn compile(variant: []const parallel.SpecValue, _: std.mem.Allocator) parallel.ShaderCompileResult {
    Gate.open();
    return .{ .success = true, .variant_index = @intCast(variant[0].value), .error_msg = null };
}

fn create(device: parallel.DeviceInfo, _: std.mem.Allocator) parallel.ContextCreateResult {
    Gate.open();
    return .{ .success = true, .context_handle = device.physical_device, .error_code = null };
}

fn record(input: parallel.CommandBufferInput) parallel.CommandBufferResult {
    Gate.open();
    return .{ .success = true, .error_code = @intCast(input.buffer_handle) };
}

fn copy(op: parallel.BufferCopyOp) parallel.BufferCopyResult {
    Gate.open();
    return .{ .success = true, .bytes_copied = op.size };
}

const Operation = enum {
    shader_precompile,
    context_create,
    command_record,
    buffer_copy,

    /// Item i has to give the result i. The results start with another value.
    fn check(operation: Operation, len: usize) !void {
        switch (operation) {
            .shader_precompile => try checkShaders(len),
            .context_create => try checkContexts(len),
            .command_record => try checkCommands(len),
            .buffer_copy => try checkCopies(len),
        }
    }
};

fn checkShaders(len: usize) !void {
    var values: [max_length][1]parallel.SpecValue = undefined;
    var variants: [max_length][]const parallel.SpecValue = undefined;
    for (&values, &variants, 0..) |*value, *variant, i| {
        value.* = .{.{ .constant_id = 0, .value = i }};
        variant.* = value;
    }
    var results: [max_length]parallel.ShaderCompileResult = @splat(.{ .success = false, .variant_index = 9999, .error_msg = null });
    parallel.parallelShaderPrecompile(testing.allocator, variants[0..len], results[0..len], compile);
    for (results, 0..) |result, i| try testing.expectEqual(if (i < len) i else 9999, result.variant_index);
}

fn checkContexts(len: usize) !void {
    var devices: [max_length]parallel.DeviceInfo = undefined;
    for (&devices, 0..) |*device, i| device.* = .{ .physical_device = i, .queue_family = 0, .device_name = "" };
    var results: [max_length]parallel.ContextCreateResult = @splat(.{ .success = false, .context_handle = 9999, .error_code = null });
    parallel.parallelContextCreate(testing.allocator, devices[0..len], results[0..len], create);
    for (results, 0..) |result, i| try testing.expectEqual(if (i < len) i else 9999, result.context_handle.?);
}

fn checkCommands(len: usize) !void {
    var inputs: [max_length]parallel.CommandBufferInput = undefined;
    for (&inputs, 0..) |*input, i| {
        input.* = .{ .buffer_handle = i, .dispatch_x = 1, .dispatch_y = 1, .dispatch_z = 1, .pipeline = 0 };
    }
    var results: [max_length]parallel.CommandBufferResult = @splat(.{ .success = false, .error_code = 9999 });
    parallel.parallelCommandRecord(inputs[0..len], results[0..len], record);
    for (results, 0..) |result, i| try testing.expectEqual(if (i < len) @as(i32, @intCast(i)) else 9999, result.error_code.?);
}

fn checkCopies(len: usize) !void {
    var ops: [max_length]parallel.BufferCopyOp = undefined;
    for (&ops, 0..) |*op, i| op.* = .{ .src_buffer = 1, .dst_buffer = 2, .src_offset = 0, .dst_offset = 0, .size = i };
    var results: [max_length]parallel.BufferCopyResult = @splat(.{ .success = false, .bytes_copied = 9999 });
    parallel.parallelBufferCopy(ops[0..len], results[0..len], copy);
    for (results, 0..) |result, i| try testing.expectEqual(if (i < len) i else 9999, result.bytes_copied);
}

test "ENG-8274: every length gives every result" {
    defer parallel.deinitPool();
    for (std.enums.values(Operation)) |operation| for (lengths) |len| {
        errdefer std.debug.print("{t} of {d} items\n", .{ operation, len });
        try operation.check(len);
    };
}

test "ENG-8274: a full or nearly full pool loses no items" {
    var token: u8 = 0;
    // As many tasks as the pool has places; the operations make up to 64.
    var tasks: [1024]tp.BatchTask = @splat(.{ .task_fn = &Gate.hold, .ctx = @ptrCast(&token) });
    for (std.enums.values(Operation)) |operation| for ([_]usize{ 0, 1, 20, 63 }) |free| {
        errdefer std.debug.print("{t} with {d} free places\n", .{ operation, free });
        // A new pool each time: one takes back the place of a finished task a
        // little after the wait group has let go.
        const pool = parallel.getPool();
        defer parallel.deinitPool();
        Gate.closeFor(3);
        var held = pool.waitGroup();
        const result = try pool.submitBatch(tasks[free..], .{ .wait_group = &held });
        defer held.wait();
        defer Gate.open();
        try testing.expectEqual(tasks.len - free, result.submitted);
        try operation.check(max_length);
    };
}

test "ENG-8274: a pool that was shut down before loses no items" {
    for (std.enums.values(tp.ShutdownMode)) |mode| {
        errdefer std.debug.print("mode {t}\n", .{mode});
        defer parallel.deinitPool();
        try parallel.getPool().shutdown(mode, null);
        for (std.enums.values(Operation)) |operation| try operation.check(max_length);
    }
}

/// Waits until the pool has taken `submitted` tasks in all, of which `queued`
/// have not started. The submissions are over then: shutting down in one can
/// lose a task in thread-pool up to 0.2.12.
fn waitForTasks(pool: *tp.ThreadPool, submitted: u64, queued: u64) !void {
    const deadline = Gate.now() + 60 * std.time.ns_per_s;
    while (true) {
        const stats = pool.statsSnapshot();
        if (stats.submitted == submitted and stats.queue_depth_current == queued) return;
        if (Gate.now() > deadline) return error.TestTimeout;
        try std.Io.sleep(testing.io, .fromMilliseconds(1), .awake);
    }
}

fn runCheck(operation: Operation, outcome: *anyerror!void) void {
    outcome.* = operation.check(max_length);
}

fn checkShutdownDuring(operation: Operation, mode: tp.ShutdownMode) !void {
    const pool = parallel.getPool();
    defer parallel.deinitPool();
    var token: u8 = 0;
    const workers = pool.statsSnapshot().worker_stats.len;
    const holds: [256]tp.BatchTask = @splat(.{ .task_fn = &Gate.hold, .ctx = @ptrCast(&token) });
    if (workers > holds.len) return error.SkipZigTest;
    Gate.closeFor(120);
    defer Gate.open();
    // Each worker holds one, so that the operation's tasks stay in the queue.
    const held = try pool.submitBatch(holds[0..workers], .{});
    try testing.expectEqual(workers, held.submitted);
    try waitForTasks(pool, workers, 0);

    var outcome: anyerror!void = error.NotRun;
    const thread = try std.Thread.spawn(.{}, runCheck, .{ operation, &outcome });
    {
        defer thread.join();
        errdefer Gate.open();
        try waitForTasks(pool, workers + 64, 64);
        // Starts the shutdown and gives up waiting for the held workers.
        try testing.expectError(error.Timeout, pool.shutdown(mode, 1));
        Gate.open();
    }
    try outcome;
}

test "ENG-8274: a shutdown during an operation loses no items" {
    for (std.enums.values(tp.ShutdownMode)) |mode| for (std.enums.values(Operation)) |operation| {
        errdefer std.debug.print("{t} with a shutdown that is to {t}\n", .{ operation, mode });
        try checkShutdownDuring(operation, mode);
    };
}
