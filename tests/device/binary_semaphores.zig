// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Lets a validation layer follow timeline semaphores that it does not support.
//!
//! The synchronization validation of older layers, 1.3.275 for example, takes a
//! wait for a timeline value to be for the first signal of that semaphore. It
//! then reports work behind later signals as racing. Here each signal of a value
//! gets a binary semaphore too, and the first wait for that value waits for
//! both, in the same stage. Nothing else changes: a wait that the package
//! forgets is still missing, and the layer reports it.

const std = @import("std");
const vulkan = @import("vulkan");
const types = vulkan.vk.types;

const max_semaphores = 8;

const Signal = struct { timeline: types.Semaphore, value: u64, binary: types.Semaphore };

const State = struct {
    submit: *const fn (types.Queue, u32, [*]const types.SubmitInfo, ?types.Fence) callconv(.c) types.Result,
    ctx: *vulkan.Context,
    /// Signals that nobody has waited for
    signals: std.ArrayListUnmanaged(Signal) = .empty,
    /// All binary semaphores
    made: std.ArrayListUnmanaged(types.Semaphore) = .empty,
};

const allocator = std.heap.page_allocator;
var state: ?State = null;

/// Extends every submission through `ctx`. Call it before anything copies the
/// context's functions, for one context at a time, and `remove` at the end.
pub fn install(ctx: *vulkan.Context) void {
    std.debug.assert(state == null);
    state = .{ .submit = ctx.device_dispatch.vkQueueSubmit.?, .ctx = ctx };
    ctx.device_dispatch.vkQueueSubmit = &queueSubmit;
}

/// Waits for the device and frees the semaphores.
pub fn remove() void {
    const self = &state.?;
    self.ctx.waitIdle() catch |e| std.debug.print("waitIdle: {t}\n", .{e});
    for (self.made.items) |semaphore| self.ctx.device_dispatch.vkDestroySemaphore.?(self.ctx.device, semaphore, null);
    self.made.deinit(allocator);
    self.signals.deinit(allocator);
    self.ctx.device_dispatch.vkQueueSubmit = self.submit;
    state = null;
}

/// The semaphores of one half of a submission
const List = struct {
    semaphores: [max_semaphores]types.Semaphore = undefined,
    values: [max_semaphores]u64 = @splat(0),
    stages: [max_semaphores]types.PipelineStageFlags = undefined,
    len: u32 = 0,

    fn add(self: *List, semaphore: types.Semaphore, value: u64, stage: types.PipelineStageFlags) void {
        self.semaphores[self.len] = semaphore;
        self.values[self.len] = value;
        self.stages[self.len] = stage;
        self.len += 1;
    }
};

fn queueSubmit(queue: types.Queue, count: u32, infos: [*]const types.SubmitInfo, fence: ?types.Fence) callconv(.c) types.Result {
    const self = &state.?;
    if (count == 0 or infos[0].p_next == null) return self.submit(queue, count, infos, fence);
    // This package submits one batch at a time.
    std.debug.assert(count == 1);
    var info = infos[0];
    var values = @as(*const types.TimelineSemaphoreSubmitInfo, @ptrCast(@alignCast(info.p_next))).*;
    std.debug.assert(values.s_type == .timeline_semaphore_submit_info);

    var waits = List{};
    for (0..info.wait_semaphore_count) |i| {
        const wanted = Signal{ .timeline = info.p_wait_semaphores.?[i], .value = values.p_wait_semaphore_values.?[i], .binary = undefined };
        const stage = info.p_wait_dst_stage_mask.?[i];
        waits.add(wanted.timeline, wanted.value, stage);
        if (takeSignal(self, wanted)) |binary| waits.add(binary, 0, stage);
    }
    var signals = List{};
    for (0..info.signal_semaphore_count) |i| {
        const timeline = info.p_signal_semaphores.?[i];
        const value = values.p_signal_semaphore_values.?[i];
        signals.add(timeline, value, .{});
        const binary = makeSignal(self, timeline, value) catch return .error_out_of_host_memory;
        signals.add(binary, 0, .{});
    }

    info.p_next = &values;
    info.wait_semaphore_count = waits.len;
    info.p_wait_semaphores = &waits.semaphores;
    info.p_wait_dst_stage_mask = &waits.stages;
    info.signal_semaphore_count = signals.len;
    info.p_signal_semaphores = &signals.semaphores;
    values.wait_semaphore_value_count = waits.len;
    values.p_wait_semaphore_values = &waits.values;
    values.signal_semaphore_value_count = signals.len;
    values.p_signal_semaphore_values = &signals.values;
    return self.submit(queue, 1, @ptrCast(&info), fence);
}

/// A binary semaphore allows one wait.
fn takeSignal(self: *State, wanted: Signal) ?types.Semaphore {
    for (self.signals.items, 0..) |signal, i| {
        if (signal.timeline == wanted.timeline and signal.value == wanted.value) return self.signals.swapRemove(i).binary;
    }
    return null;
}

fn makeSignal(self: *State, timeline: types.Semaphore, value: u64) !types.Semaphore {
    try self.made.ensureUnusedCapacity(allocator, 1);
    try self.signals.ensureUnusedCapacity(allocator, 1);
    var binary: types.Semaphore = undefined;
    const result = self.ctx.device_dispatch.vkCreateSemaphore.?(self.ctx.device, &.{}, null, &binary);
    if (result != .success) return error.NoSemaphore;
    self.made.appendAssumeCapacity(binary);
    self.signals.appendAssumeCapacity(.{ .timeline = timeline, .value = value, .binary = binary });
    return binary;
}

// A driver that writes down the last submission
const Fake = struct {
    var made: usize = 0;
    var waits: List = .{};
    var signals: List = .{};

    fn create(_: types.Device, _: *const types.SemaphoreCreateInfo, _: ?*const anyopaque, out: *types.Semaphore) callconv(.c) types.Result {
        made += 1;
        out.* = @ptrFromInt(0x1000 * made);
        return .success;
    }
    fn destroy(_: types.Device, _: types.Semaphore, _: ?*const anyopaque) callconv(.c) void {
        made -= 1;
    }
    fn idle(_: types.Device) callconv(.c) types.Result {
        return .success;
    }
    fn submit(_: types.Queue, _: u32, infos: [*]const types.SubmitInfo, _: ?types.Fence) callconv(.c) types.Result {
        const info = infos[0];
        const values: *const types.TimelineSemaphoreSubmitInfo = @ptrCast(@alignCast(info.p_next.?));
        std.debug.assert(values.wait_semaphore_value_count == info.wait_semaphore_count);
        std.debug.assert(values.signal_semaphore_value_count == info.signal_semaphore_count);
        waits = .{};
        signals = .{};
        for (0..info.wait_semaphore_count) |i| {
            waits.add(info.p_wait_semaphores.?[i], values.p_wait_semaphore_values.?[i], info.p_wait_dst_stage_mask.?[i]);
        }
        for (0..info.signal_semaphore_count) |i| {
            signals.add(info.p_signal_semaphores.?[i], values.p_signal_semaphore_values.?[i], .{});
        }
        return .success;
    }
};

test "a wait for a timeline value also gets the semaphore of its signal" {
    var ctx: vulkan.Context = undefined;
    ctx.device = @ptrFromInt(0x10);
    ctx.device_dispatch = .{
        .vkQueueSubmit = &Fake.submit,
        .vkCreateSemaphore = &Fake.create,
        .vkDestroySemaphore = &Fake.destroy,
        .vkDeviceWaitIdle = &Fake.idle,
    };
    install(&ctx);
    const a: types.Semaphore = @ptrFromInt(0xa0);
    const b: types.Semaphore = @ptrFromInt(0xb0);
    const cmd: types.CommandBuffer = @ptrFromInt(0x20);
    const stage = types.PipelineStageFlags{ .transfer = true };
    for ([_]struct { signal: u64, wait: u64, binary: ?usize }{
        .{ .signal = 1, .wait = 9, .binary = null },
        .{ .signal = 2, .wait = 9, .binary = null },
        // The binary semaphore of the second signal, and only once
        .{ .signal = 3, .wait = 2, .binary = 0x2000 },
        .{ .signal = 4, .wait = 2, .binary = null },
    }) |step| {
        const values = types.TimelineSemaphoreSubmitInfo{
            .wait_semaphore_value_count = 1,
            .p_wait_semaphore_values = @ptrCast(&step.wait),
            .signal_semaphore_value_count = 1,
            .p_signal_semaphore_values = @ptrCast(&step.signal),
        };
        const info = types.SubmitInfo{
            .p_next = &values,
            .wait_semaphore_count = 1,
            .p_wait_semaphores = @ptrCast(&a),
            .p_wait_dst_stage_mask = @ptrCast(&stage),
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cmd),
            .signal_semaphore_count = 1,
            .p_signal_semaphores = @ptrCast(&a),
        };
        try std.testing.expectEqual(.success, ctx.device_dispatch.vkQueueSubmit.?(@ptrFromInt(0x30), 1, @ptrCast(&info), null));
        try std.testing.expectEqual(2, Fake.signals.len);
        try std.testing.expectEqual(step.signal, Fake.signals.values[0]);
        try std.testing.expectEqual(step.wait, Fake.waits.values[0]);
        try std.testing.expectEqual(if (step.binary == null) @as(u32, 1) else 2, Fake.waits.len);
        if (step.binary) |binary| {
            try std.testing.expectEqual(binary, @intFromPtr(Fake.waits.semaphores[1]));
            try std.testing.expectEqual(stage, Fake.waits.stages[1]);
        }
    }
    // Another semaphore's values are its own.
    try std.testing.expectEqual(null, takeSignal(&state.?, .{ .timeline = b, .value = 3, .binary = undefined }));
    remove();
    try std.testing.expectEqual(0, Fake.made);
    try std.testing.expectEqual(&Fake.submit, ctx.device_dispatch.vkQueueSubmit.?);
}
