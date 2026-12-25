// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Async Compute Coordination
//!
//! Records transfers and dispatches frame by frame, several frames in flight,
//! and places every barrier, semaphore and queue ownership transfer itself.
//!
//! With `Options.features` `.dedicated_queues` and `.timeline_semaphore`,
//! transfers run on the transfer queue and overlap with compute work that does
//! not use the same buffers. Without them everything runs on the compute queue.
//!
//! ## Example
//!
//! ```zig
//! var ctx = try vulkan.Context.init(allocator, .{
//!     .features = .{ .dedicated_queues = true, .timeline_semaphore = true },
//! });
//! var coordinator = try vulkan.AsyncCoordinator.init(&ctx, allocator, .{ .frame_count = 2 });
//! defer coordinator.deinit();
//!
//! try coordinator.beginFrame();
//! try coordinator.scheduleTransfer(&staging, &gpu, .upload);
//! try coordinator.scheduleCompute(.{
//!     .pipeline = pipeline.pipeline,
//!     .layout = pipeline.layout,
//!     .descriptor_sets = &.{set},
//!     .workgroups = .{ 16, 1, 1 },
//!     .writes = &.{.write(gpu.handle)}, // required: this is how it finds the dependencies
//! });
//! try coordinator.scheduleTransfer(&gpu, &readback, .download);
//! try coordinator.endFrame();
//! try coordinator.waitAll();
//! ```

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("context.zig").Context;
const command = @import("command.zig");
const queue_mod = @import("queue.zig");
const batch = @import("../command/batch.zig");
const access_state = @import("access_state.zig");
const Buffer = @import("buffer.zig").Buffer;

/// Async coordinator options
pub const CoordinatorOptions = struct {
    /// Number of frames for buffering (2 = double, 3 = triple)
    frame_count: u32 = 2,
    /// Use timeline semaphores if the context has them enabled
    use_timeline_semaphores: bool = true,
    /// Use the transfer queue if the context has one. Needs timeline semaphores.
    prefer_async_transfer: bool = true,
};

/// The direction of a transfer
pub const OperationType = enum {
    /// Data upload (CPU -> GPU)
    upload,
    /// Data download (GPU -> CPU). The host may read the destination once the
    /// frame has completed.
    download,
    /// GPU-to-GPU copy
    copy,
};

/// A point in the submitted work, from `AsyncCoordinator.mark`
pub const Marker = struct {
    frame: u64,
    values: [2]u64,
};

/// One of the queues that the coordinator uses
pub const Lane = enum { compute, transfer };

/// What the coordinator knows about a buffer
const Tracked = struct {
    owner: Lane,
    state: access_state.AccessState = .{},
    /// Timeline value of the owner's last submission that uses the buffer
    last_value: u64 = 0,
};

/// The command buffer that is being recorded
const Segment = struct {
    lane: Lane,
    cmd: types.CommandBuffer,
    /// What the other queue must have reached first
    wait_value: u64 = 0,
};

const LaneBuffers = struct {
    buffers: std.ArrayListUnmanaged(batch.ReusableCommandBuffer) = .empty,
    used: usize = 0,
};

/// Frame synchronization data
pub const FrameSync = struct {
    lanes: [2]LaneBuffers = .{ .{}, .{} },
    /// Frame completion, if there are no timeline semaphores
    fence: command.Fence,
    /// The number of the frame that uses this slot, counted from 1
    serial: u64 = 0,
    /// Timeline values that complete this frame
    values: [2]u64 = .{ 0, 0 },
    /// Whether this frame is in flight
    in_flight: bool = false,
};

/// Async compute coordinator
///
/// Buffers must have exclusive sharing, as `Buffer` creates them. Such a buffer
/// belongs to one queue family at a time, and the coordinator hands it over. It
/// takes a buffer that it does not know for one of the queue that uses it first
/// in the coordinator. If another queue wrote the buffer before, outside the
/// coordinator, the contents are undefined then: call `declareOwner` first.
/// To use a buffer outside the coordinator later, see `reclaim`. Work outside
/// it needs its own synchronization.
///
/// After any error but InvalidArgument and NotReady, only `deinit` is allowed.
pub const AsyncCoordinator = struct {
    ctx: *Context,
    allocator: std.mem.Allocator,
    frames: []FrameSync,
    current_frame: u32 = 0,
    serial: u64 = 0,
    recording: bool = false,
    segment: ?Segment = null,
    /// One timeline for each queue, as one semaphore's values may not
    /// overtake each other
    timelines: ?[2]queue_mod.TimelineSemaphore = null,
    transfer_pool: ?types.CommandPool = null,
    tracked: std.AutoHashMapUnmanaged(types.Buffer, Tracked) = .empty,

    const Self = @This();

    /// Initialize the async coordinator
    pub fn init(ctx: *Context, allocator: std.mem.Allocator, options: CoordinatorOptions) err.Error!Self {
        if (options.frame_count == 0) return err.Error.InvalidArgument;
        var self = Self{ .ctx = ctx, .allocator = allocator, .frames = &.{} };
        errdefer self.destroy();

        if (options.use_timeline_semaphores and ctx.options.features.timeline_semaphore) {
            var compute_timeline = try queue_mod.TimelineSemaphore.init(ctx, 0);
            errdefer compute_timeline.deinit();
            const transfer_timeline = try queue_mod.TimelineSemaphore.init(ctx, 0);
            self.timelines = .{ compute_timeline, transfer_timeline };
        }
        if (options.prefer_async_transfer and self.timelines != null and ctx.has_async_transfer) {
            self.transfer_pool = try createPool(ctx, ctx.transfer_queue_family.?);
        }

        var frames: std.ArrayListUnmanaged(FrameSync) = .empty;
        errdefer {
            for (frames.items) |*frame| frame.fence.deinit();
            frames.deinit(allocator);
        }
        frames.ensureTotalCapacityPrecise(allocator, options.frame_count) catch return err.Error.OutOfHostMemory;
        for (0..options.frame_count) |_| frames.appendAssumeCapacity(.{ .fence = try command.Fence.init(ctx, false) });
        self.frames = frames.toOwnedSlice(allocator) catch return err.Error.OutOfHostMemory;
        return self;
    }

    /// Deinitialize the coordinator, after the work that it submitted
    pub fn deinit(self: *Self) void {
        self.waitAll() catch |e| {
            std.log.warn("AsyncCoordinator.deinit: waitAll failed: {s}", .{@errorName(e)});
        };
        self.destroy();
        self.* = undefined;
    }

    fn destroy(self: *Self) void {
        for (self.frames) |*frame| {
            for (&frame.lanes) |*lane| {
                for (lane.buffers.items) |*cmd| cmd.deinit();
                lane.buffers.deinit(self.allocator);
            }
            frame.fence.deinit();
        }
        self.allocator.free(self.frames);
        if (self.transfer_pool) |pool| self.ctx.device_dispatch.vkDestroyCommandPool.?(self.ctx.device, pool, null);
        if (self.timelines) |*timelines| for (timelines) |*timeline| timeline.deinit();
        self.tracked.deinit(self.allocator);
    }

    /// Begin a new frame. Waits while the oldest frame still uses its slot.
    pub fn beginFrame(self: *Self) err.Error!void {
        if (self.recording) return err.Error.InvalidArgument;
        const frame = &self.frames[self.current_frame];
        try self.waitFrame(frame);
        for (&frame.lanes) |*lane| lane.used = 0;
        self.serial += 1;
        frame.serial = self.serial;
        frame.values = .{ 0, 0 };
        self.recording = true;
    }

    /// Schedule a copy of as much as fits, from the start of both buffers
    pub fn scheduleTransfer(self: *Self, src: *const Buffer, dst: *const Buffer, op: OperationType) err.Error!void {
        try self.scheduleTransferRegion(src, dst, op, 0, @min(src.size, dst.size));
    }

    /// Schedule a copy of `size` bytes at the same offset of both buffers
    pub fn scheduleTransferRegion(
        self: *Self,
        src: *const Buffer,
        dst: *const Buffer,
        op: OperationType,
        offset: u64,
        size: u64,
    ) err.Error!void {
        if (!self.recording) return err.Error.NotReady;
        if (src.handle == dst.handle or size == 0) return err.Error.InvalidArgument;
        const limit = @min(src.size, dst.size);
        if (offset > limit or size > limit - offset) return err.Error.InvalidArgument;

        const lane: Lane = if (self.transfer_pool != null) .transfer else .compute;
        const uses = [_]BufferUse{
            .{ .buffer = src.handle, .use = .{ .stage = .{ .transfer = true }, .access = .{ .transfer_read = true } } },
            .{ .buffer = dst.handle, .use = .{ .stage = .{ .transfer = true }, .access = .{ .transfer_write = true } } },
        };
        const cmd = try self.prepare(lane, &uses);
        const region = types.BufferCopy{ .src_offset = offset, .dst_offset = offset, .size = size };
        self.ctx.device_dispatch.vkCmdCopyBuffer.?(cmd, src.handle, dst.handle, 1, @ptrCast(&region));
        if (op == .download) try self.makeVisibleToHost(cmd, dst.handle);
    }

    /// Schedule a compute dispatch. `reads` and `writes` must name every buffer
    /// that the shader uses, or the coordinator cannot order the dispatch.
    /// Pass the pipeline and layout each time. Images are not supported.
    pub fn scheduleCompute(self: *Self, config: batch.DispatchConfig) err.Error!void {
        if (config.pipeline == null) return err.Error.InvalidArgument;
        const cmd = try self.beginCompute(&.{ config.reads, config.writes });

        // The barriers are there already.
        var plain = config;
        plain.reads = &.{};
        plain.writes = &.{};
        var recorder = batch.BatchRecorder.init(self.allocator, self.ctx, cmd);
        defer recorder.deinit();
        _ = try recorder.dispatch(plain);
    }

    /// Order what follows after everything scheduled so far that uses the same
    /// buffers, and return the compute command buffer to record it yourself.
    /// The command buffer is valid until the next call to the coordinator.
    pub fn beginCompute(self: *Self, accesses: []const []const batch.ResourceAccess) err.Error!types.CommandBuffer {
        if (!self.recording) return err.Error.NotReady;
        var uses: std.ArrayListUnmanaged(BufferUse) = .empty;
        defer uses.deinit(self.allocator);
        for (accesses) |list| {
            for (list) |entry| try addUse(self.allocator, &uses, entry);
        }
        return self.prepare(.compute, uses.items);
    }

    /// Say which queue used the buffer last, outside the coordinator. Its first
    /// use here then follows everything that was submitted to that queue before,
    /// and the buffer changes hands if it needs to.
    ///
    /// Returns InvalidArgument if the coordinator knows the buffer already (see
    /// `forget`), or does not use the transfer queue.
    pub fn declareOwner(self: *Self, buffer: *const Buffer, owner: Lane) err.Error!void {
        if (owner == .transfer and self.transfer_pool == null) return err.Error.InvalidArgument;
        const known = self.tracked.getOrPut(self.allocator, buffer.handle) catch return err.Error.OutOfHostMemory;
        if (known.found_existing) return err.Error.InvalidArgument;
        // Unknown work counts as a write of any kind.
        known.value_ptr.* = .{ .owner = owner, .state = .{ .write = .{
            .stage = .{ .all_commands = true },
            .access = .{ .memory_write = true },
        } } };
    }

    /// Give a buffer back to the compute queue, for use outside the
    /// coordinator once the frame has completed.
    pub fn reclaim(self: *Self, buffer: *const Buffer) err.Error!void {
        if (!self.recording) return err.Error.NotReady;
        _ = try self.prepare(.compute, &.{.{
            .buffer = buffer.handle,
            .use = .{ .stage = .{ .all_commands = true }, .access = .{ .memory_read = true, .memory_write = true } },
        }});
    }

    /// Forget a buffer. Call this before destroying it, as a new buffer may
    /// get the same handle.
    pub fn forget(self: *Self, buffer: *const Buffer) void {
        _ = self.tracked.remove(buffer.handle);
    }

    /// End the current frame and submit it
    pub fn endFrame(self: *Self) err.Error!void {
        if (!self.recording) return err.Error.NotReady;
        const frame = &self.frames[self.current_frame];
        if (self.timelines == null) {
            // The fence needs a submission even if the frame is empty.
            if (self.segment == null) try self.openSegment(.compute);
            try frame.fence.reset();
        }
        try self.closeSegment(if (self.timelines == null) frame.fence.handle else null);
        frame.in_flight = true;
        self.recording = false;
        self.current_frame = (self.current_frame + 1) % @as(u32, @intCast(self.frames.len));
    }

    /// Mark everything scheduled so far. With timeline semaphores this submits
    /// it; without, the marker completes together with the frame.
    pub fn mark(self: *Self) err.Error!Marker {
        if (self.timelines != null) try self.closeSegment(null);
        const values = if (self.timelines) |t| [2]u64{ t[0].current_value, t[1].current_value } else .{ 0, 0 };
        return .{ .frame = self.serial, .values = values };
    }

    /// Mark the compute commands recorded so far, without submitting them. Call
    /// it only while a frame is open.
    pub fn recordingMarker(self: *const Self) Marker {
        return .{ .frame = self.serial, .values = .{ self.pendingValue(.compute), 0 } };
    }

    /// Whether everything before the marker has been submitted
    pub fn isSubmitted(self: *const Self, marker: Marker) bool {
        if (self.timelines) |timelines| {
            for (timelines, marker.values) |timeline, value| if (timeline.current_value < value) return false;
            return true;
        }
        return !(self.recording and marker.frame == self.serial);
    }

    /// Wait until the device has passed the marker. Returns false on timeout,
    /// and NotReady if the marker's frame has to end first.
    pub fn waitFor(self: *Self, marker: Marker, timeout_ns: u64) err.Error!bool {
        if (self.timelines) |*timelines| {
            for (timelines, marker.values) |*timeline, value| {
                if (!try timeline.wait(value, timeout_ns)) return false;
            }
            return true;
        }
        if (self.recording and marker.frame == self.serial) return err.Error.NotReady;
        for (self.frames) |*frame| {
            // A later frame in the slot means that the marker's one is done.
            if (frame.serial == marker.frame and frame.in_flight) return frame.fence.wait(timeout_ns);
        }
        return true;
    }

    /// Wait for all submitted frames to complete
    pub fn waitAll(self: *Self) err.Error!void {
        for (self.frames) |*frame| try self.waitFrame(frame);
        // Segments of a frame that never ended.
        if (self.timelines) |*timelines| {
            for (timelines) |*timeline| _ = try timeline.wait(timeline.current_value, std.math.maxInt(u64));
        }
    }

    /// Wait for the frame that ended last
    pub fn waitCurrentFrame(self: *Self) err.Error!void {
        const count: u32 = @intCast(self.frames.len);
        try self.waitFrame(&self.frames[(self.current_frame + count - 1) % count]);
    }

    /// Get the number of frames that nobody has waited for yet
    pub fn framesInFlight(self: Self) u32 {
        var count: u32 = 0;
        for (self.frames) |frame| {
            if (frame.in_flight) count += 1;
        }
        return count;
    }

    /// Get the current frame index
    pub fn getCurrentFrame(self: Self) u32 {
        return self.current_frame;
    }

    /// Check if async transfer is being used
    pub fn hasAsyncTransfer(self: Self) bool {
        return self.transfer_pool != null;
    }

    fn waitFrame(self: *Self, frame: *FrameSync) err.Error!void {
        if (!frame.in_flight) return;
        if (self.timelines) |*timelines| {
            for (timelines, frame.values) |*timeline, value| _ = try timeline.wait(value, std.math.maxInt(u64));
        } else try frame.fence.waitForever();
        frame.in_flight = false;
    }

    // ============ Dependencies ============

    const BufferUse = struct { buffer: types.Buffer, use: access_state.Use };

    fn addUse(allocator: std.mem.Allocator, uses: *std.ArrayListUnmanaged(BufferUse), entry: batch.ResourceAccess) err.Error!void {
        const buffer = switch (entry.resource) {
            .buffer => |handle| handle,
            .image => return err.Error.InvalidArgument,
        };
        const use = access_state.Use{ .stage = entry.stage, .access = entry.access };
        for (uses.items) |*known| if (known.buffer == buffer) {
            known.use = known.use.merge(use);
            return;
        };
        uses.append(allocator, .{ .buffer = buffer, .use = use }) catch return err.Error.OutOfHostMemory;
    }

    /// Open a segment on `lane` and record what must come before these uses.
    fn prepare(self: *Self, lane: Lane, uses: []const BufferUse) err.Error!types.CommandBuffer {
        self.tracked.ensureUnusedCapacity(self.allocator, @intCast(uses.len)) catch return err.Error.OutOfHostMemory;
        for (uses) |entry| {
            const known = self.tracked.getOrPutAssumeCapacity(entry.buffer);
            if (!known.found_existing) known.value_ptr.* = .{ .owner = lane };
            if (known.value_ptr.owner != lane) try self.release(entry.buffer, known.value_ptr);
        }
        try self.openSegment(lane);
        const segment = &self.segment.?;
        const pipelineBarrier = self.ctx.device_dispatch.vkCmdPipelineBarrier.?;
        var dependency = access_state.Dependency{};
        for (uses) |entry| {
            const buffer = self.tracked.getPtr(entry.buffer).?;
            if (buffer.owner == lane) {
                const step = buffer.state.next(entry.use);
                buffer.state = step.state;
                dependency = dependency.merge(step.dependency);
            } else {
                segment.wait_value = @max(segment.wait_value, buffer.last_value);
                // After all commands, so that it follows the semaphore. Before
                // all, as later reads in other stages get no barrier.
                self.recordOwnership(segment.cmd, entry.buffer, buffer.owner, lane, .{
                    .src = .{ .stage = .{ .all_commands = true }, .access = .{} },
                    .dst = .{ .stage = .{ .all_commands = true }, .access = .{ .memory_read = true, .memory_write = true } },
                });
                buffer.* = .{ .owner = lane, .state = (access_state.AccessState{}).next(entry.use).state };
            }
            buffer.last_value = self.pendingValue(lane);
        }
        _ = dependency.record(pipelineBarrier, segment.cmd);
        return segment.cmd;
    }

    /// Record the owner's half of an ownership transfer.
    fn release(self: *Self, handle: types.Buffer, buffer: *Tracked) err.Error!void {
        try self.openSegment(buffer.owner);
        const to: Lane = if (buffer.owner == .compute) .transfer else .compute;
        const everything = access_state.Use{ .stage = .{ .bottom_of_pipe = true }, .access = .{ .memory_write = true } };
        var step = buffer.state.next(everything);
        step.dependency.dst.access = .{};
        self.recordOwnership(self.segment.?.cmd, handle, buffer.owner, to, step.dependency);
        buffer.last_value = self.pendingValue(buffer.owner);
    }

    fn recordOwnership(self: *Self, cmd: types.CommandBuffer, handle: types.Buffer, from: Lane, to: Lane, dependency: access_state.Dependency) void {
        const barrier = types.BufferMemoryBarrier{
            .src_access_mask = dependency.src.access,
            .dst_access_mask = dependency.dst.access,
            .src_queue_family_index = self.family(from),
            .dst_queue_family_index = self.family(to),
            .buffer = handle,
            .offset = 0,
            .size = types.WHOLE_SIZE,
        };
        self.ctx.device_dispatch.vkCmdPipelineBarrier.?(cmd, dependency.src.stage, dependency.dst.stage, .{}, 0, null, 1, @ptrCast(&barrier), 0, null);
    }

    fn makeVisibleToHost(self: *Self, cmd: types.CommandBuffer, handle: types.Buffer) err.Error!void {
        const buffer = self.tracked.getPtr(handle).?;
        const step = buffer.state.next(.{ .stage = .{ .host = true }, .access = .{ .host_read = true } });
        buffer.state = step.state;
        _ = step.dependency.record(self.ctx.device_dispatch.vkCmdPipelineBarrier.?, cmd);
    }

    // ============ Segments ============

    fn family(self: *const Self, lane: Lane) u32 {
        return if (lane == .compute) self.ctx.compute_queue_family else self.ctx.transfer_queue_family.?;
    }

    /// The timeline value that the open segment of `lane` will signal.
    fn pendingValue(self: *const Self, lane: Lane) u64 {
        const timelines = self.timelines orelse return 0;
        return timelines[@intFromEnum(lane)].current_value + 1;
    }

    fn openSegment(self: *Self, lane: Lane) err.Error!void {
        if (self.segment) |segment| {
            if (segment.lane == lane) return;
            try self.closeSegment(null);
        }
        const buffers = &self.frames[self.current_frame].lanes[@intFromEnum(lane)];
        if (buffers.used == buffers.buffers.items.len) {
            const pool = if (lane == .compute) self.ctx.command_pool else self.transfer_pool.?;
            buffers.buffers.ensureUnusedCapacity(self.allocator, 1) catch return err.Error.OutOfHostMemory;
            buffers.buffers.appendAssumeCapacity(try .init(self.ctx, pool));
        }
        const cmd = try buffers.buffers.items[buffers.used].beginOneTime();
        buffers.used += 1;
        self.segment = .{ .lane = lane, .cmd = cmd.buffer };
    }

    /// End and submit the open segment, if there is one.
    fn closeSegment(self: *Self, fence: ?types.Fence) err.Error!void {
        const segment = self.segment orelse return;
        self.segment = null;
        const lane = @intFromEnum(segment.lane);
        const frame = &self.frames[self.current_frame];
        _ = try frame.lanes[lane].buffers.items[frame.lanes[lane].used - 1].end();

        const value = self.pendingValue(segment.lane);
        const wait_stage = types.PipelineStageFlags{ .all_commands = true };
        const has_wait = segment.wait_value > 0;
        var timeline_info = types.TimelineSemaphoreSubmitInfo{
            .wait_semaphore_value_count = @intFromBool(has_wait),
            .p_wait_semaphore_values = @ptrCast(&segment.wait_value),
            .signal_semaphore_value_count = 1,
            .p_signal_semaphore_values = @ptrCast(&value),
        };
        var submit_info = types.SubmitInfo{ .command_buffer_count = 1, .p_command_buffers = @ptrCast(&segment.cmd) };
        if (self.timelines) |*timelines| {
            submit_info.p_next = &timeline_info;
            submit_info.wait_semaphore_count = @intFromBool(has_wait);
            submit_info.p_wait_semaphores = @ptrCast(&timelines[1 - lane].handle);
            submit_info.p_wait_dst_stage_mask = @ptrCast(&wait_stage);
            submit_info.signal_semaphore_count = 1;
            submit_info.p_signal_semaphores = @ptrCast(&timelines[lane].handle);
        }
        const queue = if (segment.lane == .compute) self.ctx.compute_queue else self.ctx.transfer_queue.?;
        const result = self.ctx.device_dispatch.vkQueueSubmit.?(queue, 1, @ptrCast(&submit_info), fence);
        if (result != .success) return err.fromVkResult(result);
        // Only now, as nobody may wait for a value that never comes.
        if (self.timelines) |*timelines| timelines[lane].current_value = value;
        frame.values[lane] = value;
    }
};

fn createPool(ctx: *Context, queue_family: u32) err.Error!types.CommandPool {
    const create_info = types.CommandPoolCreateInfo{
        .flags = .{ .reset_command_buffer = true },
        .queue_family_index = queue_family,
    };
    var pool: types.CommandPool = undefined;
    const result = ctx.device_dispatch.vkCreateCommandPool.?(ctx.device, &create_info, null, &pool);
    if (result != .success) return err.fromVkResult(result);
    return pool;
}

/// Simple double-buffer helper for streaming compute
pub const StreamBuffer = struct {
    buffers: [2]Buffer,
    current: u32 = 0,

    const Self = @This();

    /// Get the buffer for reading (previous frame's output)
    pub fn readBuffer(self: *Self) *Buffer {
        return &self.buffers[1 - self.current];
    }

    /// Get the buffer for writing (current frame's output)
    pub fn writeBuffer(self: *Self) *Buffer {
        return &self.buffers[self.current];
    }

    /// Swap buffers
    pub fn swap(self: *Self) void {
        self.current = 1 - self.current;
    }
};

// =============================================================================
// Tests
// =============================================================================

test {
    _ = @import("async_compute_test.zig");
}

test "CoordinatorOptions defaults" {
    const options = CoordinatorOptions{};
    try std.testing.expectEqual(@as(u32, 2), options.frame_count);
    try std.testing.expect(options.use_timeline_semaphores);
}

test "StreamBuffer swap" {
    var stream = StreamBuffer{ .buffers = undefined };
    const first = stream.writeBuffer();
    stream.swap();
    try std.testing.expectEqual(first, stream.readBuffer());
    try std.testing.expect(stream.writeBuffer() != first);
    stream.swap();
    try std.testing.expectEqual(first, stream.writeBuffer());
}
