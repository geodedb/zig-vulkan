// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Batch Command Recording
//!
//! Multi-dispatch recording helpers with automatic barriers and resource tracking.
//! Simplifies recording multiple compute dispatches with proper synchronization.
//!
//! Features:
//! - Fluent API for batch recording
//! - Automatic barrier insertion between commands that share a resource
//! - Indirect dispatch support
//! - Command buffer reuse
//!
//! The recorder knows only what it recorded itself. Work of earlier
//! submissions, and host reads after the last command, need explicit barriers
//! or a fence; see `BatchRecorder.barrier`.
//!
//! ```zig
//! var recorder = BatchRecorder.init(allocator, &ctx, cmd.getHandle());
//! defer recorder.deinit();
//! _ = try recorder.fillBuffer(buffer.handle, 0, WHOLE_SIZE, 0);
//! _ = try recorder.dispatch(.{
//!     .pipeline = pipeline.handle,
//!     .layout = pipeline.layout,
//!     .descriptor_sets = &.{set},
//!     .workgroups = .{ 16, 1, 1 },
//!     .writes = &.{.write(buffer.handle)},
//! });
//! ```

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("../compute/context.zig").Context;
const access_state = @import("../compute/access_state.zig");
const LabelText = @import("../util/debug_labels.zig").LabelText;

/// Resource access tracking for automatic barriers
///
/// An image is synchronized like a buffer. Its layout must not change; record
/// layout transitions yourself.
pub const ResourceAccess = struct {
    resource: Resource,
    stage: types.PipelineStageFlags = .{ .compute_shader = true },
    access: types.AccessFlags,

    pub const Resource = union(enum) {
        buffer: types.Buffer,
        image: types.Image,
    };

    /// A compute shader reads the storage buffer
    pub fn read(buffer: types.Buffer) ResourceAccess {
        return .{ .resource = .{ .buffer = buffer }, .access = .{ .shader_read = true } };
    }

    /// A compute shader writes the storage buffer, and perhaps reads it
    pub fn write(buffer: types.Buffer) ResourceAccess {
        return .{ .resource = .{ .buffer = buffer }, .access = .{ .shader_read = true, .shader_write = true } };
    }

    fn transfer(buffer: types.Buffer, access: types.AccessFlags) ResourceAccess {
        return .{ .resource = .{ .buffer = buffer }, .stage = .{ .transfer = true }, .access = access };
    }

    fn use(self: ResourceAccess) access_state.Use {
        return .{ .stage = self.stage, .access = self.access };
    }
};

/// Dispatch command configuration
pub const DispatchConfig = struct {
    /// Pipeline to bind (null to use current)
    pipeline: ?types.Pipeline = null,

    /// Pipeline layout (null to use current)
    layout: ?types.PipelineLayout = null,

    /// Descriptor sets to bind
    descriptor_sets: []const types.DescriptorSet = &.{},
    first_set: u32 = 0,

    /// Dynamic offsets for dynamic buffers
    dynamic_offsets: []const u32 = &.{},

    /// Push constant data
    push_constants: ?[]const u8 = null,
    push_offset: u32 = 0,

    /// Dispatch dimensions
    workgroups: [3]u32 = .{ 1, 1, 1 },

    /// Resources accessed (for automatic barriers)
    reads: []const ResourceAccess = &.{},
    writes: []const ResourceAccess = &.{},

    /// Optional label for debugging
    label: ?[]const u8 = null,
};

/// Indirect dispatch configuration
pub const IndirectDispatchConfig = struct {
    pipeline: ?types.Pipeline = null,
    layout: ?types.PipelineLayout = null,
    descriptor_sets: []const types.DescriptorSet = &.{},
    first_set: u32 = 0,
    dynamic_offsets: []const u32 = &.{},
    push_constants: ?[]const u8 = null,
    push_offset: u32 = 0,

    /// Indirect buffer containing a `DispatchIndirectCommand`. The recorder
    /// tracks this read; do not list it in `reads`.
    indirect_buffer: types.Buffer,
    /// Must be a multiple of 4
    indirect_offset: u64 = 0,

    reads: []const ResourceAccess = &.{},
    writes: []const ResourceAccess = &.{},
    label: ?[]const u8 = null,

    fn bindings(self: IndirectDispatchConfig) DispatchConfig {
        return .{
            .pipeline = self.pipeline,
            .layout = self.layout,
            .descriptor_sets = self.descriptor_sets,
            .first_set = self.first_set,
            .dynamic_offsets = self.dynamic_offsets,
            .push_constants = self.push_constants,
            .push_offset = self.push_offset,
        };
    }
};

/// Batch command recorder for compute dispatches
///
/// A function that returns an error has recorded nothing.
pub const BatchRecorder = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,
    cmd: types.CommandBuffer,

    /// State tracking
    current_pipeline: ?types.Pipeline = null,
    current_layout: ?types.PipelineLayout = null,

    /// Resource state tracking for barriers
    resource_states: std.AutoHashMapUnmanaged(ResourceAccess.Resource, access_state.AccessState),

    /// Statistics
    dispatch_count: u32 = 0,
    barrier_count: u32 = 0,

    /// Debug mode
    insert_labels: bool = false,

    /// Vulkan's limit for one vkCmdUpdateBuffer
    const max_update_size = 65536;

    /// `cmd` must be in the recording state.
    pub fn init(allocator: std.mem.Allocator, ctx: *Context, cmd: types.CommandBuffer) Self {
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .cmd = cmd,
            .resource_states = .empty,
        };
    }

    pub fn deinit(self: *Self) void {
        self.resource_states.deinit(self.allocator);
        self.* = undefined;
    }

    /// Enable debug labels for profiling tools
    pub fn enableLabels(self: *Self) *Self {
        self.insert_labels = true;
        return self;
    }

    /// Record a compute dispatch
    pub fn dispatch(self: *Self, config: DispatchConfig) err.Error!*Self {
        try self.validateBindings(config);
        try self.synchronize(&.{ config.reads, config.writes });
        self.beginLabel(config.label, .{ 0.2, 0.6, 0.8, 1.0 });
        self.bind(config);
        self.recordDispatch(config.workgroups);
        self.endLabel(config.label);
        return self;
    }

    /// Record an indirect dispatch
    pub fn dispatchIndirect(self: *Self, config: IndirectDispatchConfig) err.Error!*Self {
        if (config.indirect_offset % 4 != 0) return err.Error.InvalidArgument;
        try self.validateBindings(config.bindings());
        const parameters = ResourceAccess{
            .resource = .{ .buffer = config.indirect_buffer },
            .stage = .{ .draw_indirect = true },
            .access = .{ .indirect_command_read = true },
        };
        try self.synchronize(&.{ config.reads, config.writes, &.{parameters} });
        self.beginLabel(config.label, .{ 0.8, 0.6, 0.2, 1.0 });
        self.bind(config.bindings());
        self.ctx.device_dispatch.vkCmdDispatchIndirect.?(self.cmd, config.indirect_buffer, config.indirect_offset);
        self.dispatch_count += 1;
        self.endLabel(config.label);
        return self;
    }

    /// Record the same dispatch `count` times, with barriers between them if
    /// it writes anything
    pub fn dispatchMultiple(self: *Self, config: DispatchConfig, count: u32) err.Error!*Self {
        if (count == 0) return self;
        try self.validateBindings(config);
        try self.synchronize(&.{ config.reads, config.writes });
        self.beginLabel(config.label, .{ 0.2, 0.6, 0.8, 1.0 });
        self.bind(config);
        self.recordDispatch(config.workgroups);
        for (1..count) |_| {
            // Cannot fail: the first round made room for every resource.
            self.synchronize(&.{ config.reads, config.writes }) catch unreachable;
            self.recordDispatch(config.workgroups);
        }
        self.endLabel(config.label);
        return self;
    }

    /// Insert explicit memory barrier
    pub fn barrier(self: *Self, src_stage: types.PipelineStageFlags, dst_stage: types.PipelineStageFlags, src_access: types.AccessFlags, dst_access: types.AccessFlags) *Self {
        const memory_barrier = types.MemoryBarrier{
            .src_access_mask = src_access,
            .dst_access_mask = dst_access,
        };
        self.ctx.device_dispatch.vkCmdPipelineBarrier.?(self.cmd, src_stage, dst_stage, .{}, 1, @ptrCast(&memory_barrier), 0, null, 0, null);
        self.barrier_count += 1;
        return self;
    }

    /// Insert compute-to-compute barrier (common case)
    pub fn computeBarrier(self: *Self) *Self {
        return self.barrier(
            .{ .compute_shader = true },
            .{ .compute_shader = true },
            .{ .shader_write = true },
            .{ .shader_read = true, .shader_write = true },
        );
    }

    /// Insert buffer barrier
    pub fn bufferBarrier(
        self: *Self,
        buffer: types.Buffer,
        offset: u64,
        size: u64,
        src_stage: types.PipelineStageFlags,
        dst_stage: types.PipelineStageFlags,
        src_access: types.AccessFlags,
        dst_access: types.AccessFlags,
    ) *Self {
        const buffer_barrier = types.BufferMemoryBarrier{
            .src_access_mask = src_access,
            .dst_access_mask = dst_access,
            .buffer = buffer,
            .offset = offset,
            .size = size,
        };
        self.ctx.device_dispatch.vkCmdPipelineBarrier.?(self.cmd, src_stage, dst_stage, .{}, 0, null, 1, @ptrCast(&buffer_barrier), 0, null);
        self.barrier_count += 1;
        return self;
    }

    /// Fill buffer with value. `offset` and `size` must be multiples of 4;
    /// `size` may also be WHOLE_SIZE.
    pub fn fillBuffer(self: *Self, buffer: types.Buffer, offset: u64, size: u64, value: u32) err.Error!*Self {
        if (offset % 4 != 0 or size == 0) return err.Error.InvalidArgument;
        if (size != types.WHOLE_SIZE and size % 4 != 0) return err.Error.InvalidArgument;
        try self.synchronize(&.{&.{.transfer(buffer, .{ .transfer_write = true })}});
        self.ctx.device_dispatch.vkCmdFillBuffer.?(self.cmd, buffer, offset, size, value);
        return self;
    }

    /// Copy buffer. Within one buffer the two regions must not overlap.
    pub fn copyBuffer(
        self: *Self,
        src: types.Buffer,
        dst: types.Buffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) err.Error!*Self {
        if (size == 0) return err.Error.InvalidArgument;
        if (src == dst and src_offset < dst_offset +| size and dst_offset < src_offset +| size) return err.Error.InvalidArgument;
        try self.synchronize(&.{&.{
            .transfer(src, .{ .transfer_read = true }),
            .transfer(dst, .{ .transfer_write = true }),
        }});
        const region = types.BufferCopy{ .src_offset = src_offset, .dst_offset = dst_offset, .size = size };
        self.ctx.device_dispatch.vkCmdCopyBuffer.?(self.cmd, src, dst, 1, @ptrCast(&region));
        return self;
    }

    /// Write `data`, which ends up in the command buffer, so keep it small.
    /// `offset` and the length must be multiples of 4.
    pub fn updateBuffer(self: *Self, buffer: types.Buffer, offset: u64, data: []const u8) err.Error!*Self {
        if (offset % 4 != 0 or data.len % 4 != 0 or data.len == 0) return err.Error.InvalidArgument;
        try self.synchronize(&.{&.{.transfer(buffer, .{ .transfer_write = true })}});
        var done: usize = 0;
        while (done < data.len) {
            const chunk = data[done..@min(data.len, done + max_update_size)];
            self.ctx.device_dispatch.vkCmdUpdateBuffer.?(self.cmd, buffer, offset + done, chunk.len, chunk.ptr);
            done += chunk.len;
        }
        return self;
    }

    /// Get recording statistics
    pub fn getStats(self: Self) struct {
        dispatch_count: u32,
        barrier_count: u32,
        tracked_resources: usize,
    } {
        return .{
            .dispatch_count = self.dispatch_count,
            .barrier_count = self.barrier_count,
            .tracked_resources = self.resource_states.count(),
        };
    }

    fn validateBindings(self: *const Self, config: DispatchConfig) err.Error!void {
        if (config.pipeline == null and self.current_pipeline == null) return err.Error.InvalidArgument;
        const needs_layout = config.descriptor_sets.len > 0 or config.push_constants != null;
        if (needs_layout and config.layout == null and self.current_layout == null) return err.Error.InvalidArgument;
        if (config.push_constants) |data| {
            if (data.len == 0 or data.len % 4 != 0 or config.push_offset % 4 != 0) return err.Error.InvalidArgument;
        }
    }

    fn bind(self: *Self, config: DispatchConfig) void {
        const table = self.ctx.device_dispatch;
        if (config.pipeline) |pipeline| {
            if (pipeline != self.current_pipeline) {
                table.vkCmdBindPipeline.?(self.cmd, .compute, pipeline);
                self.current_pipeline = pipeline;
            }
        }
        if (config.layout) |layout| self.current_layout = layout;
        if (config.descriptor_sets.len > 0) table.vkCmdBindDescriptorSets.?(
            self.cmd,
            .compute,
            self.current_layout.?,
            config.first_set,
            @intCast(config.descriptor_sets.len),
            config.descriptor_sets.ptr,
            @intCast(config.dynamic_offsets.len),
            if (config.dynamic_offsets.len > 0) config.dynamic_offsets.ptr else null,
        );
        if (config.push_constants) |data| table.vkCmdPushConstants.?(
            self.cmd,
            self.current_layout.?,
            .{ .compute = true },
            config.push_offset,
            @intCast(data.len),
            data.ptr,
        );
    }

    fn recordDispatch(self: *Self, workgroups: [3]u32) void {
        self.ctx.device_dispatch.vkCmdDispatch.?(self.cmd, workgroups[0], workgroups[1], workgroups[2]);
        self.dispatch_count += 1;
    }

    /// Record at most one barrier before a command with all of these accesses.
    fn synchronize(self: *Self, lists: []const []const ResourceAccess) err.Error!void {
        var total: u32 = 0;
        for (lists) |list| total += @intCast(list.len);
        // Take the memory first, so that a failure leaves no half-done state.
        self.resource_states.ensureUnusedCapacity(self.allocator, total) catch return err.Error.OutOfHostMemory;

        var dependency = access_state.Dependency{};
        for (lists, 0..) |list, l| {
            for (list, 0..) |entry, i| {
                if (isListedBefore(lists, l, i)) continue;
                const known = self.resource_states.getOrPutAssumeCapacity(entry.resource);
                if (!known.found_existing) known.value_ptr.* = .{};
                const step = known.value_ptr.next(combinedUse(lists, entry));
                known.value_ptr.* = step.state;
                dependency = dependency.merge(step.dependency);
            }
        }
        if (dependency.record(self.ctx.device_dispatch.vkCmdPipelineBarrier.?, self.cmd)) self.barrier_count += 1;
    }

    fn beginLabel(self: *Self, name: ?[]const u8, color: [4]f32) void {
        if (!self.insert_labels) return;
        const text = LabelText.init(name orelse return);
        self.ctx.beginDebugLabel(self.cmd, text.ptr(), color);
    }

    fn endLabel(self: *Self, name: ?[]const u8) void {
        if (self.insert_labels and name != null) self.ctx.endDebugLabel(self.cmd);
    }
};

/// Everything that one command does with the resource of `entry`. A command
/// that both reads and writes a resource must not wait for itself.
fn combinedUse(lists: []const []const ResourceAccess, entry: ResourceAccess) access_state.Use {
    var use = entry.use();
    for (lists) |list| {
        for (list) |other| {
            if (std.meta.eql(other.resource, entry.resource)) use = use.merge(other.use());
        }
    }
    return use;
}

fn isListedBefore(lists: []const []const ResourceAccess, list_index: usize, index: usize) bool {
    const wanted = lists[list_index][index].resource;
    for (lists[0 .. list_index + 1], 0..) |list, l| {
        const end = if (l == list_index) index else list.len;
        for (list[0..end]) |other| if (std.meta.eql(other.resource, wanted)) return true;
    }
    return false;
}

/// Reusable command buffer for batched recording
pub const ReusableCommandBuffer = struct {
    const Self = @This();

    ctx: *Context,
    /// Must have been created with `reset_command_buffer`, as the pool of a
    /// `Context` was.
    pool: types.CommandPool,
    buffer: types.CommandBuffer,
    recorded: bool = false,

    pub fn init(ctx: *Context, pool: types.CommandPool) err.Error!Self {
        const alloc_info = types.CommandBufferAllocateInfo{
            .command_pool = pool,
            .level = .primary,
            .command_buffer_count = 1,
        };
        var buffer: types.CommandBuffer = undefined;
        const result = ctx.device_dispatch.vkAllocateCommandBuffers.?(ctx.device, &alloc_info, @ptrCast(&buffer));
        if (result != .success) return err.fromVkResult(result);
        return .{ .ctx = ctx, .pool = pool, .buffer = buffer };
    }

    /// The buffer must not be in use by the device.
    pub fn deinit(self: *Self) void {
        self.ctx.device_dispatch.vkFreeCommandBuffers.?(self.ctx.device, self.pool, 1, @ptrCast(&self.buffer));
        self.* = undefined;
    }

    /// Begin recording commands that can be submitted many times, one
    /// submission after the other. Discards the previous recording, which the
    /// device must have finished.
    pub fn begin(self: *Self) err.Error!*Self {
        return self.beginWithFlags(.{});
    }

    /// Begin for one-time submit
    pub fn beginOneTime(self: *Self) err.Error!*Self {
        return self.beginWithFlags(.{ .one_time_submit = true });
    }

    fn beginWithFlags(self: *Self, flags: types.CommandBufferUsageFlags) err.Error!*Self {
        // Beginning twice without an end is invalid, a reset never is.
        const reset_result = self.ctx.device_dispatch.vkResetCommandBuffer.?(self.buffer, .{});
        if (reset_result != .success) return err.fromVkResult(reset_result);
        self.recorded = false;

        const result = self.ctx.device_dispatch.vkBeginCommandBuffer.?(self.buffer, &.{ .flags = flags });
        if (result != .success) return err.fromVkResult(result);
        return self;
    }

    /// End recording
    pub fn end(self: *Self) err.Error!types.CommandBuffer {
        const result = self.ctx.device_dispatch.vkEndCommandBuffer.?(self.buffer);
        if (result != .success) return err.fromVkResult(result);
        self.recorded = true;
        return self.buffer;
    }

    /// Get the command buffer for recording
    pub fn getBuffer(self: Self) types.CommandBuffer {
        return self.buffer;
    }
};

test {
    _ = @import("batch_test.zig");
}
