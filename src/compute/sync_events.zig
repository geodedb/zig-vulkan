// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Named synchronization points on top of `AsyncCoordinator`, and VkEvent
//! wrappers.

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("context.zig").Context;
const async_compute = @import("async_compute.zig");
const AsyncCoordinator = async_compute.AsyncCoordinator;

/// Named synchronization point
pub const SyncPoint = struct {
    marker: async_compute.Marker,
    signaled: bool = false,
};

/// Lets the host wait by name for work that a coordinator submitted.
///
/// The device needs no such points: the coordinator orders its own work.
///
/// ```zig
/// var sync = SyncManager.init(allocator, &coordinator);
/// defer sync.deinit();
/// try coordinator.beginFrame();
/// try coordinator.scheduleTransfer(&gpu, &readback, .download);
/// try sync.signal("results");
/// try coordinator.endFrame();
/// try sync.wait("results");
/// ```
pub const SyncManager = struct {
    allocator: std.mem.Allocator,
    coordinator: *AsyncCoordinator,
    /// Owns its keys
    sync_points: std.StringHashMapUnmanaged(SyncPoint) = .empty,
    pending_waits: std.ArrayListUnmanaged(PendingWait) = .empty,

    const PendingWait = struct {
        marker: async_compute.Marker,
        callback: Callback,
        user_data: ?*anyopaque,
    };

    /// Receives the `user_data` that was registered with it, null included
    pub const Callback = *const fn (?*anyopaque) void;

    const Self = @This();

    /// Initialize the sync manager
    pub fn init(allocator: std.mem.Allocator, coordinator: *AsyncCoordinator) Self {
        return .{ .allocator = allocator, .coordinator = coordinator };
    }

    /// Deinitialize. Callbacks that are still pending never run.
    pub fn deinit(self: *Self) void {
        var keys = self.sync_points.keyIterator();
        while (keys.next()) |key| self.allocator.free(key.*);
        self.sync_points.deinit(self.allocator);
        self.pending_waits.deinit(self.allocator);
        self.* = undefined;
    }

    /// Set the named point to everything scheduled so far. A name can be used
    /// again and then means the newer point.
    pub fn signal(self: *Self, name: []const u8) !void {
        try self.sync_points.ensureUnusedCapacity(self.allocator, 1);
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);
        const point = SyncPoint{ .marker = try self.coordinator.mark() };
        const entry = self.sync_points.getOrPutAssumeCapacity(key);
        if (entry.found_existing) self.allocator.free(key);
        entry.value_ptr.* = point;
    }

    /// Wait until the device has reached a sync point. Returns NotReady if the
    /// frame has to end first (without timeline semaphores).
    pub fn wait(self: *Self, name: []const u8) !void {
        _ = try self.waitTimeout(name, std.math.maxInt(u64));
    }

    /// Like `wait`, but returns false when the time is over
    pub fn waitTimeout(self: *Self, name: []const u8, timeout_ns: u64) !bool {
        const point = self.sync_points.getPtr(name) orelse return error.SyncPointNotFound;
        if (!point.signaled) point.signaled = try self.coordinator.waitFor(point.marker, timeout_ns);
        return point.signaled;
    }

    /// Have `processPendingWaits` call back once the device has reached the
    /// point, as the name stands now
    pub fn waitAsync(self: *Self, name: []const u8, callback: Callback, user_data: ?*anyopaque) !void {
        const point = self.sync_points.get(name) orelse return error.SyncPointNotFound;
        try self.pending_waits.append(self.allocator, .{
            .marker = point.marker,
            .callback = callback,
            .user_data = user_data,
        });
    }

    /// Run the callbacks whose points the device has reached. Does not block.
    /// A callback may register new waits.
    pub fn processPendingWaits(self: *Self) err.Error!void {
        var i: usize = 0;
        while (i < self.pending_waits.items.len) {
            const pending = self.pending_waits.items[i];
            const reached = self.coordinator.waitFor(pending.marker, 0) catch |e| switch (e) {
                err.Error.NotReady => false,
                else => return e,
            };
            if (reached) {
                _ = self.pending_waits.orderedRemove(i);
                pending.callback(pending.user_data);
            } else i += 1;
        }
    }

    /// Forget a sync point
    pub fn remove(self: *Self, name: []const u8) void {
        const entry = self.sync_points.fetchRemove(name) orelse return;
        self.allocator.free(entry.key);
    }

    /// Check if a sync point exists and the device has reached it
    pub fn isSignaled(self: *Self, name: []const u8) bool {
        return self.waitTimeout(name, 0) catch false;
    }
};

/// GPU Event wrapper for fine-grained GPU-side synchronization
///
/// VkEvent allows efficient intra-queue synchronization where one command
/// signals an event and later commands wait on it without CPU round-trip.
///
/// ## Usage
///
/// ```zig
/// var event = try GpuEvent.init(&ctx, allocator, "my_event");
/// defer event.deinit();
///
/// // In command buffer:
/// event.cmdReset(cmd, .{ .compute_shader = true }); // Unless it is new
/// // ... compute commands ...
/// event.cmdSet(cmd, .{ .compute_shader = true });  // Signal after compute
/// // ... more compute commands ...
/// event.cmdWait(cmd, .{ .compute_shader = true }, .{ .compute_shader = true });
/// ```
pub const GpuEvent = struct {
    ctx: *Context,
    allocator: std.mem.Allocator,
    handle: types.Event,
    name: []const u8,
    is_device_only: bool = false,

    const Self = @This();

    /// Create a GPU event
    pub fn init(ctx: *Context, allocator: std.mem.Allocator, name: []const u8) !Self {
        return initWithFlags(ctx, allocator, name, .{});
    }

    /// Create a device-only GPU event (more efficient, but can't be queried from host)
    /// Needs a context for Vulkan 1.3.
    pub fn initDeviceOnly(ctx: *Context, allocator: std.mem.Allocator, name: []const u8) !Self {
        return initWithFlags(ctx, allocator, name, .{ .device_only = true });
    }

    /// Create a GPU event with custom flags
    pub fn initWithFlags(
        ctx: *Context,
        allocator: std.mem.Allocator,
        name: []const u8,
        flags: types.EventCreateFlags,
    ) !Self {
        // Device-only events came with synchronization2.
        if (flags.device_only and !ctx.supportsApiVersion(types.API_VERSION_1_3)) return err.Error.FeatureNotPresent;
        const create_info = types.EventCreateInfo{
            .flags = flags,
        };

        var event_handle: types.Event = undefined;
        const result = ctx.device_dispatch.vkCreateEvent.?(
            ctx.device,
            &create_info,
            null,
            &event_handle,
        );
        if (result != .success) return err.fromVkResult(result);

        return .{
            .ctx = ctx,
            .allocator = allocator,
            .handle = event_handle,
            .name = name,
            .is_device_only = flags.device_only,
        };
    }

    /// Destroy the event
    pub fn deinit(self: *Self) void {
        if (self.ctx.device_dispatch.vkDestroyEvent) |destroy| {
            destroy(self.ctx.device, self.handle, null);
        }
        self.* = undefined;
    }

    /// Set the event from the host (not available for device-only events)
    pub fn setHost(self: *Self) !void {
        if (self.is_device_only) return error.DeviceOnlyEvent;

        const result = self.ctx.device_dispatch.vkSetEvent.?(self.ctx.device, self.handle);
        if (result != .success) return err.fromVkResult(result);
    }

    /// Reset the event from the host (not available for device-only events)
    pub fn resetHost(self: *Self) !void {
        if (self.is_device_only) return error.DeviceOnlyEvent;

        const result = self.ctx.device_dispatch.vkResetEvent.?(self.ctx.device, self.handle);
        if (result != .success) return err.fromVkResult(result);
    }

    /// Query event status from host (not available for device-only events)
    pub fn getStatus(self: Self) !bool {
        if (self.is_device_only) return error.DeviceOnlyEvent;

        const result = self.ctx.device_dispatch.vkGetEventStatus.?(self.ctx.device, self.handle);
        return switch (result) {
            .event_set => true,
            .event_reset => false,
            else => err.fromVkResult(result),
        };
    }

    /// Record command to set (signal) the event in command buffer
    pub fn cmdSet(self: Self, cmd: types.CommandBuffer, stage_mask: types.PipelineStageFlags) void {
        if (self.ctx.device_dispatch.vkCmdSetEvent) |set_event| {
            set_event(cmd, self.handle, stage_mask);
        }
    }

    /// Record command to reset the event in command buffer
    pub fn cmdReset(self: Self, cmd: types.CommandBuffer, stage_mask: types.PipelineStageFlags) void {
        if (self.ctx.device_dispatch.vkCmdResetEvent) |reset_event| {
            reset_event(cmd, self.handle, stage_mask);
        }
    }

    /// Record command to wait on the event in command buffer
    pub fn cmdWait(
        self: Self,
        cmd: types.CommandBuffer,
        src_stage_mask: types.PipelineStageFlags,
        dst_stage_mask: types.PipelineStageFlags,
    ) void {
        self.cmdWaitWithBarrier(cmd, src_stage_mask, dst_stage_mask, null, null, null);
    }

    /// Record command to wait on the event with memory barriers
    pub fn cmdWaitWithBarrier(
        self: Self,
        cmd: types.CommandBuffer,
        src_stage_mask: types.PipelineStageFlags,
        dst_stage_mask: types.PipelineStageFlags,
        memory_barriers: ?[]const types.MemoryBarrier,
        buffer_barriers: ?[]const types.BufferMemoryBarrier,
        image_barriers: ?[]const types.ImageMemoryBarrier,
    ) void {
        if (self.ctx.device_dispatch.vkCmdWaitEvents) |wait_events| {
            wait_events(
                cmd,
                1,
                @ptrCast(&self.handle),
                src_stage_mask,
                dst_stage_mask,
                if (memory_barriers) |mb| @intCast(mb.len) else 0,
                if (memory_barriers) |mb| mb.ptr else null,
                if (buffer_barriers) |bb| @intCast(bb.len) else 0,
                if (buffer_barriers) |bb| bb.ptr else null,
                if (image_barriers) |ib| @intCast(ib.len) else 0,
                if (image_barriers) |ib| ib.ptr else null,
            );
        }
    }

    /// Get the raw Vulkan handle
    pub fn getHandle(self: Self) types.Event {
        return self.handle;
    }
};

/// Batch of GPU events for multi-event synchronization
pub const GpuEventBatch = struct {
    events: std.ArrayListUnmanaged(GpuEvent),
    allocator: std.mem.Allocator,

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator) Self {
        return .{
            .events = .empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        for (self.events.items) |*event| {
            event.deinit();
        }
        self.events.deinit(self.allocator);
    }

    /// Add an event to the batch, which then owns it. On an error the caller
    /// still does.
    pub fn add(self: *Self, event: GpuEvent) !void {
        try self.events.append(self.allocator, event);
    }

    /// Create and add a new event. The pointer is valid until the next event
    /// is added.
    pub fn createAndAdd(self: *Self, ctx: *Context, name: []const u8) !*GpuEvent {
        var event = try GpuEvent.init(ctx, self.allocator, name);
        errdefer event.deinit();
        try self.events.append(self.allocator, event);
        return &self.events.items[self.events.items.len - 1];
    }

    /// Set all events in command buffer
    pub fn cmdSetAll(self: Self, cmd: types.CommandBuffer, stage_mask: types.PipelineStageFlags) void {
        for (self.events.items) |event| {
            event.cmdSet(cmd, stage_mask);
        }
    }

    /// Wait on all events in command buffer
    /// Handles batches larger than 64 events by issuing multiple wait commands
    pub fn cmdWaitAll(
        self: Self,
        cmd: types.CommandBuffer,
        src_stage_mask: types.PipelineStageFlags,
        dst_stage_mask: types.PipelineStageFlags,
    ) void {
        if (self.events.items.len == 0) return;

        const wait_events = self.events.items[0].ctx.device_dispatch.vkCmdWaitEvents orelse return;

        // Process events in batches of 64 (Vulkan implementation limit on some drivers)
        const BATCH_SIZE = 64;
        var offset: usize = 0;

        while (offset < self.events.items.len) {
            var handles: [BATCH_SIZE]types.Event = undefined;
            const remaining = self.events.items.len - offset;
            const batch_count = @min(remaining, BATCH_SIZE);

            for (self.events.items[offset..][0..batch_count], 0..) |event, i| {
                handles[i] = event.handle;
            }

            wait_events(
                cmd,
                @intCast(batch_count),
                &handles,
                src_stage_mask,
                dst_stage_mask,
                0,
                null,
                0,
                null,
                0,
                null,
            );

            offset += batch_count;
        }
    }

    /// Get the number of events
    pub fn count(self: Self) usize {
        return self.events.items.len;
    }
};
