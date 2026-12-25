// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! A fake device that writes down commands and submissions, for this package's
//! own tests of code that records them. State is global: call `context` first
//! in each test. Every submission completes at once.

const std = @import("std");
const types = @import("../vk/types.zig");
const Context = @import("../compute/context.zig").Context;
const fake_driver = @import("fake_driver.zig");

pub const compute_family = 0;
pub const transfer_family = 1;
pub const async_compute_family = 2;
pub const compute_queue: types.Queue = @ptrFromInt(0x5000);
pub const transfer_queue: types.Queue = @ptrFromInt(0x5100);
pub const async_compute_queue: types.Queue = @ptrFromInt(0x5200);

pub const Barrier = struct {
    src_stage: types.PipelineStageFlags,
    dst_stage: types.PipelineStageFlags,
    src_access: types.AccessFlags = .{},
    dst_access: types.AccessFlags = .{},
    /// Set for a buffer barrier
    buffer: ?types.Buffer = null,
    /// Set for an image barrier
    image: ?types.Image = null,
    /// How many barriers the command has; the rest describes the first
    count: u32 = 1,
    src_family: u32 = types.QUEUE_FAMILY_IGNORED,
    dst_family: u32 = types.QUEUE_FAMILY_IGNORED,
};

pub const Command = union(enum) {
    begin: types.CommandBufferUsageFlags,
    end,
    reset,
    barrier: Barrier,
    bind_pipeline: types.Pipeline,
    bind_sets: u32,
    push_constants: u32,
    dispatch: [3]u32,
    dispatch_indirect: u64,
    copy: types.BufferCopy,
    fill: u32,
    update: struct { offset: u64, size: u64 },
    write_timestamp: u32,
    begin_query: u32,
    end_query: u32,
    begin_label: [32]u8,
    end_label,
};

pub const Entry = struct { cmd: types.CommandBuffer, command: Command };

pub const Submit = struct {
    queue: types.Queue,
    cmd: ?types.CommandBuffer,
    /// The first semaphore that it waits for, and where
    wait: ?types.Semaphore = null,
    wait_stage: types.PipelineStageFlags = .{},
    signal: ?types.Semaphore = null,
    /// Timeline values of the two
    wait_value: ?u64 = null,
    signal_value: ?u64 = null,
    fence: ?types.Fence = null,
};

pub const State = struct {
    entries: [256]Entry = undefined,
    entry_count: usize = 0,
    submits: [32]Submit = undefined,
    submit_count: usize = 0,
    submit_result: types.Result = .success,
    /// Creations beyond this count fail.
    objects_allowed: u32 = std.math.maxInt(u32),
    objects_created: u32 = 0,
    objects_live: i32 = 0,
    timelines: [8]u64 = @splat(0),
    /// What the queries return, query n at index n
    ticks: [64]u64 = @splat(0),
    next_handle: usize = 0x10000,
    idle_result: types.Result = .success,
    set_layout_flags: u32 = 0,
    /// The specialization data and entry point of the last pipeline
    specialization: Bytes = .{},
    specialization_entries: [64]types.SpecializationMapEntry = undefined,
    specialization_entry_count: usize = 0,
    entry_point: Bytes = .{},
    /// The last descriptor update template, and the data given with it
    template_entries: [8]types.DescriptorUpdateTemplateEntry = undefined,
    template_entry_count: usize = 0,
    template_buffers: [8]types.DescriptorBufferInfo = undefined,
    /// The queue family of each command pool, in the order of creation
    pools: [8]Pool = undefined,
    pool_count: usize = 0,
    /// Queues that somebody waited for
    idle_queues: [8]types.Queue = undefined,
    idle_queue_count: usize = 0,
    pushes: [8]Push = undefined,
    push_count: usize = 0,
    /// The size of the pipeline cache at the first and the second question
    cache_sizes: [2]usize = .{ 0, 0 },
};

pub const Pool = struct { handle: types.CommandPool, family: u32 };

pub const Bytes = struct {
    buffer: [512]u8 = undefined,
    len: usize = 0,

    pub fn slice(self: *const Bytes) []const u8 {
        return self.buffer[0..self.len];
    }

    fn set(self: *Bytes, bytes: []const u8) void {
        @memcpy(self.buffer[0..bytes.len], bytes);
        self.len = bytes.len;
    }
};

pub const Push = struct {
    binding: u32,
    descriptor_type: types.DescriptorType,
    buffer: ?types.DescriptorBufferInfo = null,
    image: ?types.DescriptorImageInfo = null,
};

/// The smallest module that passes the checks of this package
pub const spirv = [_]u32{ 0x07230203, 0x00010000, 0, 1, 0 };

pub var state: State = .{};

/// A context for this device. Reset the state.
pub fn context(allocator: std.mem.Allocator) Context {
    state = .{};
    fake_driver.reset(.{});
    var ctx = fake_driver.bufferContext(allocator, fake_driver.memoryProperties(&.{.{ .device_local = true, .host_visible = true, .host_coherent = true }}));
    inline for (@typeInfo(functions).@"struct".decls) |decl| {
        if (@hasField(@TypeOf(ctx.device_dispatch), decl.name)) {
            @field(ctx.device_dispatch, decl.name) = &@field(functions, decl.name);
        } else {
            @field(ctx.instance_dispatch, decl.name) = &@field(functions, decl.name);
        }
    }
    ctx.options = .{ .enable_debug_utils = true };
    ctx.api_version = types.API_VERSION_1_3;
    ctx.device_properties.api_version = types.API_VERSION_1_3;
    ctx.device_properties.limits.max_per_stage_descriptor_storage_buffers = 16;
    ctx.device_properties.limits.max_per_stage_descriptor_uniform_buffers = 16;
    ctx.device_properties.limits.max_per_stage_descriptor_storage_images = 16;
    ctx.compute_queue = compute_queue;
    ctx.compute_queue_family = compute_family;
    ctx.transfer_queue = null;
    ctx.transfer_queue_family = null;
    ctx.async_compute_queue_family = null;
    ctx.has_async_transfer = false;
    ctx.command_pool = @ptrFromInt(0x6000);
    ctx.timestamp_valid_bits = 64;
    ctx.timestamp_period = 2.0;
    return ctx;
}

/// Like `context`, with timeline semaphores and a transfer queue
pub fn asyncContext(allocator: std.mem.Allocator) Context {
    var ctx = context(allocator);
    ctx.options.features = .{ .timeline_semaphore = true, .dedicated_queues = true };
    ctx.transfer_queue = transfer_queue;
    ctx.transfer_queue_family = transfer_family;
    ctx.has_async_transfer = true;
    return ctx;
}

pub fn commandBuffer() types.CommandBuffer {
    return @ptrFromInt(0x7000);
}

pub fn commands() []const Entry {
    return state.entries[0..state.entry_count];
}

pub fn submits() []const Submit {
    return state.submits[0..state.submit_count];
}

/// The queue family that a command pool was created for
pub fn poolFamily(pool: types.CommandPool) ?u32 {
    for (state.pools[0..state.pool_count]) |known| if (known.handle == pool) return known.family;
    return null;
}

/// Forget the commands so far.
pub fn clearCommands() void {
    state.entry_count = 0;
}

pub fn count(tag: std.meta.Tag(Command)) usize {
    var total: usize = 0;
    for (commands()) |entry| total += @intFromBool(entry.command == tag);
    return total;
}

/// The n-th barrier, or null
pub fn barrier(n: usize) ?Barrier {
    var seen: usize = 0;
    for (commands()) |entry| {
        if (entry.command != .barrier) continue;
        if (seen == n) return entry.command.barrier;
        seen += 1;
    }
    return null;
}

/// Compare the kinds of the recorded commands.
pub fn expectCommands(expected: []const std.meta.Tag(Command)) !void {
    var actual: [state.entries.len]std.meta.Tag(Command) = undefined;
    for (commands(), actual[0..state.entry_count]) |entry, *tag| tag.* = entry.command;
    try std.testing.expectEqualSlices(std.meta.Tag(Command), expected, actual[0..state.entry_count]);
}

fn log(cmd: types.CommandBuffer, command: Command) void {
    state.entries[state.entry_count] = .{ .cmd = cmd, .command = command };
    state.entry_count += 1;
}

fn create(comptime T: type, out: *T) types.Result {
    if (state.objects_created >= state.objects_allowed) return .error_out_of_device_memory;
    state.objects_created += 1;
    state.objects_live += 1;
    state.next_handle += 0x10;
    out.* = @ptrFromInt(state.next_handle);
    return .success;
}

fn timeline(semaphore: types.Semaphore) *u64 {
    return &state.timelines[(@intFromPtr(semaphore) / 0x10) % state.timelines.len];
}

const functions = struct {
    pub fn vkGetPhysicalDeviceQueueFamilyProperties(_: types.PhysicalDevice, family_count: *u32, out: ?[*]types.QueueFamilyProperties) callconv(.c) void {
        const flags = [_]types.QueueFlags{ .{ .graphics = true, .compute = true, .transfer = true }, .{ .transfer = true }, .{ .compute = true, .transfer = true } };
        family_count.* = flags.len;
        const families = out orelse return;
        for (flags, families[0..flags.len]) |each, *family| {
            family.* = std.mem.zeroes(types.QueueFamilyProperties);
            family.queue_flags = each;
            family.queue_count = 1;
        }
    }
    pub fn vkGetDeviceQueue(_: types.Device, family: u32, _: u32, out: *types.Queue) callconv(.c) void {
        out.* = ([_]types.Queue{ compute_queue, transfer_queue, async_compute_queue })[family];
    }
    pub fn vkQueueWaitIdle(queue: types.Queue) callconv(.c) types.Result {
        if (state.idle_result != .success) return state.idle_result;
        state.idle_queues[state.idle_queue_count] = queue;
        state.idle_queue_count += 1;
        return .success;
    }
    pub fn vkCreateCommandPool(_: types.Device, info: *const types.CommandPoolCreateInfo, _: ?*const anyopaque, out: *types.CommandPool) callconv(.c) types.Result {
        const result = create(types.CommandPool, out);
        if (result != .success) return result;
        state.pools[state.pool_count] = .{ .handle = out.*, .family = info.queue_family_index };
        state.pool_count += 1;
        return .success;
    }
    pub fn vkDestroyCommandPool(_: types.Device, _: types.CommandPool, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkAllocateCommandBuffers(_: types.Device, _: *const types.CommandBufferAllocateInfo, out: [*]types.CommandBuffer) callconv(.c) types.Result {
        return create(types.CommandBuffer, &out[0]);
    }
    pub fn vkFreeCommandBuffers(_: types.Device, _: types.CommandPool, _: u32, _: [*]const types.CommandBuffer) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkBeginCommandBuffer(cmd: types.CommandBuffer, info: *const types.CommandBufferBeginInfo) callconv(.c) types.Result {
        log(cmd, .{ .begin = info.flags });
        return .success;
    }
    pub fn vkEndCommandBuffer(cmd: types.CommandBuffer) callconv(.c) types.Result {
        log(cmd, .end);
        return .success;
    }
    pub fn vkResetCommandBuffer(cmd: types.CommandBuffer, _: types.CommandBufferResetFlags) callconv(.c) types.Result {
        log(cmd, .reset);
        return .success;
    }
    pub fn vkCreateFence(_: types.Device, _: *const types.FenceCreateInfo, _: ?*const anyopaque, out: *types.Fence) callconv(.c) types.Result {
        return create(types.Fence, out);
    }
    pub fn vkDestroyFence(_: types.Device, _: types.Fence, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkWaitForFences(_: types.Device, _: u32, _: [*]const types.Fence, _: u32, _: u64) callconv(.c) types.Result {
        return .success;
    }
    pub fn vkResetFences(_: types.Device, _: u32, _: [*]const types.Fence) callconv(.c) types.Result {
        return .success;
    }
    pub fn vkCreateSemaphore(_: types.Device, _: *const types.SemaphoreCreateInfo, _: ?*const anyopaque, out: *types.Semaphore) callconv(.c) types.Result {
        return create(types.Semaphore, out);
    }
    pub fn vkDestroySemaphore(_: types.Device, _: types.Semaphore, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkWaitSemaphores(_: types.Device, info: *const types.SemaphoreWaitInfo, _: u64) callconv(.c) types.Result {
        return if (timeline(info.p_semaphores.?[0]).* >= info.p_values.?[0]) .success else .timeout;
    }
    pub fn vkCreateQueryPool(_: types.Device, _: *const types.QueryPoolCreateInfo, _: ?*const anyopaque, out: *types.QueryPool) callconv(.c) types.Result {
        return create(types.QueryPool, out);
    }
    pub fn vkDestroyQueryPool(_: types.Device, _: types.QueryPool, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkGetQueryPoolResults(_: types.Device, _: types.QueryPool, first: u32, query_count: u32, _: usize, data: *anyopaque, _: u64, _: types.QueryResultFlags) callconv(.c) types.Result {
        const out: [*]u64 = @ptrCast(@alignCast(data));
        @memcpy(out[0..query_count], state.ticks[first..][0..query_count]);
        return .success;
    }
    pub fn vkQueueSubmit(queue: types.Queue, submit_count: u32, infos: [*]const types.SubmitInfo, fence: ?types.Fence) callconv(.c) types.Result {
        if (state.submit_result != .success) return state.submit_result;
        var submit = Submit{ .queue = queue, .cmd = null, .fence = fence };
        if (submit_count > 0) {
            const info = infos[0];
            submit.cmd = info.p_command_buffers[0];
            const waits = info.wait_semaphore_count > 0;
            const signals = info.signal_semaphore_count > 0;
            if (waits) {
                submit.wait = info.p_wait_semaphores.?[0];
                submit.wait_stage = info.p_wait_dst_stage_mask.?[0];
            }
            if (signals) submit.signal = info.p_signal_semaphores.?[0];
            if (info.p_next) |next| {
                const values: *const types.TimelineSemaphoreSubmitInfo = @ptrCast(@alignCast(next));
                if (waits) submit.wait_value = values.p_wait_semaphore_values.?[0];
                if (signals) {
                    submit.signal_value = values.p_signal_semaphore_values.?[0];
                    timeline(submit.signal.?).* = submit.signal_value.?;
                }
            }
        }
        state.submits[state.submit_count] = submit;
        state.submit_count += 1;
        return .success;
    }

    pub fn vkCmdPipelineBarrier(cmd: types.CommandBuffer, src: types.PipelineStageFlags, dst: types.PipelineStageFlags, _: types.DependencyFlags, memory_count: u32, memory: ?[*]const types.MemoryBarrier, buffer_count: u32, buffers: ?[*]const types.BufferMemoryBarrier, image_count: u32, images: ?[*]const types.ImageMemoryBarrier) callconv(.c) void {
        var result = Barrier{ .src_stage = src, .dst_stage = dst, .count = memory_count + buffer_count + image_count };
        if (memory_count > 0) {
            result.src_access = memory.?[0].src_access_mask;
            result.dst_access = memory.?[0].dst_access_mask;
        } else if (buffer_count > 0) {
            result.src_access = buffers.?[0].src_access_mask;
            result.dst_access = buffers.?[0].dst_access_mask;
            result.buffer = buffers.?[0].buffer;
            result.src_family = buffers.?[0].src_queue_family_index;
            result.dst_family = buffers.?[0].dst_queue_family_index;
        } else if (image_count > 0) {
            result.src_access = images.?[0].src_access_mask;
            result.dst_access = images.?[0].dst_access_mask;
            result.image = images.?[0].image;
            result.src_family = images.?[0].src_queue_family_index;
            result.dst_family = images.?[0].dst_queue_family_index;
        }
        log(cmd, .{ .barrier = result });
    }
    pub fn vkCmdBindPipeline(cmd: types.CommandBuffer, _: types.PipelineBindPoint, pipeline: types.Pipeline) callconv(.c) void {
        log(cmd, .{ .bind_pipeline = pipeline });
    }
    pub fn vkCmdBindDescriptorSets(cmd: types.CommandBuffer, _: types.PipelineBindPoint, _: types.PipelineLayout, _: u32, set_count: u32, _: [*]const types.DescriptorSet, _: u32, _: ?[*]const u32) callconv(.c) void {
        log(cmd, .{ .bind_sets = set_count });
    }
    pub fn vkCmdPushConstants(cmd: types.CommandBuffer, _: types.PipelineLayout, _: types.ShaderStageFlags, _: u32, size: u32, _: *const anyopaque) callconv(.c) void {
        log(cmd, .{ .push_constants = size });
    }
    pub fn vkCmdDispatch(cmd: types.CommandBuffer, x: u32, y: u32, z: u32) callconv(.c) void {
        log(cmd, .{ .dispatch = .{ x, y, z } });
    }
    pub fn vkCmdDispatchIndirect(cmd: types.CommandBuffer, _: types.Buffer, offset: u64) callconv(.c) void {
        log(cmd, .{ .dispatch_indirect = offset });
    }
    pub fn vkCmdCopyBuffer(cmd: types.CommandBuffer, _: types.Buffer, _: types.Buffer, _: u32, regions: [*]const types.BufferCopy) callconv(.c) void {
        log(cmd, .{ .copy = regions[0] });
    }
    pub fn vkCmdFillBuffer(cmd: types.CommandBuffer, _: types.Buffer, _: u64, _: u64, value: u32) callconv(.c) void {
        log(cmd, .{ .fill = value });
    }
    pub fn vkCmdUpdateBuffer(cmd: types.CommandBuffer, _: types.Buffer, offset: u64, size: u64, _: *const anyopaque) callconv(.c) void {
        log(cmd, .{ .update = .{ .offset = offset, .size = size } });
    }
    pub fn vkCmdResetQueryPool(_: types.CommandBuffer, _: types.QueryPool, _: u32, _: u32) callconv(.c) void {}
    pub fn vkCmdWriteTimestamp(cmd: types.CommandBuffer, _: types.PipelineStageFlags, _: types.QueryPool, query: u32) callconv(.c) void {
        log(cmd, .{ .write_timestamp = query });
    }
    pub fn vkCmdBeginQuery(cmd: types.CommandBuffer, _: types.QueryPool, query: u32, _: types.QueryControlFlags) callconv(.c) void {
        log(cmd, .{ .begin_query = query });
    }
    pub fn vkCmdEndQuery(cmd: types.CommandBuffer, _: types.QueryPool, query: u32) callconv(.c) void {
        log(cmd, .{ .end_query = query });
    }
    pub fn vkCmdBeginDebugUtilsLabelEXT(cmd: types.CommandBuffer, info: *const types.DebugUtilsLabelEXT) callconv(.c) void {
        var text: [32]u8 = @splat(0);
        const name = std.mem.span(info.p_label_name.?);
        @memcpy(text[0..name.len], name);
        log(cmd, .{ .begin_label = text });
    }
    pub fn vkCmdEndDebugUtilsLabelEXT(cmd: types.CommandBuffer) callconv(.c) void {
        log(cmd, .end_label);
    }
    pub fn vkDeviceWaitIdle(_: types.Device) callconv(.c) types.Result {
        return state.idle_result;
    }
    pub fn vkCreateShaderModule(_: types.Device, _: *const types.ShaderModuleCreateInfo, _: ?*const anyopaque, out: *types.ShaderModule) callconv(.c) types.Result {
        return create(types.ShaderModule, out);
    }
    pub fn vkDestroyShaderModule(_: types.Device, _: types.ShaderModule, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkCreateDescriptorSetLayout(_: types.Device, info: *const types.DescriptorSetLayoutCreateInfo, _: ?*const anyopaque, out: *types.DescriptorSetLayout) callconv(.c) types.Result {
        state.set_layout_flags = info.flags;
        return create(types.DescriptorSetLayout, out);
    }
    pub fn vkDestroyDescriptorSetLayout(_: types.Device, _: types.DescriptorSetLayout, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkCreatePipelineLayout(_: types.Device, _: *const types.PipelineLayoutCreateInfo, _: ?*const anyopaque, out: *types.PipelineLayout) callconv(.c) types.Result {
        return create(types.PipelineLayout, out);
    }
    pub fn vkDestroyPipelineLayout(_: types.Device, _: types.PipelineLayout, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkCreateComputePipelines(_: types.Device, _: ?types.PipelineCache, _: u32, infos: [*]const types.ComputePipelineCreateInfo, _: ?*const anyopaque, out: [*]types.Pipeline) callconv(.c) types.Result {
        const stage = infos[0].stage;
        state.entry_point.set(std.mem.span(stage.p_name));
        if (stage.p_specialization_info) |pointer| {
            const info: *const types.SpecializationInfo = @ptrCast(@alignCast(pointer));
            const data: [*]const u8 = @ptrCast(info.p_data);
            state.specialization.set(data[0..info.data_size]);
            const entries: [*]const types.SpecializationMapEntry = @ptrCast(info.p_map_entries);
            @memcpy(state.specialization_entries[0..info.map_entry_count], entries[0..info.map_entry_count]);
            state.specialization_entry_count = info.map_entry_count;
        }
        return create(types.Pipeline, &out[0]);
    }
    pub fn vkDestroyPipeline(_: types.Device, _: types.Pipeline, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkCreatePipelineCache(_: types.Device, _: *const types.PipelineCacheCreateInfo, _: ?*const anyopaque, out: *types.PipelineCache) callconv(.c) types.Result {
        return create(types.PipelineCache, out);
    }
    pub fn vkDestroyPipelineCache(_: types.Device, _: types.PipelineCache, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    pub fn vkGetPipelineCacheData(_: types.Device, _: types.PipelineCache, size: *usize, data: ?*anyopaque) callconv(.c) types.Result {
        const out = data orelse {
            size.* = state.cache_sizes[0];
            return .success;
        };
        const available = state.cache_sizes[1];
        const given = size.*;
        size.* = @min(given, available);
        @memset(@as([*]u8, @ptrCast(out))[0..size.*], 0xAA);
        return if (available > given) .incomplete else .success;
    }
    pub fn vkCreateDescriptorUpdateTemplate(_: types.Device, info: *const types.DescriptorUpdateTemplateCreateInfo, _: ?*const anyopaque, out: *types.DescriptorUpdateTemplate) callconv(.c) types.Result {
        state.template_entry_count = info.descriptor_update_entry_count;
        @memcpy(state.template_entries[0..state.template_entry_count], info.p_descriptor_update_entries);
        return create(types.DescriptorUpdateTemplate, out);
    }
    pub fn vkDestroyDescriptorUpdateTemplate(_: types.Device, _: types.DescriptorUpdateTemplate, _: ?*const anyopaque) callconv(.c) void {
        state.objects_live -= 1;
    }
    /// Reads the data as a driver does.
    pub fn vkUpdateDescriptorSetWithTemplate(_: types.Device, _: types.DescriptorSet, _: types.DescriptorUpdateTemplate, data: *const anyopaque) callconv(.c) void {
        const bytes: [*]const u8 = @ptrCast(data);
        for (state.template_entries[0..state.template_entry_count], state.template_buffers[0..state.template_entry_count]) |entry, *buffer| {
            buffer.* = @as(*const types.DescriptorBufferInfo, @ptrCast(@alignCast(bytes + entry.offset))).*;
        }
    }
    pub fn vkCmdPushDescriptorSetKHR(_: types.CommandBuffer, _: types.PipelineBindPoint, _: types.PipelineLayout, _: u32, write_count: u32, writes: [*]const types.WriteDescriptorSet) callconv(.c) void {
        for (writes[0..write_count], state.pushes[0..write_count]) |write, *push| push.* = .{
            .binding = write.dst_binding,
            .descriptor_type = write.descriptor_type,
            .buffer = if (write.p_buffer_info) |info| info.* else null,
            .image = if (write.p_image_info) |info| info.* else null,
        };
        state.push_count = write_count;
    }
};
