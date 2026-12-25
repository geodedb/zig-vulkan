// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! A fake Vulkan driver behind `vkGetInstanceProcAddr`, for this package's own
//! tests of loading, enumeration and cleanup. It records what the code under
//! test creates and destroys. State is global: call `reset` first in each test.

const std = @import("std");
const types = @import("../vk/types.zig");
const loader = @import("../vk/loader.zig");
const Context = @import("../compute/context.zig").Context;

pub const State = struct {
    /// Lookups of this function return null, as if the driver lacked it.
    missing: ?[]const u8 = null,
    instance_extensions: []const []const u8 = &.{},
    device_extensions: []const []const u8 = &.{},
    device_count: u32 = 1,
    /// The version and the optional features of the devices
    api_version: u32 = 0,
    timeline_semaphore: bool = false,
    pipeline_statistics: bool = false,
    queue_families: []const types.QueueFlags = &.{.{ .compute = true }},
    map_result: types.Result = .success,
    allocate_result: types.Result = .success,
    bind_result: types.Result = .success,
    command_pool_result: types.Result = .success,

    instances_live: i32 = 0,
    instances_created: u32 = 0,
    devices_live: i32 = 0,
    devices_created: u32 = 0,
    memory_live: i32 = 0,
    memory_allocated: u32 = 0,
    /// The first blocks freed, by the order in which they were allocated.
    memory_freed: [16]u32 = undefined,
    memory_freed_count: usize = 0,
    /// Size of every live block; 0 marks a block that is free. Freeing such a
    /// block panics, as a double free of VkDeviceMemory.
    memory_sizes: [1024]u64 = @splat(0),
    /// Give a new block the handle of a freed one, as real drivers may.
    reuse_memory_handles: bool = false,
    /// What the device wrote to all of mapped memory. As on hardware without
    /// coherency, the host only sees it after an invalidate.
    device_byte: ?u8 = null,
    invalidated: ?types.MappedMemoryRange = null,
    flushed: ?types.MappedMemoryRange = null,
    /// The first byte of `flushed` at the time of the flush.
    flushed_byte: u8 = 0,
    buffers_live: i32 = 0,
    messengers_live: i32 = 0,
    messengers_created: u32 = 0,
    instance_flags: u32 = 0,
    enabled_instance_extensions: Names = .{},
    enabled_device_extensions: Names = .{},
    /// What the last device was created with
    enabled_timeline_semaphore: bool = false,
    enabled_pipeline_statistics: bool = false,
    created_families: [4]u32 = undefined,
    created_family_count: usize = 0,
};

/// Copies of extension names, which only live as long as the create call.
pub const Names = struct {
    text: [8][64]u8 = undefined,
    lengths: [8]usize = undefined,
    count: usize = 0,

    pub fn contains(self: *const Names, wanted: []const u8) bool {
        for (self.text[0..self.count], self.lengths[0..self.count]) |*text, len| {
            if (std.mem.eql(u8, text[0..len], wanted)) return true;
        }
        return false;
    }

    fn copy(count: u32, names: ?[*]const [*:0]const u8) Names {
        var self = Names{ .count = count };
        for (0..count) |i| {
            const name = std.mem.span(names.?[i]);
            @memcpy(self.text[i][0..name.len], name);
            self.lengths[i] = name.len;
        }
        return self;
    }
};

pub var state: State = .{};

pub fn reset(initial: State) void {
    state = initial;
}

pub fn baseLoader() loader.BaseLoader {
    return .{ .handle = fakeHandle(*anyopaque, 0x1000), .vkGetInstanceProcAddr = getInstanceProcAddr };
}

pub fn fakeHandle(comptime T: type, address: usize) T {
    return @ptrFromInt(address);
}

/// A context whose device dispatch table comes from the fake driver. Only the
/// fields that buffer and memory code reads are set.
pub fn bufferContext(allocator: std.mem.Allocator, properties: types.PhysicalDeviceMemoryProperties) Context {
    var ctx: Context = undefined;
    ctx.allocator = allocator;
    ctx.device = fakeHandle(types.Device, 0x4000);
    ctx.physical_device = fakeHandle(types.PhysicalDevice, 0x3000);
    ctx.instance_dispatch = .{};
    ctx.device_dispatch = memoryDispatch();
    ctx.device_dispatch.vkCreateBuffer = functions.vkCreateBuffer;
    ctx.device_dispatch.vkDestroyBuffer = functions.vkDestroyBuffer;
    ctx.device_dispatch.vkGetBufferMemoryRequirements = functions.vkGetBufferMemoryRequirements;
    ctx.device_dispatch.vkBindBufferMemory = functions.vkBindBufferMemory;
    ctx.device_dispatch.vkFlushMappedMemoryRanges = functions.vkFlushMappedMemoryRanges;
    ctx.device_dispatch.vkInvalidateMappedMemoryRanges = functions.vkInvalidateMappedMemoryRanges;
    ctx.memory_properties = properties;
    ctx.device_properties = std.mem.zeroes(types.PhysicalDeviceProperties);
    ctx.device_properties.limits.non_coherent_atom_size = 64;
    ctx.device_properties.limits.min_storage_buffer_offset_alignment = 16;
    ctx.device_properties.limits.min_uniform_buffer_offset_alignment = 16;
    ctx.gpu_allocator = .init(ctx.device, ctx.device_dispatch, properties, allocator);
    return ctx;
}

/// A device dispatch table with only the memory functions.
pub fn memoryDispatch() loader.DeviceDispatch {
    return .{
        .vkAllocateMemory = functions.vkAllocateMemory,
        .vkFreeMemory = functions.vkFreeMemory,
        .vkMapMemory = functions.vkMapMemory,
        .vkUnmapMemory = functions.vkUnmapMemory,
    };
}

/// The size of a live block, or 0 if it was freed.
pub fn memorySize(memory: types.DeviceMemory) u64 {
    return state.memory_sizes[memoryIndex(memory)];
}

fn memoryIndex(memory: types.DeviceMemory) usize {
    return (@intFromPtr(memory) - memory_base) / 0x100;
}

/// A device dispatch table with only the descriptor set layout functions.
pub fn descriptorDispatch() loader.DeviceDispatch {
    return .{
        .vkCreateDescriptorSetLayout = functions.vkCreateDescriptorSetLayout,
        .vkDestroyDescriptorSetLayout = functions.vkDestroyDescriptorSetLayout,
    };
}

pub fn memoryProperties(comptime flags: []const types.MemoryPropertyFlags) types.PhysicalDeviceMemoryProperties {
    var props = std.mem.zeroes(types.PhysicalDeviceMemoryProperties);
    props.memory_type_count = flags.len;
    for (flags, 0..) |flag, i| props.memory_types[i] = .{ .property_flags = flag, .heap_index = 0 };
    return props;
}

fn getInstanceProcAddr(_: ?types.Instance, name: [*:0]const u8) callconv(.c) ?loader.PfnVoidFunction {
    return lookup(std.mem.span(name));
}

fn lookup(name: []const u8) ?loader.PfnVoidFunction {
    if (state.missing) |missing| {
        if (std.mem.eql(u8, name, missing)) return null;
    }
    inline for (@typeInfo(functions).@"struct".decls) |decl| {
        if (std.mem.eql(u8, name, decl.name)) return @ptrCast(&@field(functions, decl.name));
    }
    return null;
}

fn listExtensions(names: []const []const u8, count: *u32, out: ?[*]types.ExtensionProperties) types.Result {
    if (out) |properties| {
        for (names, 0..) |name, i| {
            properties[i] = std.mem.zeroes(types.ExtensionProperties);
            @memcpy(properties[i].extension_name[0..name.len], name);
        }
    }
    count.* = @intCast(names.len);
    return .success;
}

const Chained = extern struct { s_type: types.StructureType, p_next: ?*anyopaque };

/// The timeline semaphore features in a `p_next` chain
fn findTimelineFeatures(chain: ?*const anyopaque) ?*types.PhysicalDeviceTimelineSemaphoreFeatures {
    var link = chain;
    while (link) |pointer| {
        const each: *const Chained = @ptrCast(@alignCast(pointer));
        if (each.s_type == .physical_device_timeline_semaphore_features) return @ptrCast(@alignCast(@constCast(pointer)));
        link = each.p_next;
    }
    return null;
}

const memory_base = 0x70000;

const functions = struct {
    pub fn vkCreateInstance(info: *const types.InstanceCreateInfo, _: ?*const anyopaque, out: *types.Instance) callconv(.c) types.Result {
        state.instance_flags = info.flags;
        state.enabled_instance_extensions = .copy(info.enabled_extension_count, info.pp_enabled_extension_names);
        state.instances_live += 1;
        state.instances_created += 1;
        out.* = fakeHandle(types.Instance, 0x2000);
        return .success;
    }
    pub fn vkDestroyInstance(_: types.Instance, _: ?*const anyopaque) callconv(.c) void {
        state.instances_live -= 1;
    }
    pub fn vkEnumerateInstanceExtensionProperties(_: ?[*:0]const u8, count: *u32, out: ?[*]types.ExtensionProperties) callconv(.c) types.Result {
        return listExtensions(state.instance_extensions, count, out);
    }
    pub fn vkEnumerateInstanceLayerProperties(count: *u32, _: ?[*]types.LayerProperties) callconv(.c) types.Result {
        count.* = 0;
        return .success;
    }
    pub fn vkEnumeratePhysicalDevices(_: types.Instance, count: *u32, out: ?[*]types.PhysicalDevice) callconv(.c) types.Result {
        count.* = state.device_count;
        if (out) |devices| {
            for (0..state.device_count) |i| devices[i] = fakeHandle(types.PhysicalDevice, 0x3000 + i * 0x100);
        }
        return .success;
    }
    pub fn vkGetPhysicalDeviceProperties(_: types.PhysicalDevice, out: *types.PhysicalDeviceProperties) callconv(.c) void {
        out.* = std.mem.zeroes(types.PhysicalDeviceProperties);
        out.api_version = state.api_version;
        out.device_type = .discrete_gpu;
        out.limits.max_per_stage_descriptor_storage_buffers = 16;
    }
    pub fn vkGetPhysicalDeviceFeatures(_: types.PhysicalDevice, out: *types.PhysicalDeviceFeatures) callconv(.c) void {
        out.* = .{ .pipeline_statistics_query = @intFromBool(state.pipeline_statistics) };
    }
    pub fn vkGetPhysicalDeviceFeatures2(_: types.PhysicalDevice, out: *types.PhysicalDeviceFeatures2) callconv(.c) void {
        if (findTimelineFeatures(out.p_next)) |timeline| timeline.timeline_semaphore = @intFromBool(state.timeline_semaphore);
    }
    pub fn vkGetPhysicalDeviceQueueFamilyProperties(_: types.PhysicalDevice, count: *u32, out: ?[*]types.QueueFamilyProperties) callconv(.c) void {
        count.* = @intCast(state.queue_families.len);
        const families = out orelse return;
        for (state.queue_families, families) |flags, *family| {
            family.* = std.mem.zeroes(types.QueueFamilyProperties);
            family.queue_flags = flags;
            family.queue_count = 1;
        }
    }
    pub fn vkGetPhysicalDeviceMemoryProperties(_: types.PhysicalDevice, out: *types.PhysicalDeviceMemoryProperties) callconv(.c) void {
        out.* = memoryProperties(&.{.{ .device_local = true, .host_visible = true, .host_coherent = true }});
    }
    pub fn vkEnumerateDeviceExtensionProperties(_: types.PhysicalDevice, _: ?[*:0]const u8, count: *u32, out: ?[*]types.ExtensionProperties) callconv(.c) types.Result {
        return listExtensions(state.device_extensions, count, out);
    }
    pub fn vkCreateDevice(_: types.PhysicalDevice, info: *const types.DeviceCreateInfo, _: ?*const anyopaque, out: *types.Device) callconv(.c) types.Result {
        state.enabled_device_extensions = .copy(info.enabled_extension_count, info.pp_enabled_extension_names);
        state.enabled_timeline_semaphore = if (findTimelineFeatures(info.p_next)) |timeline| timeline.timeline_semaphore != 0 else false;
        state.enabled_pipeline_statistics = if (info.p_enabled_features) |enabled| enabled.pipeline_statistics_query != 0 else false;
        state.created_family_count = info.queue_create_info_count;
        for (state.created_families[0..state.created_family_count], info.p_queue_create_infos) |*family, queue| family.* = queue.queue_family_index;
        state.devices_live += 1;
        state.devices_created += 1;
        out.* = fakeHandle(types.Device, 0x4000);
        return .success;
    }
    pub fn vkGetDeviceProcAddr(_: types.Device, name: [*:0]const u8) callconv(.c) ?loader.PfnVoidFunction {
        return lookup(std.mem.span(name));
    }

    pub fn vkDestroyDevice(_: types.Device, _: ?*const anyopaque) callconv(.c) void {
        state.devices_live -= 1;
    }
    pub fn vkGetDeviceQueue(_: types.Device, _: u32, _: u32, out: *types.Queue) callconv(.c) void {
        out.* = fakeHandle(types.Queue, 0x5000);
    }
    pub fn vkDeviceWaitIdle(_: types.Device) callconv(.c) types.Result {
        return .success;
    }
    pub fn vkCreateCommandPool(_: types.Device, _: *const types.CommandPoolCreateInfo, _: ?*const anyopaque, out: *types.CommandPool) callconv(.c) types.Result {
        out.* = fakeHandle(types.CommandPool, 0x6000);
        return state.command_pool_result;
    }
    pub fn vkDestroyCommandPool(_: types.Device, _: types.CommandPool, _: ?*const anyopaque) callconv(.c) void {}

    pub fn vkAllocateMemory(_: types.Device, info: *const types.MemoryAllocateInfo, _: ?*const anyopaque, out: *types.DeviceMemory) callconv(.c) types.Result {
        if (state.allocate_result != .success) return state.allocate_result;
        const index = if (state.reuse_memory_handles)
            std.mem.indexOfScalar(u64, &state.memory_sizes, 0).?
        else
            state.memory_allocated;
        state.memory_sizes[index] = info.allocation_size;
        out.* = fakeHandle(types.DeviceMemory, memory_base + index * 0x100);
        state.memory_live += 1;
        state.memory_allocated += 1;
        return .success;
    }
    pub fn vkFreeMemory(_: types.Device, memory: types.DeviceMemory, _: ?*const anyopaque) callconv(.c) void {
        const index = memoryIndex(memory);
        if (state.memory_sizes[index] == 0) @panic("double free of VkDeviceMemory");
        state.memory_sizes[index] = 0;
        if (state.memory_freed_count < state.memory_freed.len) state.memory_freed[state.memory_freed_count] = @intCast(index);
        state.memory_freed_count += 1;
        state.memory_live -= 1;
    }
    var mapping: [4096]u8 align(64) = undefined;
    pub fn vkMapMemory(_: types.Device, _: types.DeviceMemory, _: u64, _: u64, _: u32, out: *?*anyopaque) callconv(.c) types.Result {
        if (state.map_result == .success) out.* = &mapping;
        return state.map_result;
    }
    pub fn vkUnmapMemory(_: types.Device, _: types.DeviceMemory) callconv(.c) void {}

    pub fn vkFlushMappedMemoryRanges(_: types.Device, count: u32, ranges: [*]const types.MappedMemoryRange) callconv(.c) types.Result {
        std.debug.assert(count == 1);
        state.flushed = ranges[0];
        state.flushed_byte = mapping[@intCast(ranges[0].offset)];
        return .success;
    }
    pub fn vkInvalidateMappedMemoryRanges(_: types.Device, count: u32, ranges: [*]const types.MappedMemoryRange) callconv(.c) types.Result {
        std.debug.assert(count == 1);
        state.invalidated = ranges[0];
        const offset: usize = @intCast(ranges[0].offset);
        const end = if (ranges[0].size == types.WHOLE_SIZE) mapping.len else offset + @as(usize, @intCast(ranges[0].size));
        if (state.device_byte) |byte| @memset(mapping[offset..end], byte);
        return .success;
    }

    pub fn vkCreateBuffer(_: types.Device, _: *const types.BufferCreateInfo, _: ?*const anyopaque, out: *types.Buffer) callconv(.c) types.Result {
        out.* = fakeHandle(types.Buffer, 0x9000);
        state.buffers_live += 1;
        return .success;
    }
    pub fn vkDestroyBuffer(_: types.Device, _: types.Buffer, _: ?*const anyopaque) callconv(.c) void {
        state.buffers_live -= 1;
    }
    pub fn vkGetBufferMemoryRequirements(_: types.Device, _: types.Buffer, out: *types.MemoryRequirements) callconv(.c) void {
        out.* = .{ .size = 4096, .alignment = 16, .memory_type_bits = std.math.maxInt(u32) };
    }
    pub fn vkBindBufferMemory(_: types.Device, _: types.Buffer, _: types.DeviceMemory, _: u64) callconv(.c) types.Result {
        return state.bind_result;
    }

    pub fn vkCreateDebugUtilsMessengerEXT(_: types.Instance, _: *const types.DebugUtilsMessengerCreateInfoEXT, _: ?*const anyopaque, out: *types.DebugUtilsMessengerEXT) callconv(.c) types.Result {
        out.* = fakeHandle(types.DebugUtilsMessengerEXT, 0xa000);
        state.messengers_live += 1;
        state.messengers_created += 1;
        return .success;
    }
    pub fn vkDestroyDebugUtilsMessengerEXT(_: types.Instance, _: types.DebugUtilsMessengerEXT, _: ?*const anyopaque) callconv(.c) void {
        // A messenger must go before its instance.
        if (state.instances_live > 0) state.messengers_live -= 1;
    }

    pub fn vkCreateDescriptorSetLayout(_: types.Device, _: *const types.DescriptorSetLayoutCreateInfo, _: ?*const anyopaque, out: *types.DescriptorSetLayout) callconv(.c) types.Result {
        out.* = fakeHandle(types.DescriptorSetLayout, 0x8000);
        return .success;
    }
    pub fn vkDestroyDescriptorSetLayout(_: types.Device, _: types.DescriptorSetLayout, _: ?*const anyopaque) callconv(.c) void {}
};
