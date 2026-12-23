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
    /// Every block freed, by the order in which it was allocated.
    memory_freed: [16]u32 = undefined,
    memory_freed_count: usize = 0,
    buffers_live: i32 = 0,
    messengers_live: i32 = 0,
    messengers_created: u32 = 0,
    instance_flags: u32 = 0,
    enabled_instance_extensions: Names = .{},
    enabled_device_extensions: Names = .{},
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
    ctx.device_dispatch = memoryDispatch();
    ctx.device_dispatch.vkCreateBuffer = functions.vkCreateBuffer;
    ctx.device_dispatch.vkDestroyBuffer = functions.vkDestroyBuffer;
    ctx.device_dispatch.vkGetBufferMemoryRequirements = functions.vkGetBufferMemoryRequirements;
    ctx.device_dispatch.vkBindBufferMemory = functions.vkBindBufferMemory;
    ctx.memory_properties = properties;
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
        out.device_type = .discrete_gpu;
        out.limits.max_per_stage_descriptor_storage_buffers = 16;
    }
    pub fn vkGetPhysicalDeviceFeatures(_: types.PhysicalDevice, _: *types.PhysicalDeviceFeatures) callconv(.c) void {}
    pub fn vkGetPhysicalDeviceQueueFamilyProperties(_: types.PhysicalDevice, count: *u32, out: ?[*]types.QueueFamilyProperties) callconv(.c) void {
        count.* = 1;
        if (out) |families| {
            families[0] = std.mem.zeroes(types.QueueFamilyProperties);
            families[0].queue_flags.compute = true;
            families[0].queue_count = 1;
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

    pub fn vkAllocateMemory(_: types.Device, _: *const types.MemoryAllocateInfo, _: ?*const anyopaque, out: *types.DeviceMemory) callconv(.c) types.Result {
        if (state.allocate_result != .success) return state.allocate_result;
        out.* = fakeHandle(types.DeviceMemory, memory_base + state.memory_allocated * 0x100);
        state.memory_live += 1;
        state.memory_allocated += 1;
        return .success;
    }
    pub fn vkFreeMemory(_: types.Device, memory: types.DeviceMemory, _: ?*const anyopaque) callconv(.c) void {
        state.memory_freed[state.memory_freed_count] = @intCast((@intFromPtr(memory) - memory_base) / 0x100);
        state.memory_freed_count += 1;
        state.memory_live -= 1;
    }
    var mapping: [4096]u8 align(64) = undefined;
    pub fn vkMapMemory(_: types.Device, _: types.DeviceMemory, _: u64, _: u64, _: u32, out: *?*anyopaque) callconv(.c) types.Result {
        if (state.map_result == .success) out.* = &mapping;
        return state.map_result;
    }
    pub fn vkUnmapMemory(_: types.Device, _: types.DeviceMemory) callconv(.c) void {}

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
