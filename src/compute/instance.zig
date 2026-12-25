// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Instance and device creation shared by `Context`, `ProbeResult` and
//! `MultiDeviceContext`. Internal to the package.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../vk/types.zig");
const loader = @import("../vk/loader.zig");
const err = @import("../vk/error.zig");

const portability_enumeration = "VK_KHR_portability_enumeration";
const portability_subset = "VK_KHR_portability_subset";
const physical_device_properties2 = "VK_KHR_get_physical_device_properties2";
/// VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
const enumerate_portability_bit: u32 = 0x1;

pub const InstanceRequest = struct {
    app_info: *const types.ApplicationInfo,
    layers: []const [*:0]const u8 = &.{},
    extensions: []const [*:0]const u8 = &.{},
    /// Ask the loader to include portability drivers such as MoltenVK.
    portability: bool = builtin.os.tag.isDarwin(),
};

pub const Instance = struct {
    handle: types.Instance,
    dispatch: loader.InstanceDispatch,
};

pub const Device = struct {
    handle: types.Device,
    dispatch: loader.DeviceDispatch,
};

/// Create an instance and load its function table.
///
/// Loaders since 1.3.216 hide portability drivers unless the instance enables
/// VK_KHR_portability_enumeration and sets the matching flag.
pub fn create(
    allocator: std.mem.Allocator,
    base: loader.BaseLoader,
    global: loader.GlobalDispatch,
    request: InstanceRequest,
) err.Error!Instance {
    var extensions = std.ArrayListUnmanaged([*:0]const u8).empty;
    defer extensions.deinit(allocator);
    extensions.appendSlice(allocator, request.extensions) catch return err.Error.OutOfHostMemory;

    const offered = try global.enumerateInstanceExtensionProperties(allocator, null);
    defer allocator.free(offered);
    // createDevice enables VK_KHR_portability_subset wherever a device offers it,
    // and that depends on this extension on a Vulkan 1.0 instance.
    if (hasExtension(offered, physical_device_properties2) and !isRequested(request.extensions, physical_device_properties2)) {
        extensions.append(allocator, physical_device_properties2) catch return err.Error.OutOfHostMemory;
    }
    var flags: u32 = 0;
    if (request.portability and hasExtension(offered, portability_enumeration)) {
        flags |= enumerate_portability_bit;
        if (!isRequested(request.extensions, portability_enumeration)) {
            extensions.append(allocator, portability_enumeration) catch return err.Error.OutOfHostMemory;
        }
    }

    const handle = try global.createInstance(&.{
        .flags = flags,
        .p_application_info = request.app_info,
        .enabled_layer_count = @intCast(request.layers.len),
        .pp_enabled_layer_names = if (request.layers.len > 0) request.layers.ptr else null,
        .enabled_extension_count = @intCast(extensions.items.len),
        .pp_enabled_extension_names = if (extensions.items.len > 0) extensions.items.ptr else null,
    });
    const dispatch = loader.InstanceDispatch.load(base, handle) catch {
        // No table to call through, so look the function up directly.
        const destroy: loader.InstanceDispatch.PfnDestroyInstance = @ptrCast(base.getInstanceProcAddr(handle, "vkDestroyInstance"));
        if (destroy) |destroyInstance| destroyInstance(handle, null);
        return err.Error.FunctionNotFound;
    };
    return .{ .handle = handle, .dispatch = dispatch };
}

pub const DeviceRequest = struct {
    /// Families that get one queue each, without repetition.
    queue_families: []const u32,
    extensions: []const [*:0]const u8 = &.{},
    features: ?*const types.PhysicalDeviceFeatures = null,
    p_next: ?*const anyopaque = null,

    pub const max_queue_families = 8;
};

/// Create a logical device and load its function table. Returns
/// ExtensionNotPresent when the device lacks a requested extension.
///
/// A device that offers VK_KHR_portability_subset must have it enabled
/// (VUID-VkDeviceCreateInfo-pProperties-04451).
pub fn createDevice(
    allocator: std.mem.Allocator,
    base: loader.BaseLoader,
    instance: Instance,
    physical_device: types.PhysicalDevice,
    request: DeviceRequest,
) err.Error!Device {
    std.debug.assert(request.queue_families.len <= DeviceRequest.max_queue_families);
    const offered = try instance.dispatch.enumerateDeviceExtensionProperties(physical_device, allocator);
    defer allocator.free(offered);
    var extensions = std.ArrayListUnmanaged([*:0]const u8).empty;
    defer extensions.deinit(allocator);
    for (request.extensions) |extension| {
        if (!hasExtension(offered, std.mem.span(extension))) return err.Error.ExtensionNotPresent;
        extensions.append(allocator, extension) catch return err.Error.OutOfHostMemory;
    }
    if (hasExtension(offered, portability_subset)) {
        extensions.append(allocator, portability_subset) catch return err.Error.OutOfHostMemory;
    }

    const queue_priorities = [_]f32{1.0};
    var queue_infos: [DeviceRequest.max_queue_families]types.DeviceQueueCreateInfo = undefined;
    for (request.queue_families, 0..) |family, i| {
        queue_infos[i] = .{
            .queue_family_index = family,
            .queue_count = 1,
            .p_queue_priorities = &queue_priorities,
        };
    }
    const handle = try instance.dispatch.createDevice(physical_device, &.{
        .p_next = request.p_next,
        .queue_create_info_count = @intCast(request.queue_families.len),
        .p_queue_create_infos = &queue_infos,
        .enabled_extension_count = @intCast(extensions.items.len),
        .pp_enabled_extension_names = if (extensions.items.len > 0) extensions.items.ptr else null,
        .p_enabled_features = request.features,
    });
    const dispatch = loader.DeviceDispatch.load(instance.dispatch, handle) catch {
        const destroy: @FieldType(loader.DeviceDispatch, "vkDestroyDevice") = @ptrCast(base.getInstanceProcAddr(instance.handle, "vkDestroyDevice"));
        if (destroy) |destroyDevice| destroyDevice(handle, null);
        return err.Error.FunctionNotFound;
    };
    return .{ .handle = handle, .dispatch = dispatch };
}

fn hasExtension(offered: []const types.ExtensionProperties, name: []const u8) bool {
    for (offered) |*extension| {
        if (std.mem.eql(u8, extension.getName(), name)) return true;
    }
    return false;
}

fn isRequested(extensions: []const [*:0]const u8, name: []const u8) bool {
    for (extensions) |extension| {
        if (std.mem.eql(u8, std.mem.span(extension), name)) return true;
    }
    return false;
}

// =============================================================================
// Tests
// =============================================================================

const fake = @import("../testing/fake_driver.zig");

test "ENG-8108 instance is destroyed when its function table cannot be loaded" {
    fake.reset(.{ .missing = "vkCreateDevice" });
    const base = fake.baseLoader();
    const global = try loader.GlobalDispatch.load(base);
    try std.testing.expectError(err.Error.FunctionNotFound, create(std.testing.allocator, base, global, .{ .app_info = &.{} }));
    try std.testing.expectEqual(@as(u32, 1), fake.state.instances_created);
    try std.testing.expectEqual(@as(i32, 0), fake.state.instances_live);
}

test "ENG-8108 device is destroyed when its function table cannot be loaded" {
    fake.reset(.{});
    const base = fake.baseLoader();
    const global = try loader.GlobalDispatch.load(base);
    var instance = try create(std.testing.allocator, base, global, .{ .app_info = &.{} });
    defer instance.dispatch.destroyInstance(instance.handle);
    instance.dispatch.vkGetDeviceProcAddr = null;

    try std.testing.expectError(
        err.Error.FunctionNotFound,
        createDevice(std.testing.allocator, base, instance, fake.fakeHandle(types.PhysicalDevice, 0x3000), .{ .queue_families = &.{0} }),
    );
    try std.testing.expectEqual(@as(u32, 1), fake.state.devices_created);
    try std.testing.expectEqual(@as(i32, 0), fake.state.devices_live);
}

fn createWithExtensions(available: []const []const u8, portability: bool) !void {
    fake.reset(.{ .instance_extensions = available });
    const base = fake.baseLoader();
    const global = try loader.GlobalDispatch.load(base);
    const instance = try create(std.testing.allocator, base, global, .{
        .app_info = &.{},
        .extensions = &.{"VK_EXT_debug_utils"},
        .portability = portability,
    });
    instance.dispatch.destroyInstance(instance.handle);
}

test "ENG-8108 portability enumeration is requested where the loader offers it" {
    try createWithExtensions(&.{ "VK_KHR_portability_enumeration", "VK_KHR_get_physical_device_properties2" }, true);
    try std.testing.expectEqual(@as(u32, 1), fake.state.instance_flags);
    try std.testing.expect(fake.state.enabled_instance_extensions.contains("VK_KHR_portability_enumeration"));
    // Needed by VK_KHR_portability_subset on a Vulkan 1.0 instance.
    try std.testing.expect(fake.state.enabled_instance_extensions.contains("VK_KHR_get_physical_device_properties2"));
    try std.testing.expect(fake.state.enabled_instance_extensions.contains("VK_EXT_debug_utils"));
}

test "ENG-8108 portability enumeration is not requested when absent or not wanted" {
    // An older loader: the flag without the extension is invalid.
    try createWithExtensions(&.{}, true);
    try std.testing.expectEqual(@as(u32, 0), fake.state.instance_flags);
    try std.testing.expectEqual(@as(usize, 1), fake.state.enabled_instance_extensions.count);

    // Other platforms keep hiding non-conformant drivers.
    try createWithExtensions(&.{"VK_KHR_portability_enumeration"}, false);
    try std.testing.expectEqual(@as(u32, 0), fake.state.instance_flags);
    try std.testing.expectEqual(@as(usize, 1), fake.state.enabled_instance_extensions.count);
}

test "ENG-8108 every instance meets the dependency of portability_subset" {
    // createDevice enables the subset wherever a device offers it, not only on
    // Apple platforms, and it depends on this extension on Vulkan 1.0.
    try createWithExtensions(&.{"VK_KHR_get_physical_device_properties2"}, false);
    try std.testing.expect(fake.state.enabled_instance_extensions.contains("VK_KHR_get_physical_device_properties2"));

    // Not twice when the caller asks for it as well.
    fake.reset(.{ .instance_extensions = &.{"VK_KHR_get_physical_device_properties2"} });
    const base = fake.baseLoader();
    const instance = try create(std.testing.allocator, base, try loader.GlobalDispatch.load(base), .{
        .app_info = &.{},
        .extensions = &.{"VK_KHR_get_physical_device_properties2"},
    });
    instance.dispatch.destroyInstance(instance.handle);
    try std.testing.expectEqual(@as(usize, 1), fake.state.enabled_instance_extensions.count);
}
