// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Optional device features: what `Options.features` can request, and the
//! device creation that enables them.

const std = @import("std");
const types = @import("../vk/types.zig");
const loader = @import("../vk/loader.zig");
const err = @import("../vk/error.zig");
const vk_instance = @import("instance.zig");

const push_descriptor_extension = "VK_KHR_push_descriptor";

/// Device features that Vulkan requires a program to enable before use.
///
/// All are off by default. `Context.init` returns `FeatureNotPresent` or
/// `ExtensionNotPresent` when the selected device lacks a requested one.
pub const DeviceFeatures = struct {
    /// Timeline semaphores, for `TimelineSemaphore` and `SyncManager`.
    /// Raises the Vulkan version that the context asks for to 1.2.
    timeline_semaphore: bool = false,
    /// Pipeline statistics queries, for `PipelineStatisticsQuery` and the
    /// invocation counts of `ComputeProfiler`.
    pipeline_statistics: bool = false,
    /// VK_KHR_push_descriptor, for `PushDescriptorUpdater`.
    push_descriptor: bool = false,
    /// One more queue for transfers and one for async compute, each from a
    /// queue family of its own, for `QueueManager` and `AsyncCoordinator`. A
    /// device without such families is no error: both fall back to the compute
    /// queue, as they do without this option.
    dedicated_queues: bool = false,

    /// The lowest Vulkan version that has every requested feature.
    pub fn apiVersion(self: DeviceFeatures) u32 {
        return if (self.timeline_semaphore) types.API_VERSION_1_2 else types.API_VERSION_1_0;
    }
};

/// Queue families besides the compute family that get a queue.
pub const ExtraFamilies = struct {
    transfer: ?u32 = null,
    async_compute: ?u32 = null,

    /// Prefers a family that can only transfer, as its hardware runs beside
    /// the compute units, over a second compute family.
    pub fn select(families: []const types.QueueFamilyProperties, compute_family: u32) ExtraFamilies {
        var transfer_only: ?u32 = null;
        var second_compute: ?u32 = null;
        for (families, 0..) |family, i| {
            if (i == compute_family or family.queue_count == 0) continue;
            const flags = family.queue_flags;
            if (flags.compute) {
                second_compute = second_compute orelse @intCast(i);
            } else if (flags.transfer and !flags.graphics) {
                transfer_only = transfer_only orelse @intCast(i);
            }
        }
        return .{ .transfer = transfer_only orelse second_compute, .async_compute = second_compute };
    }
};

pub const Request = struct {
    physical_device: types.PhysicalDevice,
    compute_family: u32,
    /// The Vulkan version that the instance was created for.
    api_version: u32,
    features: DeviceFeatures,
};

pub const Created = struct {
    device: vk_instance.Device,
    families: ExtraFamilies = .{},
};

/// Create a device with the compute queue and whatever `features` requests.
pub fn createDevice(
    allocator: std.mem.Allocator,
    base: loader.BaseLoader,
    instance: vk_instance.Instance,
    request: Request,
) err.Error!Created {
    const features = request.features;
    try checkSupport(instance.dispatch, request);

    const families = if (features.dedicated_queues) blk: {
        const properties = try instance.dispatch.getPhysicalDeviceQueueFamilyProperties(request.physical_device, allocator);
        defer allocator.free(properties);
        break :blk ExtraFamilies.select(properties, request.compute_family);
    } else ExtraFamilies{};

    var family_buf: [3]u32 = undefined;
    var timeline = types.PhysicalDeviceTimelineSemaphoreFeatures{ .timeline_semaphore = 1 };
    const enabled = types.PhysicalDeviceFeatures{ .pipeline_statistics_query = 1 };
    const device = try vk_instance.createDevice(allocator, base, instance, request.physical_device, .{
        .queue_families = distinctFamilies(&family_buf, request.compute_family, families),
        .extensions = if (features.push_descriptor) &.{push_descriptor_extension} else &.{},
        .features = if (features.pipeline_statistics) &enabled else null,
        .p_next = if (features.timeline_semaphore) &timeline else null,
    });
    return .{ .device = device, .families = families };
}

fn distinctFamilies(buf: *[3]u32, compute: u32, extra: ExtraFamilies) []const u32 {
    var list = std.ArrayListUnmanaged(u32).initBuffer(buf);
    for ([_]?u32{ compute, extra.transfer, extra.async_compute }) |candidate| {
        const family = candidate orelse continue;
        if (std.mem.indexOfScalar(u32, list.items, family) == null) list.appendAssumeCapacity(family);
    }
    return list.items;
}

/// Report a feature that the device lacks before vkCreateDevice does, as only
/// the error of this function says which kind of thing is missing.
fn checkSupport(dispatch: loader.InstanceDispatch, request: Request) err.Error!void {
    if (request.features.pipeline_statistics) {
        const supported = dispatch.getPhysicalDeviceFeatures(request.physical_device);
        if (supported.pipeline_statistics_query == 0) return err.Error.FeatureNotPresent;
    }
    if (request.features.timeline_semaphore) {
        const properties = dispatch.getPhysicalDeviceProperties(request.physical_device);
        if (@min(properties.api_version, request.api_version) < types.API_VERSION_1_2) return err.Error.FeatureNotPresent;
        const query = dispatch.vkGetPhysicalDeviceFeatures2 orelse return err.Error.FeatureNotPresent;
        var timeline = types.PhysicalDeviceTimelineSemaphoreFeatures{};
        var features2 = types.PhysicalDeviceFeatures2{ .p_next = &timeline };
        query(request.physical_device, &features2);
        if (timeline.timeline_semaphore == 0) return err.Error.FeatureNotPresent;
    }
}

test {
    _ = @import("device_features_test.zig");
}

test "ENG-8270 extra queues come from families of their own" {
    const Flags = types.QueueFlags;
    const family = struct {
        fn of(flags: Flags) types.QueueFamilyProperties {
            var properties = std.mem.zeroes(types.QueueFamilyProperties);
            properties.queue_flags = flags;
            properties.queue_count = 1;
            return properties;
        }
    }.of;
    const universal = family(.{ .graphics = true, .compute = true, .transfer = true });
    const compute = family(.{ .compute = true, .transfer = true });
    const transfer = family(.{ .transfer = true });

    try std.testing.expectEqual(ExtraFamilies{}, ExtraFamilies.select(&.{universal}, 0));
    try std.testing.expectEqual(
        ExtraFamilies{ .transfer = 2, .async_compute = 1 },
        ExtraFamilies.select(&.{ universal, compute, transfer, transfer }, 0),
    );
    // Without a transfer-only family both use the second compute family.
    try std.testing.expectEqual(
        ExtraFamilies{ .transfer = 1, .async_compute = 1 },
        ExtraFamilies.select(&.{ universal, compute }, 0),
    );
    // A family without queues cannot give one.
    var empty = transfer;
    empty.queue_count = 0;
    try std.testing.expectEqual(ExtraFamilies{}, ExtraFamilies.select(&.{ universal, empty }, 0));

    // The device gets each family once (VUID-VkDeviceCreateInfo-queueFamilyIndex-02802).
    var buf: [3]u32 = undefined;
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, distinctFamilies(&buf, 0, .{ .transfer = 1, .async_compute = 1 }));
    try std.testing.expectEqualSlices(u32, &.{0}, distinctFamilies(&buf, 0, .{}));
}
