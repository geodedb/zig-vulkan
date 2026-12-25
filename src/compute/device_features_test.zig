// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const types = @import("../vk/types.zig");
const loader = @import("../vk/loader.zig");
const err = @import("../vk/error.zig");
const vk_instance = @import("instance.zig");
const device_features = @import("device_features.zig");
const fake = @import("../testing/fake_driver.zig");

const testing = std.testing;
const DeviceFeatures = device_features.DeviceFeatures;

/// A driver that has everything
const complete = fake.State{
    .api_version = types.API_VERSION_1_3,
    .timeline_semaphore = true,
    .pipeline_statistics = true,
    .device_extensions = &.{"VK_KHR_push_descriptor"},
    .queue_families = &.{
        .{ .graphics = true, .compute = true, .transfer = true },
        .{ .transfer = true },
        .{ .compute = true, .transfer = true },
    },
};

fn create(driver: fake.State, instance_version: u32, features: DeviceFeatures) err.Error!device_features.ExtraFamilies {
    fake.reset(driver);
    const base = fake.baseLoader();
    const global = loader.GlobalDispatch.load(base) catch return err.Error.FunctionNotFound;
    const instance = try vk_instance.create(testing.allocator, base, global, .{ .app_info = &.{} });
    const created = try device_features.createDevice(testing.allocator, base, instance, .{
        .physical_device = fake.fakeHandle(types.PhysicalDevice, 0x3000),
        .compute_family = 0,
        .api_version = instance_version,
        .features = features,
    });
    return created.families;
}

fn createdFamilies() []const u32 {
    return fake.state.created_families[0..fake.state.created_family_count];
}

test "ENG-8270 the device enables what was requested" {
    const all = DeviceFeatures{ .timeline_semaphore = true, .pipeline_statistics = true, .push_descriptor = true, .dedicated_queues = true };
    const families = try create(complete, types.API_VERSION_1_2, all);
    try testing.expectEqual(device_features.ExtraFamilies{ .transfer = 1, .async_compute = 2 }, families);
    try testing.expect(fake.state.enabled_timeline_semaphore);
    try testing.expect(fake.state.enabled_pipeline_statistics);
    try testing.expect(fake.state.enabled_device_extensions.contains("VK_KHR_push_descriptor"));
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, createdFamilies());
}

test "ENG-8270 the device enables nothing that was not requested" {
    const families = try create(complete, types.API_VERSION_1_3, .{});
    try testing.expectEqual(device_features.ExtraFamilies{}, families);
    try testing.expect(!fake.state.enabled_timeline_semaphore);
    try testing.expect(!fake.state.enabled_pipeline_statistics);
    try testing.expectEqual(0, fake.state.enabled_device_extensions.count);
    try testing.expectEqualSlices(u32, &.{0}, createdFamilies());
}

test "ENG-8270 a missing feature is an error before the device exists" {
    const Case = struct { driver: fake.State, version: u32 = types.API_VERSION_1_3, features: DeviceFeatures, expected: err.Error };
    var no_timeline = complete;
    no_timeline.timeline_semaphore = false;
    var old_device = complete;
    old_device.api_version = types.API_VERSION_1_1;
    var no_query = complete;
    no_query.missing = "vkGetPhysicalDeviceFeatures2";
    var no_statistics = complete;
    no_statistics.pipeline_statistics = false;
    var no_push = complete;
    no_push.device_extensions = &.{};
    const timeline = DeviceFeatures{ .timeline_semaphore = true };
    const missing = err.Error.FeatureNotPresent;
    for ([_]Case{
        .{ .driver = no_timeline, .features = timeline, .expected = missing },
        .{ .driver = old_device, .features = timeline, .expected = missing },
        .{ .driver = complete, .version = types.API_VERSION_1_1, .features = timeline, .expected = missing },
        .{ .driver = no_query, .features = timeline, .expected = missing },
        .{ .driver = no_statistics, .features = .{ .pipeline_statistics = true }, .expected = missing },
        .{ .driver = no_push, .features = .{ .push_descriptor = true }, .expected = err.Error.ExtensionNotPresent },
    }, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        try testing.expectError(case.expected, create(case.driver, case.version, case.features));
        try testing.expectEqual(0, fake.state.devices_created);
    }
}
