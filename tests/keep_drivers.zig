// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Keeps the Vulkan drivers loaded for the whole test program.
//!
//! The Vulkan loader unloads the drivers with the last instance. The driver of
//! NVIDIA cannot be loaded again after about 18 times, and the loader then
//! silently finds only the other devices, so that most tests would run on a
//! software device.

const std = @import("std");
const vulkan = @import("vulkan");

var context: ?vulkan.Context = null;
var device_count: usize = 0;

/// Call it before a test looks for devices. Fails if some have disappeared.
pub fn keep() !void {
    if (context == null) {
        // It lives as long as the program does.
        context = vulkan.Context.init(std.heap.page_allocator, .{}) catch |e| switch (e) {
            error.VulkanUnavailable, error.NoDevices, error.NoComputeQueue, error.IncompatibleDriver => return,
            else => return e,
        };
    }
    var found = vulkan.probe(std.testing.allocator);
    defer found.deinit(std.testing.allocator);
    if (found.devices.len < device_count) return error.DeviceDisappeared;
    device_count = found.devices.len;
}
