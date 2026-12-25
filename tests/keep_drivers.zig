// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Keeps the Vulkan drivers loaded for the whole test program.
//!
//! The Vulkan loader unloads the drivers with the last instance. The driver of
//! NVIDIA cannot be loaded again after about 18 times, and the loader then
//! silently finds only the other devices, so that most tests would run on a
//! software device.
//!
//! Two environment variables turn into failures what would pass unnoticed:
//! - VULKAN_TEST_MIN_DEVICES: fewer devices than this number
//! - VULKAN_TEST_VALIDATION=1: no Khronos validation layer. The tests also add
//!   the semaphores of device/binary_semaphores.zig.

const std = @import("std");
const vulkan = @import("vulkan");

var context: ?vulkan.Context = null;
var device_count: usize = 0;

/// Call it before a test looks for devices. Fails if some have disappeared.
pub fn keep() !void {
    if (context == null) {
        // It lives as long as the program does.
        context = vulkan.Context.init(std.heap.page_allocator, .{ .enable_validation = isValidated() }) catch |e| switch (e) {
            error.VulkanUnavailable, error.NoDevices, error.NoComputeQueue, error.IncompatibleDriver => {
                return checkCount(0, try minDevices());
            },
            else => return e,
        };
    }
    var found = vulkan.probe(std.testing.allocator);
    defer found.deinit(std.testing.allocator);
    if (found.devices.len < device_count) return error.DeviceDisappeared;
    device_count = found.devices.len;
    try checkCount(device_count, try minDevices());
}

pub fn isValidated() bool {
    const value = std.c.getenv("VULKAN_TEST_VALIDATION") orelse return false;
    return std.mem.eql(u8, std.mem.span(value), "1");
}

fn minDevices() !usize {
    const value = std.c.getenv("VULKAN_TEST_MIN_DEVICES") orelse return 0;
    return std.fmt.parseInt(usize, std.mem.span(value), 10);
}

fn checkCount(found: usize, wanted: usize) !void {
    if (found >= wanted) return;
    std.debug.print("found {d} Vulkan devices, but VULKAN_TEST_MIN_DEVICES is {d}\n", .{ found, wanted });
    return error.TooFewDevices;
}

test "too few devices are an error" {
    try checkCount(0, 0);
    try checkCount(3, 2);
    try std.testing.expectError(error.TooFewDevices, checkCount(0, 1));
}
