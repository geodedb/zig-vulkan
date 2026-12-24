// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! A reference to a generic function compiles nothing: only a call does. These
//! are calls of the generic functions that no other unit test makes.

const std = @import("std");
const vulkan = @import("lib.zig");
const extensions = @import("compute/extensions.zig");
const fake = @import("testing/fake_commands.zig");
const resource_aliasing = @import("util/resource_aliasing.zig");
const reflection = @import("util/reflection.zig");

const testing = std.testing;

fn expectText(text: *std.Io.Writer.Allocating, parts: []const []const u8) !void {
    for (parts) |part| {
        if (std.mem.indexOf(u8, text.written(), part) == null) {
            std.debug.print("'{s}' is not in:\n{s}\n", .{ part, text.written() });
            return error.TextNotFound;
        }
    }
}

test "ENG-8270 the capabilities can be printed" {
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try extensions.printCapabilitiesSummary(.{
        .subgroup = .{
            .subgroup_size = 32,
            .supported_stages = .{ .compute = true },
            .supported_operations = .{ .ballot = true },
            .quad_operations_in_all_stages = false,
        },
        .descriptor_indexing = null,
        .ray_tracing = null,
        .video = null,
        .cooperative_matrix = .{
            .cooperative_matrix = true,
            .robust_buffer_access = false,
            .configurations = &.{.{
                .m = 8,
                .n = 16,
                .k = 32,
                .a_type = .float16,
                .b_type = @enumFromInt(1000491000), // of a vendor
                .c_type = .float32,
                .result_type = .float32,
                .scope = .subgroup,
            }},
        },
    }, &text.writer);
    try expectText(&text, &.{ "Size: 32", "Ballot: true", "M=8 N=16 K=32 (float16xother->float32)", "Video Queue: Not available" });
}

test "ENG-8270 the memory status can be printed" {
    var status = extensions.MemoryBudgetMonitor.MemoryStatus{
        .budget = std.mem.zeroes(extensions.MemoryBudgetInfo),
        .max_usage_ratio = 0.5,
        .critical_heap_count = 0,
        .warning_heap_count = 0,
        .level = .ok,
    };
    status.budget.heap_count = 1;
    status.budget.heaps[0].usage = 1 << 20;
    status.budget.heaps[0].budget = 2 << 20;
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try text.writer.print("{f}", .{status});
    try expectText(&text, &.{ "OK (max usage: 50.0%)", "Heap 0: 1.0 MB / 2.0 MB (50.0%)" });
}

test "ENG-8270 the reflection and aliasing summaries can be printed" {
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    var reflected = try reflection.ShaderReflection.init(testing.allocator, std.mem.sliceAsBytes(&fake.spirv));
    defer reflected.deinit();
    try reflected.printSummary(&text.writer);
    var pool = resource_aliasing.AliasingPool.init(testing.allocator, .{ .pool_size = 1024 * 1024 });
    defer pool.deinit();
    _ = try pool.allocate(1024, 256, .{ .start = 0, .end = 5 });
    try pool.printSummary(&text.writer);
    try expectText(&text, &.{ "Version: 1.0", "Resources: 1", "size=1024, lifetime=[0,5)" });
}

test "ENG-8270 a check can allow results that are no errors" {
    const allowed = &.{ .timeout, .not_ready };
    try testing.expectEqual(.timeout, try @import("vk/error.zig").checkAllowing(.timeout, allowed));
    try testing.expectEqual(.success, try @import("vk/error.zig").checkAllowing(.success, allowed));
    try testing.expectError(error.DeviceLost, @import("vk/error.zig").checkAllowing(.error_device_lost, allowed));
}

test "ENG-8270 spans take the request types that they document" {
    const Request = struct { method: []const u8, url: []const u8, route: []const u8 };
    const typed = Request{ .method = "GET", .url = "/", .route = "/" };
    // Without a tracer these do nothing.
    vulkan.observability.endClientSpan(vulkan.observability.startClientSpan(typed), 200);
    vulkan.observability.endServerSpan(vulkan.observability.startServerSpan(typed), 200);
}
