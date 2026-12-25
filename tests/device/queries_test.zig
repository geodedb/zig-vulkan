// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Profiling, capability queries, memory pressure and several devices

const std = @import("std");
const vulkan = @import("vulkan");
const kit_mod = @import("kit.zig");
const types = vulkan.vk.types;
const Kit = kit_mod.Kit;
const allocator = kit_mod.allocator;

test "ENG-8270 compute profiler with invocation counts" {
    try kit_mod.onEachDevice(.{
        .enable_timestamps = true,
        .features = .{ .pipeline_statistics = true },
    }, struct {
        fn run(ctx: *vulkan.Context) !void {
            if (!ctx.supportsTimestamps()) return;
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var profiler = try vulkan.ComputeProfiler.init(ctx, allocator, .{ .enable_statistics = true });
            defer profiler.deinit();
            for (0..3) |_| {
                try kit_mod.runCommands(ctx, recordRegions, .{ &kit, &profiler });
                try expectRegions(&profiler);
            }
            const stats = profiler.getStats("step") orelse return error.NoStatistics;
            try std.testing.expectEqual(3, stats.sample_count);
            try std.testing.expect(stats.min_ns <= stats.median_ns and stats.median_ns <= stats.max_ns);

            var text = std.Io.Writer.Allocating.init(allocator);
            defer text.deinit();
            try profiler.printSummary(&text.writer);
            try std.testing.expect(std.mem.indexOf(u8, text.written(), "Compute invocations: 1024") != null);
        }
    }.run);
}

fn recordRegions(cmd: types.CommandBuffer, kit: *Kit, profiler: *vulkan.ComputeProfiler) !void {
    profiler.reset(cmd);
    profiler.beginRegionWithInfo(cmd, "frame", kit_mod.byte_size, 0);
    vulkan.Transfer.copy(kit.ctx.device_dispatch, cmd, kit.staging, kit.buffers[0], null);
    vulkan.Transfer.barrierTransferToCompute(kit.ctx.device_dispatch, cmd, kit.buffers[0]);
    profiler.endRegion(cmd, "frame");
    const scope = vulkan.ProfileScope.init(profiler, cmd, "step");
    defer scope.deinit();
    kit.pipeline.bind(cmd);
    kit.pipeline.bindDescriptorSet(cmd, try kit.descriptorSet(0, 1));
    kit.pipeline.pushConstants(cmd, kit_mod.Push, &kit_mod.push);
    kit.pipeline.dispatch(cmd, kit_mod.group_count, 1, 1);
}

fn expectRegions(profiler: *vulkan.ComputeProfiler) !void {
    const results = try profiler.getResults();
    defer allocator.free(results);
    try std.testing.expectEqual(2, results.len);
    try std.testing.expectEqualStrings("frame", results[0].name);
    try std.testing.expectEqual(0, results[0].statistics.?.compute_shader_invocations);
    // 16 groups of 64
    try std.testing.expectEqual(1024, results[1].statistics.?.compute_shader_invocations);
    for (results) |result| try std.testing.expect(result.duration_ns < 10 * std.time.ns_per_s);
}

test "ENG-8270 capability queries" {
    try kit_mod.onEachDevice(.{ .min_api_version = types.API_VERSION_1_1 }, struct {
        fn run(ctx: *vulkan.Context) !void {
            const subgroups = try vulkan.querySubgroupProperties(ctx);
            try std.testing.expect(std.math.isPowerOfTwo(subgroups.subgroup_size));
            try std.testing.expect(subgroups.supportsCompute());

            const caps = vulkan.queryAllCapabilities(ctx, allocator);
            defer if (caps.cooperative_matrix) |matrix| allocator.free(matrix.configurations);
            var text = std.Io.Writer.Allocating.init(allocator);
            defer text.deinit();
            try vulkan.extensions.printCapabilitiesSummary(caps, &text.writer);
            try std.testing.expect(text.written().len > 0);
            const extended = vulkan.queryExtendedCapabilities(ctx, allocator);
            try std.testing.expect(extended.memory_budget != null);
        }
    }.run);
}

test "ENG-8270 memory budget and pressure" {
    try kit_mod.onEachDevice(.{ .min_api_version = types.API_VERSION_1_1 }, struct {
        fn run(ctx: *vulkan.Context) !void {
            const budget = vulkan.queryMemoryBudget(ctx);
            for (0..ctx.memory_properties.memory_heap_count) |i| {
                const heap = budget.getHeap(@intCast(i)) orelse continue;
                try std.testing.expect(heap.usageRatio() >= 0);
            }
            var freed: usize = 0;
            var handler = vulkan.MemoryPressureHandler.init(allocator, ctx, .{ .enable_logging = false });
            defer handler.deinit();
            const Resource = struct {
                fn evict(raw: ?*anyopaque, _: usize) vulkan.EvictionResult {
                    const total: *usize = @ptrCast(@alignCast(raw.?));
                    total.* += 4096;
                    return .{ .bytes_freed = 4096, .success = true };
                }
            };
            try handler.registerResource("cache", &freed, Resource.evict, 0, 4096);
            _ = handler.check();
            try std.testing.expectEqual(4096, handler.getTotalTrackedSize());
            try std.testing.expectEqual(4096, handler.evict(1000));
            try std.testing.expectEqual(4096, freed);
        }
    }.run);
}

test "ENG-8270 several devices at once" {
    if (!vulkan.isAvailable()) return error.SkipZigTest;
    var devices = vulkan.MultiDeviceContext.init(allocator, .{}) catch |e| switch (e) {
        error.NoDevices, error.IncompatibleDriver => return error.SkipZigTest,
        else => return e,
    };
    defer devices.deinit();
    var text = std.Io.Writer.Allocating.init(allocator);
    defer text.deinit();
    try devices.printSummary(&text.writer);
    for (0..devices.deviceCount()) |i| {
        const name = devices.getDevice(i).?.getName();
        try std.testing.expect(std.mem.indexOf(u8, text.written(), name) != null);
    }

    var pool = vulkan.DevicePool.init(allocator, .{}) catch |e| switch (e) {
        error.NoComputeQueue => return error.SkipZigTest,
        else => return e,
    };
    defer pool.deinit();
    for (0..2 * pool.count()) |_| {
        var kit = try Kit.init(pool.nextContext());
        defer kit.deinit();
        try kit_mod.runCommands(kit.ctx, recordCopy, .{&kit});
        try kit.expectReadback(1, 0);
    }
}

fn recordCopy(cmd: types.CommandBuffer, kit: *Kit) !void {
    vulkan.Transfer.copy(kit.ctx.device_dispatch, cmd, kit.staging, kit.readback, null);
    vulkan.Transfer.barrier(kit.ctx.device_dispatch, cmd, kit.readback, .{ .transfer = true }, .{ .host = true }, .{ .transfer_write = true }, .{ .host_read = true });
}

fn countCall(_: vulkan.MemoryBudgetMonitor.MemoryStatus, raw: ?*anyopaque) void {
    const calls: *u32 = @ptrCast(@alignCast(raw.?));
    calls.* += 1;
}

test "the memory budget monitor notifies at changes or at every check" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            for ([_]bool{ true, false }, [_]u32{ 1, 3 }) |only_changes, expected| {
                var calls: u32 = 0;
                // No use of a heap reaches these limits, so the level stays.
                var monitor = vulkan.MemoryBudgetMonitor.initPolling(ctx, .{
                    .poll_interval_ms = 0,
                    .callback = countCall,
                    .user_data = &calls,
                    .warning_threshold = 1000,
                    .critical_threshold = 1000,
                    .notify_on_change_only = only_changes,
                });
                for (0..3) |_| try std.testing.expect(monitor.poll());
                try std.testing.expectEqual(expected, calls);
            }
        }
    }.run);
}
