// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! The examples of README.md and docs/ARCHITECTURE.md, so that they stay right.
//! Change both together.

const std = @import("std");
const vulkan = @import("vulkan");
const kit_mod = @import("kit.zig");
const Kit = kit_mod.Kit;
const allocator = kit_mod.allocator;

test "README: pipeline cache" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            var path_buffer: [128]u8 = undefined;
            const path = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/pipeline_cache.bin", .{&tmp.sub_path});
            const range = Kit.push_range;

            var cache = try vulkan.PersistentPipelineCache.init(ctx, .{
                .cache_path = path,
                .auto_save = true,
            });
            defer cache.deinit();
            var pipeline = try vulkan.ComputePipeline.initWithCache(
                ctx,
                kit.shader,
                "main",
                kit.layout,
                range,
                cache.getInner().*,
            );
            defer pipeline.deinit();
            cache.recordPipelineCreated();
        }
    }.run);
}

test "README: compute graph and async compute" {
    try kit_mod.onEachDevice(.{ .features = .{ .timeline_semaphore = true, .dedicated_queues = true } }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            try submitGraph(ctx, &kit);
            try runFrame(ctx, &kit);
        }
    }.run);
}

fn submitGraph(ctx: *vulkan.Context, kit: *Kit) !void {
    const size = kit_mod.byte_size;
    const descriptor_set = try kit.descriptorSet(0, 1);
    var graph = vulkan.ComputeGraph.init(allocator, ctx);
    defer graph.deinit();

    const input = try graph.registerResource("input", kit.buffer(0), size);
    const output = try graph.registerResource("output", kit.buffer(1), size);
    _ = try graph.addTask(.{
        .name = "process",
        .pipeline = kit.pipeline.pipeline,
        .layout = kit.pipeline.layout,
        .descriptor_sets = &.{descriptor_set},
        .push_constants = std.mem.asBytes(&kit_mod.push),
        .workgroups = .{ kit_mod.group_count, 1, 1 },
        .resources = &.{
            .{ .handle = input, .access = .read },
            .{ .handle = output, .access = .write },
        },
    });
    _ = try graph.submit(.{});
}

fn runFrame(ctx: *vulkan.Context, kit: *Kit) !void {
    const pipeline = kit.pipeline;
    const descriptor_set = try kit.descriptorSet(0, 0);
    const gpu_buffer = kit.buffers[0];
    var coordinator = try vulkan.AsyncCoordinator.init(ctx, allocator, .{ .frame_count = 2 });
    defer coordinator.deinit();

    try coordinator.beginFrame();
    try coordinator.scheduleTransfer(&kit.staging, &gpu_buffer, .upload);
    try coordinator.scheduleCompute(.{
        .pipeline = pipeline.pipeline,
        .layout = pipeline.layout,
        .descriptor_sets = &.{descriptor_set},
        .push_constants = std.mem.asBytes(&kit_mod.push),
        .workgroups = .{ kit_mod.group_count, 1, 1 },
        .writes = &.{.write(gpu_buffer.handle)},
    });
    try coordinator.scheduleTransfer(&gpu_buffer, &kit.readback, .download);
    try coordinator.endFrame();
    try coordinator.waitAll();
    try kit.expectReadback(2, 1);
}

test "README: memory pressure, recovery and capabilities" {
    try kit_mod.onEachDevice(.{ .min_api_version = vulkan.vk.API_VERSION_1_1 }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var cache: u32 = 0;
            var handler = vulkan.MemoryPressureHandler.init(allocator, ctx, .{
                .warning_threshold = 0.8,
                .critical_threshold = 0.95,
                .auto_evict = true,
            });
            defer handler.deinit();
            try handler.registerResource("cache_buffer", &cache, evictCache, 0, 4096);
            _ = handler.checkAndEvict(1);

            var recovery = vulkan.DeviceLostHandler.init(allocator, .{ .max_recreation_attempts = 3 });
            defer recovery.deinit();
            try recovery.registerResource("my_buffer", &cache, recreateBuffer, 10);
            try recovery.handleDeviceLost();
            try std.testing.expectEqual(7, cache);

            const caps = vulkan.queryAllCapabilities(ctx, allocator);
            if (caps.subgroup) |subgroup| try std.testing.expect(subgroup.subgroup_size > 0);
            if (caps.cooperative_matrix) |matrix| allocator.free(matrix.configurations);
            const budget = vulkan.queryMemoryBudget(ctx);
            for (0..budget.heap_count) |i| try std.testing.expect(budget.heaps[i].heap_size > 0);
        }
    }.run);
}

fn evictCache(_: ?*anyopaque, _: usize) vulkan.EvictionResult {
    return .{ .bytes_freed = 4096, .success = true };
}

fn recreateBuffer(raw: ?*anyopaque) vulkan.RecreationError!void {
    const value: *u32 = @ptrCast(@alignCast(raw.?));
    value.* = 7;
}

test "README: shader compilation" {
    if (vulkan.glsl.isCompilerAvailable()) {
        var result = try vulkan.glsl.compile(allocator, .{
            .source = "layout(local_size_x = 1) in; void main() {}",
            .stage = .compute,
        });
        defer result.deinit();
        try std.testing.expectEqual(.valid, vulkan.validateSpirv(result.spirv));
    }
    if (vulkan.glsl.isHlslCompilerAvailable()) {
        var result = try vulkan.glsl.compileHlsl(allocator, .{
            .source = "[numthreads(1, 1, 1)] void main() {}",
            .stage = .compute,
            .shader_model = .sm_6_5,
            .target_vulkan = "1.1",
        });
        defer result.deinit();
        try std.testing.expectEqual(.valid, vulkan.validateSpirv(result.spirv));
    }
}
