// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Descriptor templates, push descriptors, shader variants, hot reload and
//! pipeline caches

const std = @import("std");
const vulkan = @import("vulkan");
const kit_mod = @import("kit.zig");
const types = vulkan.vk.types;
const Kit = kit_mod.Kit;
const allocator = kit_mod.allocator;

const Target = struct {
    pipeline: types.Pipeline,
    layout: types.PipelineLayout,
};

/// Upload, one step from buffer 0 to buffer 1 and download. `bindSets` binds
/// the descriptors.
fn recordStep(cmd: types.CommandBuffer, kit: *Kit, target: Target, binder: anytype) !void {
    const dispatch = kit.ctx.device_dispatch;
    vulkan.Transfer.copy(dispatch, cmd, kit.staging, kit.buffers[0], null);
    vulkan.Transfer.barrierTransferToCompute(dispatch, cmd, kit.buffers[0]);
    dispatch.vkCmdBindPipeline.?(cmd, .compute, target.pipeline);
    try binder.bindSets(cmd, target.layout);
    dispatch.vkCmdPushConstants.?(cmd, target.layout, .{ .compute = true }, 0, @sizeOf(kit_mod.Push), @ptrCast(&kit_mod.push));
    dispatch.vkCmdDispatch.?(cmd, kit_mod.group_count, 1, 1);
    vulkan.Transfer.barrierComputeToTransfer(dispatch, cmd, kit.buffers[1]);
    vulkan.Transfer.copy(dispatch, cmd, kit.buffers[1], kit.readback, null);
    vulkan.Transfer.barrier(dispatch, cmd, kit.readback, .{ .transfer = true }, .{ .host = true }, .{ .transfer_write = true }, .{ .host_read = true });
}

/// Binds an ordinary descriptor set
const SetBinder = struct {
    dispatch: @FieldType(vulkan.Context, "device_dispatch"),
    set: types.DescriptorSet,

    fn bindSets(self: SetBinder, cmd: types.CommandBuffer, layout: types.PipelineLayout) !void {
        self.dispatch.vkCmdBindDescriptorSets.?(cmd, .compute, layout, 0, 1, @ptrCast(&self.set), 0, null);
    }
};

/// Runs `pipeline` once and expects `factor * i + 1`.
fn expectFactor(kit: *Kit, pipeline: types.Pipeline, set: types.DescriptorSet, factor: u32) !void {
    const target = Target{ .pipeline = pipeline, .layout = kit.pipeline.layout };
    const binder = SetBinder{ .dispatch = kit.ctx.device_dispatch, .set = set };
    try kit_mod.runCommands(kit.ctx, recordStep, .{ kit, target, binder });
    try kit.expectReadback(factor, 1);
}

test "ENG-8270 a descriptor update template fills a set" {
    try kit_mod.onEachDevice(.{ .min_api_version = types.API_VERSION_1_1 }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var builder = vulkan.TemplateBuilder.init(allocator);
            defer builder.deinit();
            _ = try (try builder.addBuffer(0, .storage_buffer)).addBuffer(1, .storage_buffer);
            var cache = vulkan.TemplateCache.init(allocator, ctx);
            defer cache.deinit();
            const template = try cache.getOrCreate("step", kit.layout.handle, builder.entries.items);
            try std.testing.expectEqual(template, try cache.getOrCreate("step", kit.layout.handle, builder.entries.items));

            var data: [64]u8 align(8) = undefined;
            var writer = vulkan.UpdateDataBuilder.init(&data);
            _ = writer.writeBuffer(kit.buffer(0), 0, 0).writeBuffer(kit.buffer(1), 0, kit_mod.byte_size);
            const set = try kit.pool.allocate(kit.layout);
            try template.update(set, data[0..builder.getDataSize()]);
            try expectFactor(&kit, kit.pipeline.pipeline, set, 2);
        }
    }.run);
}

const PushBinder = struct {
    updater: *vulkan.PushDescriptorUpdater,

    fn bindSets(self: PushBinder, cmd: types.CommandBuffer, layout: types.PipelineLayout) !void {
        try self.updater.push(cmd, layout, 0);
    }
};

test "ENG-8270 push descriptors" {
    try kit_mod.onEachDevice(.{ .features = .{ .push_descriptor = true } }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var layout = try vulkan.DescriptorSetLayout.initPushDescriptor(ctx, &Kit.bindings);
            defer layout.deinit();
            var pipeline = try vulkan.ComputePipeline.init(ctx, kit.shader, "main", layout, Kit.push_range);
            defer pipeline.deinit();

            var updater = vulkan.PushDescriptorUpdater.init(allocator, ctx);
            defer updater.deinit();
            try updater.pushBuffer(0, .storage_buffer, kit.buffer(0), 0, types.WHOLE_SIZE);
            try updater.pushBuffer(1, .storage_buffer, kit.buffer(1), 0, kit_mod.byte_size);
            const target = Target{ .pipeline = pipeline.pipeline, .layout = pipeline.layout };
            try kit_mod.runCommands(ctx, recordStep, .{ &kit, target, PushBinder{ .updater = &updater } });
            try kit.expectReadback(2, 1);
        }
    }.run);
}

test "ENG-8270 shader variants specialize the shader" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            const set = try kit.descriptorSet(0, 1);
            var system = vulkan.VariantSystem.init(allocator, ctx);
            defer system.deinit();
            try system.registerShader("affine", kit.shader.handle, "main", kit.pipeline.layout, &.{
                .{ .id = 0, .name = "factor", .spec_type = .uint32, .default_value = .{ .uint32 = 5 } },
            });
            try expectFactor(&kit, try system.getDefault("affine"), set, 5);
            try expectFactor(&kit, try system.getVariant("affine", &.{.{ .uint32 = 7 }}), set, 7);
            const again = try system.getVariant("affine", &.{.{ .uint32 = 7 }});
            try expectFactor(&kit, again, set, 7);
            try std.testing.expectEqual(2, system.getStats().total_compilations);

            system.advanceFrame();
            _ = try system.getDefault("affine");
            system.advanceFrame();
            try std.testing.expectEqual(1, system.evictUnused(1));
            try expectFactor(&kit, try system.getVariant("affine", &.{.{ .uint32 = 7 }}), set, 7);
        }
    }.run);
}

test "ENG-8270 a pipeline with specialization data" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            const factor: u32 = 9;
            var pipeline = try vulkan.ComputePipeline.initWithSpecialization(ctx, kit.shader, "main", kit.layout, Kit.push_range, .{
                .entries = &.{.{ .id = 0, .offset = 0, .size = 4 }},
                .data = std.mem.asBytes(&factor),
            });
            defer pipeline.deinit();
            try expectFactor(&kit, pipeline.pipeline, try kit.descriptorSet(0, 1), 9);
        }
    }.run);
}

/// A file in a directory of its own, which `deinit` deletes
const TempFile = struct {
    dir: std.testing.TmpDir,
    path_buffer: [128]u8 = undefined,
    path_len: usize = 0,

    fn init(name: []const u8) !TempFile {
        var self = TempFile{ .dir = std.testing.tmpDir(.{}) };
        const text = try std.fmt.bufPrint(&self.path_buffer, ".zig-cache/tmp/{s}/{s}", .{ &self.dir.sub_path, name });
        self.path_len = text.len;
        return self;
    }

    fn deinit(self: *TempFile) void {
        self.dir.cleanup();
    }

    fn path(self: *const TempFile) []const u8 {
        return self.path_buffer[0..self.path_len];
    }

    fn write(self: *TempFile, data: []const u8) !void {
        const io = std.testing.io;
        try self.dir.dir.writeFile(io, .{ .sub_path = std.fs.path.basename(self.path()), .data = data });
    }
};

test "ENG-8270 a hot-reloadable pipeline follows its file" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            const set = try kit.descriptorSet(0, 1);
            var file = try TempFile.init("shader.spv");
            defer file.deinit();
            try file.write(kit_mod.shader_x2);
            var hot = try vulkan.compute.HotReloadablePipeline.init(ctx, allocator, kit.layout, Kit.push_range, .{
                .shader_path = file.path(),
                .use_content_hash = true,
                .poll_interval_ns = 0,
            });
            defer hot.deinit();
            try expectFactor(&kit, hot.getHandle(), set, 2);
            try std.testing.expectEqual(0, try hot.poll());

            try file.write(kit_mod.shader_x3);
            try std.testing.expectEqual(1, try hot.poll());
            try expectFactor(&kit, hot.getHandle(), set, 3);

            // The package refuses this file, so the driver never sees it.
            try file.write("no SPIR-V at all");
            try std.testing.expectEqual(0, try hot.poll());
            try std.testing.expect(!hot.last_reload_success);
            try expectFactor(&kit, hot.getHandle(), set, 3);
        }
    }.run);
}

test "ENG-8270 a hot-reloadable shader module follows its file" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var file = try TempFile.init("module.spv");
            defer file.deinit();
            try file.write(kit_mod.shader_x2);
            var shader = try vulkan.HotReloadShader.init(allocator, ctx.device, ctx.device_dispatch, file.path());
            defer shader.deinit();
            try std.testing.expect(shader.isValid());
            try std.testing.expect(!try shader.checkAndReload());
            try file.write(kit_mod.shader_x3);
            try std.testing.expect(try shader.checkAndReload());
            try std.testing.expect(shader.getModule() != null);
        }
    }.run);
}

test "ENG-8270 pipeline caches: merge, save and load" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var file = try TempFile.init("pipelines.cache");
            defer file.deinit();
            const set = try kit.descriptorSet(0, 1);
            for ([_]bool{ false, true }) |loaded| {
                var persistent = try vulkan.PersistentPipelineCache.init(ctx, .{ .cache_path = file.path() });
                defer persistent.deinit(); // Saves it
                try std.testing.expectEqual(loaded, persistent.getStats().loaded_from_disk);

                var other = try vulkan.PipelineCache.init(ctx);
                defer other.deinit();
                var pipeline = try vulkan.ComputePipeline.initWithCache(ctx, kit.shader, "main", kit.layout, Kit.push_range, other);
                defer pipeline.deinit();
                try persistent.merge(other);
                persistent.recordPipelineCreated();
                try expectFactor(&kit, pipeline.pipeline, set, 2);

                const data = try persistent.getInner().getData(allocator);
                defer allocator.free(data);
                try std.testing.expect(data.len >= 32);
            }
        }
    }.run);
}
