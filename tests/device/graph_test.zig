// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! The compute graph and its profiler

const std = @import("std");
const vulkan = @import("vulkan");
const kit_mod = @import("kit.zig");
const types = vulkan.vk.types;
const Kit = kit_mod.Kit;

const Copy = struct {
    src: types.Buffer,
    dst: types.Buffer,

    fn record(ctx: *vulkan.Context, cmd: types.CommandBuffer, raw: ?*anyopaque) void {
        const self: *const Copy = @ptrCast(@alignCast(raw.?));
        const region = types.BufferCopy{ .src_offset = 0, .dst_offset = 0, .size = kit_mod.byte_size };
        ctx.device_dispatch.vkCmdCopyBuffer.?(cmd, self.src, self.dst, 1, @ptrCast(&region));
    }
};

/// Upload, a step to each of two buffers, a second step from one of them, and
/// its download
const Diamond = struct {
    kit: *Kit,
    graph: vulkan.ComputeGraph,
    upload: Copy,
    download: Copy,

    fn init(kit: *Kit) Diamond {
        return .{
            .kit = kit,
            .graph = .init(kit_mod.allocator, kit.ctx),
            .upload = .{ .src = kit.staging.handle, .dst = kit.buffer(0) },
            .download = .{ .src = kit.buffer(3), .dst = kit.readback.handle },
        };
    }

    fn build(self: *Diamond, with_transfers: bool) !void {
        const transfer = types.PipelineStageFlags{ .transfer = true };
        var resources: [4]vulkan.GraphResourceHandle = undefined;
        for (&resources, 0..) |*resource, i| {
            resource.* = try self.graph.registerResource("buffer", self.kit.buffer(i), kit_mod.byte_size);
        }
        if (with_transfers) _ = try self.graph.addTransferTask(.{
            .name = "upload",
            .resources = &.{.{ .handle = resources[0], .access = .write, .stage = transfer }},
            .callback = Copy.record,
            .user_data = &self.upload,
        });
        for ([_][2]usize{ .{ 0, 1 }, .{ 0, 2 }, .{ 2, 3 } }) |edge| {
            _ = try self.graph.addTask(.{
                .name = "step",
                .pipeline = self.kit.pipeline.pipeline,
                .layout = self.kit.pipeline.layout,
                .descriptor_sets = &.{try self.kit.descriptorSet(edge[0], edge[1])},
                .push_constants = std.mem.asBytes(&kit_mod.push),
                .workgroups = .{ kit_mod.group_count, 1, 1 },
                .resources = &.{
                    .{ .handle = resources[edge[0]], .access = .read },
                    .{ .handle = resources[edge[1]], .access = .write },
                },
            });
        }
        if (with_transfers) _ = try self.graph.addTransferTask(.{
            .name = "download",
            .resources = &.{.{ .handle = resources[3], .access = .read, .stage = transfer }},
            .callback = Copy.record,
            .user_data = &self.download,
        });
    }
};

test "ENG-8270 graph: the tasks run in order, also when submitted again" {
    try kit_mod.onEachDevice(.{}, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var diamond = Diamond.init(&kit);
            defer diamond.graph.deinit();
            try diamond.build(true);

            const result = try diamond.graph.submit(.{});
            try std.testing.expectEqual(5, result.tasks_executed);
            try std.testing.expectEqual(4, diamond.graph.getStats().level_count);
            try kit.expectReadback(4, 3);

            var fence = try vulkan.Fence.init(ctx, false);
            defer fence.deinit();
            _ = try diamond.graph.submit(.{ .wait_for_completion = false });
            _ = try diamond.graph.submit(.{ .wait_for_completion = false, .fence = fence.handle });
            try std.testing.expect(try fence.wait(10 * std.time.ns_per_s));
            try diamond.graph.waitPending();
            try kit.expectReadback(4, 3);
            _ = try diamond.graph.submitN(3, .{});
            try kit.expectReadback(4, 3);
        }
    }.run);
}

test "ENG-8270 graph: the profiler measures each task" {
    try kit_mod.onEachDevice(.{ .enable_timestamps = true }, struct {
        fn run(ctx: *vulkan.Context) !void {
            if (!ctx.supportsTimestamps()) return;
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var diamond = Diamond.init(&kit);
            defer diamond.graph.deinit();
            try diamond.build(true);

            const result = try diamond.graph.submit(.{ .enable_profiling = true });
            try kit.expectReadback(4, 3);
            var profile = diamond.graph.getLastProfileResults() orelse return error.NoProfile;
            defer profile.deinit();
            try std.testing.expectEqual(profile.total_gpu_ns, result.gpu_time_ns.?);
            try std.testing.expectEqual(5, profile.tasks.len);
            try std.testing.expectEqualStrings("upload", profile.tasks[0].name);
            // Less than 10 s and no wrapped difference
            try std.testing.expect(profile.total_gpu_ns < 10 * std.time.ns_per_s);
            for (profile.tasks) |task| try std.testing.expect(task.durationNs() <= profile.total_gpu_ns);

            var text = std.Io.Writer.Allocating.init(kit_mod.allocator);
            defer text.deinit();
            try profile.print(&text.writer);
            try std.testing.expect(std.mem.indexOf(u8, text.written(), "download") != null);
        }
    }.run);
}

test "ENG-8270 graph: runs in the frames of a coordinator" {
    try kit_mod.onEachDevice(.{ .features = .{ .timeline_semaphore = true, .dedicated_queues = true } }, struct {
        fn run(ctx: *vulkan.Context) !void {
            var kit = try Kit.init(ctx);
            defer kit.deinit();
            var coordinator = try vulkan.AsyncCoordinator.init(ctx, kit_mod.allocator, .{});
            defer coordinator.deinit();
            var diamond = Diamond.init(&kit);
            defer diamond.graph.deinit();
            try diamond.build(false);
            diamond.graph.attachCoordinator(&coordinator);

            for (0..4) |_| {
                try coordinator.beginFrame();
                try coordinator.scheduleTransfer(&kit.staging, &kit.buffers[0], .upload);
                _ = try diamond.graph.submitAsync();
                try coordinator.scheduleTransfer(&kit.buffers[3], &kit.readback, .download);
                try coordinator.endFrame();
                try coordinator.waitAll();
                try kit.expectReadback(4, 3);
            }
            _ = try diamond.graph.submitAsyncAndWait();
        }
    }.run);
}
