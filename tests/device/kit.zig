// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! What the device tests share: a loop over all devices, and a pipeline with
//! buffers whose contents show which steps ran, and in which order.

const std = @import("std");
const vulkan = @import("vulkan");
const keep_drivers = @import("../keep_drivers.zig");
const binary_semaphores = @import("binary_semaphores.zig");
const types = vulkan.vk.types;

pub const allocator = std.testing.allocator;

/// Two builds of affine.comp, with a default factor of 2 and of 3
pub const shader_x2 = @embedFile("../shaders/affine_x2.spv");
pub const shader_x3 = @embedFile("../shaders/affine_x3.spv");

/// No multiple of the workgroup size, 64
pub const item_count = 1000;
pub const byte_size = item_count * 4;
pub const group_count = 16;

/// The push constants of affine.comp
pub const Push = extern struct {
    count: u32 = item_count,
    add: u32 = 1,
};
pub const push = Push{};

/// Calls `run` with a context for each device that can fulfil `options`.
/// Without any the test is skipped.
pub fn onEachDevice(options: vulkan.Options, run: *const fn (*vulkan.Context) anyerror!void) !void {
    try keep_drivers.keep();
    var found = vulkan.probe(allocator);
    defer found.deinit(allocator);
    var count: usize = 0;
    for (found.devices, 0..) |*device, i| {
        errdefer std.debug.print("on {s}\n", .{device.getName()});
        var one = options;
        one.device_index = @intCast(i);
        var ctx = vulkan.Context.init(allocator, one) catch |e| switch (e) {
            error.NoComputeQueue, error.FeatureNotPresent, error.ExtensionNotPresent, error.IncompatibleDriver => {
                std.debug.print("not on {s}: {t}\n", .{ device.getName(), e });
                continue;
            },
            else => return e,
        };
        defer ctx.deinit();
        count += 1;
        const validated = keep_drivers.isValidated();
        if (validated) binary_semaphores.install(&ctx);
        defer if (validated) binary_semaphores.remove();
        try run(&ctx);
    }
    if (count == 0) return error.SkipZigTest;
}

/// Buffers and the pipeline of affine.comp. `staging` holds 0, 1, 2 and so on.
pub const Kit = struct {
    ctx: *vulkan.Context,
    layout: vulkan.DescriptorSetLayout,
    pool: vulkan.DescriptorPool,
    shader: vulkan.ShaderModule,
    pipeline: vulkan.ComputePipeline,
    /// Device-local
    buffers: [4]vulkan.Buffer,
    staging: vulkan.Buffer,
    readback: vulkan.Buffer,

    pub const bindings = [_]vulkan.DescriptorBinding{
        .{ .binding = 0, .descriptor_type = .storage_buffer },
        .{ .binding = 1, .descriptor_type = .storage_buffer },
    };
    pub const push_range = vulkan.PushConstantRange{ .size = @sizeOf(Push) };

    pub fn init(ctx: *vulkan.Context) !Kit {
        var layout = try vulkan.DescriptorSetLayout.init(ctx, &bindings);
        errdefer layout.deinit();
        var pool = try vulkan.DescriptorPool.initSimple(ctx, 16, 32);
        errdefer pool.deinit();
        var shader = try vulkan.ShaderModule.initFromBytes(ctx, shader_x2);
        errdefer shader.deinit();
        var pipeline = try vulkan.ComputePipeline.init(ctx, shader, "main", layout, push_range);
        errdefer pipeline.deinit();

        var made: usize = 0;
        var buffers: [6]vulkan.Buffer = undefined;
        errdefer for (buffers[0..made]) |*each| each.deinit(ctx);
        for ([_]vulkan.BufferUsage{ .storage, .storage, .storage, .storage, .staging, .readback }) |usage| {
            buffers[made] = try vulkan.Buffer.init(ctx, byte_size, usage);
            made += 1;
        }
        var numbers: [item_count]u32 = undefined;
        for (&numbers, 0..) |*number, i| number.* = @intCast(i);
        try buffers[4].writeSlice(u32, &numbers);
        return .{
            .ctx = ctx,
            .layout = layout,
            .pool = pool,
            .shader = shader,
            .pipeline = pipeline,
            .buffers = buffers[0..4].*,
            .staging = buffers[4],
            .readback = buffers[5],
        };
    }

    pub fn deinit(self: *Kit) void {
        self.ctx.waitIdle() catch |e| std.debug.print("waitIdle: {t}\n", .{e});
        self.readback.deinit(self.ctx);
        self.staging.deinit(self.ctx);
        for (&self.buffers) |*each| each.deinit(self.ctx);
        self.pipeline.deinit();
        self.shader.deinit();
        self.pool.deinit();
        self.layout.deinit();
        self.* = undefined;
    }

    /// A descriptor set for a step from buffer `src` to buffer `dst`
    pub fn descriptorSet(self: *Kit, src: usize, dst: usize) !types.DescriptorSet {
        const set = try self.pool.allocate(self.layout);
        vulkan.updateDescriptorSet(self.ctx.device_dispatch, self.ctx.device, set, &.{
            .{ .binding = 0, .buffer = self.buffers[src], .descriptor_type = .storage_buffer },
            .{ .binding = 1, .buffer = self.buffers[dst], .descriptor_type = .storage_buffer },
        });
        return set;
    }

    /// The handle of buffer `i`
    pub fn buffer(self: *const Kit, i: usize) types.Buffer {
        return self.buffers[i].handle;
    }

    /// `readback` has to hold `i * factor + add` at each place i.
    pub fn expectReadback(self: *Kit, factor: u32, add: u32) !void {
        var values: [item_count]u32 = undefined;
        try self.readback.readSlice(u32, &values);
        for (values, 0..) |value, i| {
            errdefer std.debug.print("at item {d}\n", .{i});
            try std.testing.expectEqual(@as(u32, @intCast(i)) * factor + add, value);
        }
        // The next check must not find these values.
        @memset(self.readback.getMappedPtr().?[0..byte_size], 0xdd);
        try self.readback.flush(0, byte_size);
    }
};

/// Records with `record(args...)` into a new command buffer, and waits for it.
pub fn runCommands(ctx: *vulkan.Context, comptime record: anytype, args: anytype) !void {
    var cmd = try vulkan.CommandBuffer.init(ctx);
    defer cmd.deinit();
    try cmd.begin();
    try @call(.auto, record, .{cmd.handle} ++ args);
    try cmd.end();
    try vulkan.Submission.submitAndWait(ctx, cmd);
}
