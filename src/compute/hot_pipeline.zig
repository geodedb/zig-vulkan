// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Compute pipelines that follow changes of their shader file

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const hot_reload = @import("../util/hot_reload.zig");
const pipeline_mod = @import("pipeline.zig");
const Context = @import("context.zig").Context;

const ComputePipeline = pipeline_mod.ComputePipeline;
const DescriptorSetLayout = pipeline_mod.DescriptorSetLayout;
const PushConstantRange = pipeline_mod.PushConstantRange;
const ShaderModule = pipeline_mod.ShaderModule;

fn nanoTimestamp() i128 {
    return std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io()).nanoseconds;
}

/// Configuration for hot-reloadable pipelines
pub const HotReloadConfig = struct {
    /// Path to the SPIR-V shader file. Must outlive the pipeline.
    shader_path: []const u8,
    /// Shader entry point (typically "main")
    entry_point: [*:0]const u8 = "main",
    /// Poll interval for file changes (in nanoseconds)
    poll_interval_ns: u64 = 500_000_000, // 500ms default
    /// Whether to use content hash for change detection (slower but more reliable)
    use_content_hash: bool = false,
    /// Optional callback when shader is reloaded
    on_reload: ?*const fn (success: bool, user_data: ?*anyopaque) void = null,
    /// User data for callbacks
    user_data: ?*anyopaque = null,
};

/// Hot-reloadable compute pipeline with automatic shader file watching
///
/// A reload waits for the device to become idle and destroys the old pipeline.
/// Command buffers that contain it must be recorded again.
///
/// Wraps a ComputePipeline with automatic shader file watching and
/// pipeline recreation when the shader source changes.
///
/// ## Example
/// ```zig
/// var hot_pipeline = try HotReloadablePipeline.init(&ctx, allocator, layout, push_range, .{
///     .shader_path = "shaders/compute.spv",
///     .entry_point = "main",
/// });
/// defer hot_pipeline.deinit();
///
/// // In main loop
/// _ = try hot_pipeline.poll(); // Check for shader changes
/// hot_pipeline.bind(cmd);      // Bind current pipeline
/// ```
pub const HotReloadablePipeline = struct {
    ctx: *Context,
    allocator: std.mem.Allocator,

    /// Current active pipeline
    pipeline: ComputePipeline,

    /// Shader watcher for file monitoring
    watcher: hot_reload.ShaderWatcher,

    /// Configuration
    config: HotReloadConfig,

    /// Descriptor layout (needed for recreation)
    descriptor_layout: DescriptorSetLayout,
    /// Push constant range (needed for recreation)
    push_constant_range: ?PushConstantRange,

    /// Statistics
    reload_count: u32 = 0,
    last_reload_time_ns: i128 = 0,
    last_reload_success: bool = true,

    const Self = @This();

    /// Initialize a hot-reloadable pipeline
    pub fn init(
        ctx: *Context,
        allocator: std.mem.Allocator,
        descriptor_layout: DescriptorSetLayout,
        push_constant_range: ?PushConstantRange,
        config: HotReloadConfig,
    ) !Self {
        // Watch first, so that no change after loading goes unnoticed.
        var watcher = hot_reload.ShaderWatcher.init(allocator);
        errdefer watcher.deinit();
        watcher.poll_interval_ns = config.poll_interval_ns;
        try watcher.watch(config.shader_path, .{ .use_content_hash = config.use_content_hash });

        const pipeline = try createPipeline(ctx, descriptor_layout, push_constant_range, config);
        return Self{
            .ctx = ctx,
            .allocator = allocator,
            .pipeline = pipeline,
            .watcher = watcher,
            .config = config,
            .descriptor_layout = descriptor_layout,
            .push_constant_range = push_constant_range,
        };
    }

    fn createPipeline(
        ctx: *Context,
        descriptor_layout: DescriptorSetLayout,
        push_constant_range: ?PushConstantRange,
        config: HotReloadConfig,
    ) err.Error!ComputePipeline {
        var shader = try ShaderModule.initFromFile(ctx, config.shader_path);
        defer shader.deinit();
        return ComputePipeline.init(ctx, shader, config.entry_point, descriptor_layout, push_constant_range);
    }

    /// Poll for shader file changes and reload if needed
    /// Returns the number of successful reloads (0 or 1)
    pub fn poll(self: *Self) !u32 {
        const changes = try self.watcher.poll();
        if (changes == 0) return 0;

        // File changed - attempt to reload
        return self.reload();
    }

    /// Force reload the shader (useful for testing or manual triggers)
    /// Returns the number of successful reloads. On failure the old pipeline
    /// stays in use.
    pub fn reload(self: *Self) u32 {
        const start_time = nanoTimestamp();

        var new_pipeline = createPipeline(
            self.ctx,
            self.descriptor_layout,
            self.push_constant_range,
            self.config,
        ) catch |e| {
            std.log.warn("[HotReload] Keeping the old pipeline: {s}", .{@errorName(e)});
            self.notifyReload(false);
            return 0;
        };

        // The old pipeline may still be in use. A lost device does not use it.
        const wait_result = self.ctx.device_dispatch.vkDeviceWaitIdle.?(self.ctx.device);
        if (wait_result != .success and wait_result != .error_device_lost) {
            std.log.warn("[HotReload] Keeping the old pipeline: vkDeviceWaitIdle returned {any}", .{wait_result});
            new_pipeline.deinit();
            self.notifyReload(false);
            return 0;
        }

        // Swap pipelines
        var old_pipeline = self.pipeline;
        self.pipeline = new_pipeline;
        old_pipeline.deinit();

        // Update stats
        self.reload_count += 1;
        self.last_reload_time_ns = start_time;

        std.log.info("[HotReload] Shader reloaded successfully (reload #{d})", .{self.reload_count});
        self.notifyReload(true);

        return 1;
    }

    fn notifyReload(self: *Self, success: bool) void {
        self.last_reload_success = success;
        if (self.config.on_reload) |callback| {
            callback(success, self.config.user_data);
        }
    }

    /// Bind the current pipeline to a command buffer
    pub fn bind(self: Self, cmd: types.CommandBuffer) void {
        self.pipeline.bind(cmd);
    }

    /// Bind with descriptor set
    pub fn bindWithDescriptors(self: Self, cmd: types.CommandBuffer, set: types.DescriptorSet) void {
        self.pipeline.bind(cmd);
        self.pipeline.bindDescriptorSet(cmd, set);
    }

    /// Push constants
    pub fn pushConstants(self: Self, cmd: types.CommandBuffer, comptime T: type, data: *const T) void {
        self.pipeline.pushConstants(cmd, T, data);
    }

    /// Dispatch
    pub fn dispatch(self: Self, cmd: types.CommandBuffer, x: u32, y: u32, z: u32) void {
        self.pipeline.dispatch(cmd, x, y, z);
    }

    /// Get the raw pipeline handle (for advanced use)
    pub fn getHandle(self: Self) types.Pipeline {
        return self.pipeline.pipeline;
    }

    /// Get the pipeline layout
    pub fn getLayout(self: Self) types.PipelineLayout {
        return self.pipeline.layout;
    }

    /// Pause file watching
    pub fn pauseWatching(self: *Self) void {
        self.watcher.pause();
    }

    /// Resume file watching
    pub fn resumeWatching(self: *Self) void {
        self.watcher.unpause();
    }

    /// Check if watching is paused
    pub fn isWatchingPaused(self: Self) bool {
        return self.watcher.paused;
    }

    /// Get reload statistics
    pub fn getStats(self: Self) struct {
        reload_count: u32,
        last_reload_success: bool,
        files_watched: usize,
    } {
        return .{
            .reload_count = self.reload_count,
            .last_reload_success = self.last_reload_success,
            .files_watched = self.watcher.entries.items.len,
        };
    }

    /// Clean up
    pub fn deinit(self: *Self) void {
        self.watcher.deinit();
        self.pipeline.deinit();
        self.* = undefined;
    }
};

test {
    _ = @import("hot_pipeline_test.zig");
}
