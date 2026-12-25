// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! GPU Compute Profiling
//!
//! High-level profiling utilities for compute shaders including:
//! - Timestamp-based profiling with statistical analysis
//! - Compute shader invocation counts
//! - Bandwidth and throughput calculations
//! - Multi-dispatch profiling sessions
//!
//! ## Example
//!
//! ```zig
//! // enable_statistics needs a context with this feature
//! var ctx = try vulkan.Context.init(allocator, .{ .features = .{ .pipeline_statistics = true } });
//! var profiler = try vulkan.ComputeProfiler.init(&ctx, allocator, .{ .enable_statistics = true });
//! defer profiler.deinit();
//!
//! // While recording a command buffer
//! profiler.reset(cmd);
//! profiler.beginRegion(cmd, "matrix_multiply");
//! dispatcher.dispatch1D(cmd, pipeline, element_count, descriptor_set);
//! profiler.endRegion(cmd, "matrix_multiply");
//!
//! // After submission and wait
//! const results = try profiler.getResults();
//! defer allocator.free(results);
//! for (results) |result| {
//!     std.debug.print("{s}: {d:.2} ms\n", .{ result.name, result.duration_ms });
//! }
//! ```

const std = @import("std");
const types = @import("../vk/types.zig");
const loader = @import("../vk/loader.zig");
const err = @import("../vk/error.zig");
const Context = @import("context.zig").Context;
const command = @import("command.zig");

/// Profiling options
pub const ProfilerOptions = struct {
    /// Enable timestamp queries
    enable_timestamps: bool = true,
    /// Enable pipeline statistics
    enable_statistics: bool = false,
    /// Maximum number of regions to track
    max_regions: u32 = 64,
};

/// A single profiled region
pub const ProfileRegion = struct {
    /// Region name
    name: []const u8,
    /// Whether this region has a statistics query
    has_statistics: bool = false,
    /// Whether its duration is in the history
    in_history: bool = false,
    /// Whether this region has been completed
    completed: bool = false,
    /// Optional memory transfer size for bandwidth calculation
    bytes_transferred: u64 = 0,
    /// Number of work items dispatched
    work_items: u64 = 0,
};

/// Profiling result for a single region
pub const ProfileResult = struct {
    /// Region name, valid until the next `ComputeProfiler.reset`
    name: []const u8,
    /// Duration in nanoseconds, 0 without timestamps
    duration_ns: u64,
    /// Duration in milliseconds
    duration_ms: f64,
    /// Estimated bandwidth in GB/s (if bytes_transferred was set)
    bandwidth_gbps: ?f64 = null,
    /// Work items per second
    throughput: ?f64 = null,
    /// Pipeline statistics (if enabled)
    statistics: ?command.PipelineStatistics = null,
};

/// Statistical summary of multiple runs
pub const ProfileStats = struct {
    /// Region name
    name: []const u8,
    /// Number of samples
    sample_count: u32,
    /// Minimum duration in nanoseconds
    min_ns: u64,
    /// Maximum duration in nanoseconds
    max_ns: u64,
    /// Average duration in nanoseconds
    avg_ns: u64,
    /// Standard deviation in nanoseconds
    std_dev_ns: f64,
    /// Median duration in nanoseconds
    median_ns: u64,

    /// Get average in milliseconds
    pub fn avgMs(self: ProfileStats) f64 {
        return @as(f64, @floatFromInt(self.avg_ns)) / 1_000_000.0;
    }

    /// Get min in milliseconds
    pub fn minMs(self: ProfileStats) f64 {
        return @as(f64, @floatFromInt(self.min_ns)) / 1_000_000.0;
    }

    /// Get max in milliseconds
    pub fn maxMs(self: ProfileStats) f64 {
        return @as(f64, @floatFromInt(self.max_ns)) / 1_000_000.0;
    }
};

/// Compute shader profiler
///
/// Regions may nest. A device counts for one statistics query at a time, so
/// only the outer region of a nest has statistics.
pub const ComputeProfiler = struct {
    ctx: *Context,
    allocator: std.mem.Allocator,
    options: ProfilerOptions,

    /// Timestamp query pool; region i uses queries 2i and 2i + 1
    timestamp_pool: ?command.TimestampQuery = null,
    /// Statistics query pool; region i uses query i
    stats_pool: ?command.PipelineStatisticsQuery = null,

    /// Tracked regions, which own their names
    regions: std.ArrayListUnmanaged(ProfileRegion) = .empty,

    /// Historical data for statistics, owns its keys
    history: std.StringHashMapUnmanaged(std.ArrayListUnmanaged(u64)) = .empty,

    const Self = @This();

    /// Initialize a new profiler. Statistics need a context with
    /// `Options.features.pipeline_statistics`.
    pub fn init(ctx: *Context, allocator: std.mem.Allocator, options: ProfilerOptions) err.Error!Self {
        if (options.max_regions == 0 or options.max_regions > std.math.maxInt(u32) / 2) return err.Error.InvalidArgument;
        var self = Self{ .ctx = ctx, .allocator = allocator, .options = options };
        errdefer self.deinit();
        self.regions.ensureTotalCapacityPrecise(allocator, options.max_regions) catch return err.Error.OutOfHostMemory;
        if (options.enable_timestamps) {
            self.timestamp_pool = try command.TimestampQuery.init(ctx, options.max_regions * 2);
        }
        if (options.enable_statistics) {
            self.stats_pool = try command.PipelineStatisticsQuery.init(ctx, options.max_regions, .computeOnly());
        }
        return self;
    }

    /// Deinitialize the profiler
    pub fn deinit(self: *Self) void {
        if (self.timestamp_pool) |*pool| pool.deinit();
        if (self.stats_pool) |*pool| pool.deinit();
        self.clearRegions();
        self.regions.deinit(self.allocator);

        var history_iter = self.history.iterator();
        while (history_iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.allocator);
        }
        self.history.deinit(self.allocator);
        self.* = undefined;
    }

    /// Record the reset that has to come before the first region, and before
    /// each new iteration. Must be outside of any region.
    pub fn reset(self: *Self, cmd: types.CommandBuffer) void {
        self.clearRegions();
        if (self.timestamp_pool) |pool| pool.reset(cmd, 0, self.options.max_regions * 2);
        if (self.stats_pool) |pool| pool.reset(cmd, 0, self.options.max_regions);
    }

    fn clearRegions(self: *Self) void {
        for (self.regions.items) |region| self.allocator.free(region.name);
        self.regions.clearRetainingCapacity();
    }

    /// Begin a profiled region
    pub fn beginRegion(self: *Self, cmd: types.CommandBuffer, name: []const u8) void {
        self.beginRegionWithInfo(cmd, name, 0, 0);
    }

    /// Begin a profiled region with additional info. Beyond
    /// `ProfilerOptions.max_regions` it only logs a warning.
    pub fn beginRegionWithInfo(
        self: *Self,
        cmd: types.CommandBuffer,
        name: []const u8,
        bytes_transferred: u64,
        work_items: u64,
    ) void {
        const index: u32 = @intCast(self.regions.items.len);
        if (index >= self.options.max_regions) {
            std.log.warn("ComputeProfiler: no room for region '{s}'", .{name});
            return;
        }
        const owned_name = self.allocator.dupe(u8, name) catch {
            std.log.warn("ComputeProfiler: no memory for region '{s}'", .{name});
            return;
        };
        const is_outer = for (self.regions.items) |region| {
            if (!region.completed) break false;
        } else true;
        self.regions.appendAssumeCapacity(.{
            .name = owned_name,
            .has_statistics = is_outer and self.stats_pool != null,
            .bytes_transferred = bytes_transferred,
            .work_items = work_items,
        });
        // Once everything before has finished, whatever stage it used.
        if (self.timestamp_pool) |pool| pool.writeTimestamp(cmd, .{ .bottom_of_pipe = true }, index * 2);
        if (self.regions.items[index].has_statistics) self.stats_pool.?.begin(cmd, index);
    }

    /// End the region of this name that began last
    pub fn endRegion(self: *Self, cmd: types.CommandBuffer, name: []const u8) void {
        var index = self.regions.items.len;
        while (index > 0) {
            index -= 1;
            const region = &self.regions.items[index];
            if (region.completed or !std.mem.eql(u8, region.name, name)) continue;
            if (region.has_statistics) self.stats_pool.?.end(cmd, @intCast(index));
            if (self.timestamp_pool) |pool| pool.writeTimestamp(cmd, .{ .bottom_of_pipe = true }, @intCast(index * 2 + 1));
            region.completed = true;
            return;
        }
        std.log.warn("ComputeProfiler: region '{s}' was not begun", .{name});
    }

    /// Get the results of all completed regions, in the order in which they
    /// began. Call this after the device has finished the commands, or it
    /// waits, forever if they were never submitted. The caller frees the slice
    /// with the profiler's allocator.
    pub fn getResults(self: *Self) err.Error![]ProfileResult {
        var results: std.ArrayListUnmanaged(ProfileResult) = .empty;
        errdefer results.deinit(self.allocator);
        for (self.regions.items, 0..) |*region, i| {
            if (!region.completed) continue;
            const result = try self.regionResult(region.*, @intCast(i));
            results.append(self.allocator, result) catch return err.Error.OutOfHostMemory;
            if (self.timestamp_pool != null and !region.in_history) {
                try self.updateHistory(region.name, result.duration_ns);
                region.in_history = true;
            }
        }
        return results.toOwnedSlice(self.allocator) catch err.Error.OutOfHostMemory;
    }

    fn regionResult(self: *Self, region: ProfileRegion, index: u32) err.Error!ProfileResult {
        const elapsed = if (self.timestamp_pool) |pool|
            try pool.getElapsedNs(self.allocator, index * 2, index * 2 + 1)
        else
            0;
        return .{
            .name = region.name,
            .duration_ns = elapsed,
            .duration_ms = @as(f64, @floatFromInt(elapsed)) / 1_000_000.0,
            // Bytes per nanosecond are gigabytes per second.
            .bandwidth_gbps = perNanosecond(region.bytes_transferred, elapsed),
            .throughput = if (perNanosecond(region.work_items, elapsed)) |rate| rate * std.time.ns_per_s else null,
            .statistics = if (region.has_statistics) try self.stats_pool.?.getStatistics(self.allocator, index) else null,
        };
    }

    fn perNanosecond(amount: u64, elapsed_ns: u64) ?f64 {
        if (amount == 0 or elapsed_ns == 0) return null;
        return @as(f64, @floatFromInt(amount)) / @as(f64, @floatFromInt(elapsed_ns));
    }

    fn updateHistory(self: *Self, name: []const u8, duration_ns: u64) err.Error!void {
        self.appendHistory(name, duration_ns) catch return err.Error.OutOfHostMemory;
    }

    fn appendHistory(self: *Self, name: []const u8, duration_ns: u64) std.mem.Allocator.Error!void {
        if (self.history.getPtr(name)) |samples| return samples.append(self.allocator, duration_ns);
        try self.history.ensureUnusedCapacity(self.allocator, 1);
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);
        var samples: std.ArrayListUnmanaged(u64) = .empty;
        try samples.append(self.allocator, duration_ns);
        self.history.putAssumeCapacity(key, samples);
    }

    /// Get statistical summary for a region, over all `getResults` so far
    pub fn getStats(self: Self, name: []const u8) ?ProfileStats {
        const history_list = self.history.get(name) orelse return null;
        if (history_list.items.len == 0) return null;

        const samples = history_list.items;
        const n = samples.len;

        // Calculate min, max, sum
        var min_val: u64 = std.math.maxInt(u64);
        var max_val: u64 = 0;
        var sum: u128 = 0;

        for (samples) |s| {
            if (s < min_val) min_val = s;
            if (s > max_val) max_val = s;
            sum += s;
        }

        const avg = @as(u64, @intCast(sum / n));

        // Calculate standard deviation
        var variance_sum: f64 = 0;
        for (samples) |s| {
            const diff = @as(f64, @floatFromInt(s)) - @as(f64, @floatFromInt(avg));
            variance_sum += diff * diff;
        }
        const std_dev = @sqrt(variance_sum / @as(f64, @floatFromInt(n)));

        // Calculate median (need sorted copy)
        const sorted = self.allocator.dupe(u64, samples) catch return null;
        defer self.allocator.free(sorted);
        std.mem.sortUnstable(u64, sorted, {}, std.sort.asc(u64));

        const median = if (n % 2 == 0)
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2
        else
            sorted[n / 2];

        return ProfileStats{
            .name = name,
            .sample_count = @intCast(n),
            .min_ns = min_val,
            .max_ns = max_val,
            .avg_ns = avg,
            .std_dev_ns = std_dev,
            .median_ns = median,
        };
    }

    /// Print profiling summary
    pub fn printSummary(self: *Self, writer: anytype) !void {
        try writer.print("\n=== Compute Profiling Summary ===\n\n", .{});

        const results = try self.getResults();
        defer self.allocator.free(results);

        for (results) |result| {
            try writer.print("{s}:\n", .{result.name});
            try writer.print("  Duration: {d:.3} ms ({} ns)\n", .{ result.duration_ms, result.duration_ns });

            if (result.bandwidth_gbps) |bw| {
                try writer.print("  Bandwidth: {d:.2} GB/s\n", .{bw});
            }
            if (result.throughput) |tp| {
                try writer.print("  Throughput: {e:.2} items/s\n", .{tp});
            }
            if (result.statistics) |stats| {
                try writer.print("  Compute invocations: {}\n", .{stats.compute_shader_invocations});
            }

            // Print historical stats if available
            if (self.getStats(result.name)) |stats| {
                try writer.print("  Stats ({} samples): avg={d:.3}ms, min={d:.3}ms, max={d:.3}ms, stddev={d:.3}ms\n", .{
                    stats.sample_count,
                    stats.avgMs(),
                    stats.minMs(),
                    stats.maxMs(),
                    stats.std_dev_ns / 1_000_000.0,
                });
            }
            try writer.print("\n", .{});
        }
    }
};

/// Lightweight profiling scope using RAII pattern
pub const ProfileScope = struct {
    profiler: *ComputeProfiler,
    cmd: types.CommandBuffer,
    name: []const u8,

    const Self = @This();

    pub fn init(profiler: *ComputeProfiler, cmd: types.CommandBuffer, name: []const u8) Self {
        profiler.beginRegion(cmd, name);
        return .{
            .profiler = profiler,
            .cmd = cmd,
            .name = name,
        };
    }

    pub fn deinit(self: Self) void {
        self.profiler.endRegion(self.cmd, self.name);
    }
};

// =============================================================================
// Tests
// =============================================================================

test "ProfileStats calculations" {
    const stats = ProfileStats{
        .name = "test",
        .sample_count = 5,
        .min_ns = 1_000_000, // 1ms
        .max_ns = 5_000_000, // 5ms
        .avg_ns = 3_000_000, // 3ms
        .std_dev_ns = 1_414_213.56,
        .median_ns = 3_000_000,
    };

    try std.testing.expectApproxEqAbs(@as(f64, 3.0), stats.avgMs(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), stats.minMs(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), stats.maxMs(), 0.001);
}

test "ProfilerOptions defaults" {
    const options = ProfilerOptions{};
    try std.testing.expect(options.enable_timestamps);
    try std.testing.expect(!options.enable_statistics);
    try std.testing.expectEqual(@as(u32, 64), options.max_regions);
}

test {
    _ = @import("profiling_test.zig");
}
