// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const fake = @import("../testing/fake_commands.zig");
const err = @import("../vk/error.zig");
const ComputeProfiler = @import("profiling.zig").ComputeProfiler;

const testing = std.testing;

test "ENG-8270 nested regions have their own queries" {
    var ctx = fake.context(testing.allocator);
    ctx.options.features.pipeline_statistics = true;
    var profiler = try ComputeProfiler.init(&ctx, testing.allocator, .{ .enable_statistics = true, .max_regions = 3 });
    const cmd = fake.commandBuffer();
    profiler.reset(cmd);
    profiler.beginRegionWithInfo(cmd, "outer", 3000, 600);
    profiler.beginRegion(cmd, "inner");
    profiler.endRegion(cmd, "inner");
    profiler.endRegion(cmd, "outer");
    profiler.beginRegion(cmd, "open");
    profiler.beginRegion(cmd, "too many");
    profiler.endRegion(cmd, "unknown");

    // Only one statistics query can be active at a time.
    try fake.expectCommands(&.{
        .write_timestamp, .begin_query,     .write_timestamp, .write_timestamp,
        .end_query,       .write_timestamp, .write_timestamp, .begin_query,
    });
    for ([_]u32{ 0, 2, 3, 1, 4 }, [_]usize{ 0, 2, 3, 5, 6 }) |query, i| {
        try testing.expectEqual(query, fake.commands()[i].command.write_timestamp);
    }

    // Two nanoseconds for a tick
    @memcpy(fake.state.ticks[0..4], &[_]u64{ 1000, 1500, 1100, 1200 });
    for (0..2) |_| {
        const results = try profiler.getResults();
        defer testing.allocator.free(results);
        try testing.expectEqual(2, results.len);
        try testing.expectEqualStrings("outer", results[0].name);
        try testing.expectEqual(1000, results[0].duration_ns);
        try testing.expectApproxEqRel(3.0, results[0].bandwidth_gbps.?, 1e-9);
        try testing.expectApproxEqRel(6e8, results[0].throughput.?, 1e-9);
        try testing.expect(results[0].statistics != null);
        try testing.expectEqual(200, results[1].duration_ns);
        try testing.expectEqual(null, results[1].statistics);
        try testing.expectEqual(null, results[1].bandwidth_gbps);
    }
    // Asking twice does not count twice.
    try testing.expectEqual(1, profiler.getStats("outer").?.sample_count);
    profiler.deinit();
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 the history spans iterations" {
    var ctx = fake.context(testing.allocator);
    var profiler = try ComputeProfiler.init(&ctx, testing.allocator, .{ .max_regions = 1 });
    defer profiler.deinit();
    const cmd = fake.commandBuffer();
    for ([_]u64{ 10, 20, 60 }) |ticks| {
        profiler.reset(cmd);
        var name = "step".*;
        profiler.beginRegion(cmd, &name);
        name = "xxxx".*;
        profiler.endRegion(cmd, "step");
        fake.state.ticks[1] = ticks;
        testing.allocator.free(try profiler.getResults());
    }
    const stats = profiler.getStats("step").?;
    try testing.expectEqual(3, stats.sample_count);
    try testing.expectEqual(20, stats.min_ns);
    try testing.expectEqual(120, stats.max_ns);
    try testing.expectEqual(60, stats.avg_ns);
    try testing.expectEqual(40, stats.median_ns);

    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try profiler.printSummary(&text.writer);
    try testing.expect(std.mem.indexOf(u8, text.written(), "step:") != null);
}

test "ENG-8270 a profiler reports what it cannot do" {
    var ctx = fake.context(testing.allocator);
    const init = ComputeProfiler.init;
    try testing.expectError(err.Error.InvalidArgument, init(&ctx, testing.allocator, .{ .max_regions = 0 }));
    try testing.expectError(err.Error.FeatureNotPresent, init(&ctx, testing.allocator, .{ .enable_statistics = true }));
    try testing.expectEqual(0, fake.state.objects_live);
}
