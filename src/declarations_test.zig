// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Refers to every public declaration, so that none is broken unnoticed.
//!
//! Zig compiles a function only when something refers to it, and
//! `std.testing.refAllDecls` refers to the first level alone. A generic function
//! compiles only when it is called, which this walk cannot do: such a function
//! has to be in `tested_generics`, and a function that returns a type needs an
//! instance in `instances`, whose declarations are walked too.

const std = @import("std");
const vulkan = @import("lib.zig");
const recovery = @import("util/error_recovery.zig");

const testing = std.testing;
const observability = vulkan.observability;

/// Generic functions that a unit test calls, by the path of the declaration.
/// Add a name only together with such a test. An alias needs its own name.
const tested_generics = [_][]const u8{
    // error_recovery_test.zig and generics_test.zig
    "lib.logError",
    "lib.logVkError",
    "vk.mod.logError",
    "vk.mod.logVkError",
    "vk.error.logError",
    "vk.error.logVkError",
    "vk.error.checkAllowing",
    "lib.withDeviceRecovery",
    "lib.withDeviceRecoverySimple",
    "util.mod.withDeviceRecovery",
    "util.mod.withDeviceRecoverySimple",
    "util.error_recovery.withDeviceRecovery",
    "util.error_recovery.withDeviceRecoverySimple",
    "util.error_recovery.retry",
    "util.error_recovery.DeviceLostChecker.check",
    "util.error_recovery.DeviceLostChecker.checkCatch",
    "util.error_recovery.DeviceLostHandler.execute",
    "util.error_recovery.ErrorCollector.printSummary",
    // debug_labels.zig, reflection.zig, resource_aliasing.zig, pooled_allocator.zig
    "util.debug_labels.frameLabel",
    "util.debug_labels.timedLabel",
    "util.reflection.ShaderReflection.printSummary",
    "util.resource_aliasing.AliasingPool.printSummary",
    "util.pooled_allocator.Suballocation.getMappedSlice",
    // observability
    "observability.startClientSpan",
    "observability.startServerSpan",
    // compute
    "compute.buffer.Buffer.readSlice",
    "compute.buffer.Buffer.writeSlice",
    "compute.buffer.PooledBuffer.readSlice",
    "compute.buffer.PooledBuffer.writeSlice",
    "compute.dispatch.ComputeDispatcher.dispatch1DWithPushConstants",
    "compute.extensions.printCapabilitiesSummary",
    "compute.extensions.MemoryBudgetMonitor.MemoryStatus.format",
    "compute.graph.ComputeGraph.debugPrint",
    "compute.graph_profiler.ProfileResults.print",
    "compute.hot_pipeline.HotReloadablePipeline.pushConstants",
    "compute.multi_device.MultiDeviceContext.printSummary",
    "compute.pipeline.ComputePipeline.pushConstants",
    "compute.profiling.ComputeProfiler.printSummary",
};

/// An instance of each generic type
const instances = [_]type{
    recovery.ResourceGuard(u32),
    recovery.AutoUnregister(u32),
    recovery.ScopeGuard(u32),
    recovery.ResultWithContext(u32),
};

const Walk = struct {
    tested: []const []const u8,
    instances: []const type,
    visited: []const type = &.{},
    /// Generic functions that were found
    generics: []const []const u8 = &.{},
    /// Those of them that are not in `tested` or `instances`
    untested: []const []const u8 = &.{},

    /// Refers to every public declaration of `T` and of the types it declares.
    fn all(comptime walk: *Walk, comptime T: type) void {
        if (isForeign(T)) return;
        for (walk.visited) |seen| if (seen == T) return;
        walk.visited = walk.visited ++ &[_]type{T};
        for (std.meta.declarations(T)) |decl| {
            const Decl = @TypeOf(@field(T, decl.name));
            if (Decl == type) {
                walk.nested(@field(T, decl.name));
                continue;
            }
            _ = &@field(T, decl.name);
            if (@typeInfo(Decl) == .@"fn") walk.function(@typeName(T) ++ "." ++ decl.name, @typeInfo(Decl).@"fn");
        }
    }

    fn nested(comptime walk: *Walk, comptime T: type) void {
        switch (@typeInfo(T)) {
            .@"struct", .@"enum", .@"union", .@"opaque" => walk.all(T),
            else => {},
        }
    }

    fn function(comptime walk: *Walk, comptime path: []const u8, comptime info: std.builtin.Type.Fn) void {
        const returns_type = info.return_type == type;
        if (!info.is_generic and !returns_type) return;
        walk.generics = walk.generics ++ &[_][]const u8{path};
        if (returns_type) {
            for (walk.instances) |Instance| if (std.mem.startsWith(u8, @typeName(Instance), path ++ "(")) return;
        } else {
            for (walk.tested) |name| if (std.mem.eql(u8, name, path)) return;
        }
        walk.untested = walk.untested ++ &[_][]const u8{path};
    }
};

/// Types of the standard library and of otel, which have tests of their own.
fn isForeign(comptime T: type) bool {
    if (observability.enabled) {
        if (T == observability.Span) return true;
        // Its init does not compile with otel 0.1.32, whose config.resolve
        // does not. Remove this line with the first version that is repaired.
        if (T == vulkan.observability_init) return true;
    }
    const name = @typeName(T);
    return std.mem.startsWith(u8, name, "std.") or std.mem.startsWith(u8, name, "builtin.") or T == std;
}

fn contains(comptime names: []const []const u8, comptime wanted: []const u8) bool {
    for (names) |name| if (std.mem.eql(u8, name, wanted)) return true;
    return false;
}

test "ENG-8270 every public declaration compiles" {
    comptime {
        @setEvalBranchQuota(10_000_000);
        var walk = Walk{ .tested = &tested_generics, .instances = &instances };
        walk.all(vulkan);
        for (instances) |Instance| walk.all(Instance);
        // Guards against a walk that stops early and proves nothing.
        if (walk.visited.len < 200) @compileError("the walk found too few types");
        for (walk.untested) |name| @compileError("a generic function without a test that calls it, see tested_generics: " ++ name);
        for (tested_generics) |name| if (!contains(walk.generics, name)) {
            @compileError("tested_generics names something that is not a generic function: " ++ name);
        };
    }
}

test "ENG-8270 the walk finds the generic functions" {
    const Example = struct {
        pub const Nested = struct {
            pub fn method(_: @This(), value: anytype) @TypeOf(value) {
                return value;
            }
        };
        pub fn Pair(comptime T: type) type {
            return struct {
                pub const Item = T;
                pub fn convert(comptime To: type, value: T) To {
                    return value;
                }
            };
        }
        pub fn known(comptime value: u8) u8 {
            return value;
        }
        pub fn plain(value: u8) u8 {
            return value;
        }
    };
    comptime {
        @setEvalBranchQuota(100_000);
        const path = @typeName(Example);
        var walk = Walk{ .tested = &.{path ++ ".known"}, .instances = &.{} };
        walk.all(Example);
        try testing.expectEqual(3, walk.generics.len);
        try testing.expectEqual(2, walk.untested.len);
        try testing.expect(contains(walk.untested, path ++ ".Nested.method"));
        try testing.expect(contains(walk.untested, path ++ ".Pair"));

        // The declarations of an instance count as well.
        walk = .{ .tested = &.{ path ++ ".known", path ++ ".Nested.method" }, .instances = &.{Example.Pair(u8)} };
        walk.all(Example);
        walk.all(Example.Pair(u8));
        try testing.expectEqual(1, walk.untested.len);
        try testing.expect(std.mem.endsWith(u8, walk.untested[0], "Pair(u8).convert"));
    }
}
