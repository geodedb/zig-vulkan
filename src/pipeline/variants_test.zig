// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const err = @import("../vk/error.zig");
const types = @import("../vk/types.zig");
const fake = @import("../testing/fake_commands.zig");
const Context = @import("../compute/context.zig").Context;
const variants = @import("variants.zig");

const ShaderVariantManager = variants.ShaderVariantManager;
const SpecValue = variants.SpecValue;
const testing = std.testing;
const module: types.ShaderModule = @ptrFromInt(0x100);
const layout: types.PipelineLayout = @ptrFromInt(0x200);
const constants = [_]variants.SpecConstantDef{
    .{ .id = 3, .name = "size", .spec_type = .uint32, .default_value = .{ .uint32 = 8 } },
    .{ .id = 0, .name = "scale", .spec_type = .float32, .default_value = .{ .float32 = 1 } },
};

fn expectData(expected: []const u32) !void {
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), fake.state.specialization.slice());
}

test "ENG-8270 variants have their own constants and are made once" {
    var ctx = fake.context(testing.allocator);
    var name = "main".*;
    var defs = constants;
    var manager = try ShaderVariantManager.init(testing.allocator, &ctx, module, &name, layout, &defs);
    name = "xxxx".*; // The manager has copies.
    defs[0].id = 99;

    const default = try manager.getDefault();
    try testing.expectEqualStrings("main", fake.state.entry_point.slice());
    try expectData(&.{ 8, @bitCast(@as(f32, 1)) });
    try testing.expectEqual(2, fake.state.specialization_entry_count);
    try testing.expectEqual(3, fake.state.specialization_entries[0].constant_id);
    try testing.expectEqual(0, fake.state.specialization_entries[1].constant_id);
    try testing.expectEqual(4, fake.state.specialization_entries[1].offset);

    // The defaults written out are the same variant.
    try testing.expectEqual(default, try manager.getVariant(&.{ .{ .uint32 = 8 }, .{ .float32 = 1 } }));
    const other = try manager.getVariant(&.{.{ .uint32 = 16 }});
    try testing.expect(other != default);
    try expectData(&.{ 16, @bitCast(@as(f32, 1)) });
    try manager.precompile(&.{ &.{.{ .uint32 = 16 }}, &.{.{ .uint32 = 32 }} });
    const stats = manager.getStats();
    try testing.expectEqual(3, stats.variant_count);
    try testing.expectEqual(3, stats.total_compilations);
    try testing.expectEqual(2, stats.cache_hits);

    manager.deinit();
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 variants reject values that do not fit the constants" {
    var ctx = fake.context(testing.allocator);
    const invalid = err.Error.InvalidArgument;
    var manager = try ShaderVariantManager.init(testing.allocator, &ctx, module, "main", layout, &constants);
    defer manager.deinit();
    try testing.expectError(invalid, manager.getVariant(&.{.{ .int32 = 8 }}));
    try testing.expectError(invalid, manager.getVariant(&.{ .{ .uint32 = 8 }, .{ .float32 = 1 }, .{ .uint32 = 8 } }));
    fake.state.objects_allowed = 0;
    try testing.expectError(err.Error.OutOfDeviceMemory, manager.getDefault());
    try testing.expectEqual(0, manager.getStats().variant_count);

    const twice = [_]variants.SpecConstantDef{ constants[0], constants[0] };
    try testing.expectError(invalid, ShaderVariantManager.init(testing.allocator, &ctx, module, "main", layout, &twice));
    const wrong = [_]variants.SpecConstantDef{.{ .id = 0, .name = "a", .spec_type = .bool_type, .default_value = .{ .uint32 = 1 } }};
    try testing.expectError(invalid, ShaderVariantManager.init(testing.allocator, &ctx, module, "main", layout, &wrong));
}

test "ENG-8270 eviction destroys only the variants out of use" {
    var ctx = fake.context(testing.allocator);
    var manager = try ShaderVariantManager.init(testing.allocator, &ctx, module, "main", layout, &constants);
    defer manager.deinit();
    for ([_]u32{ 1, 2, 3, 4 }) |size| _ = try manager.getVariant(&.{.{ .uint32 = size }});
    for (0..3) |_| manager.advanceFrame();
    const kept = try manager.getVariant(&.{.{ .uint32 = 2 }});
    try testing.expectEqual(0, manager.evictUnused(3));
    try testing.expectEqual(3, manager.evictUnused(2));
    try testing.expectEqual(1, fake.state.objects_live);
    try testing.expectEqual(kept, try manager.getVariant(&.{.{ .uint32 = 2 }}));
}

fn useVariants(allocator: std.mem.Allocator, ctx: *Context) !void {
    var system = variants.VariantSystem.init(allocator, ctx);
    defer system.deinit();
    try system.registerShader("add", module, "main", layout, &constants);
    try testing.expectError(error.ShaderAlreadyRegistered, system.registerShader("add", module, "main", layout, &constants));
    _ = try system.getVariant("add", &.{});
    _ = try system.getVariant("add", &.{.{ .uint32 = 5 }});
}

test "ENG-8270 variants leak nothing when memory runs out" {
    var ctx = fake.context(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, useVariants, .{&ctx});
    try testing.expectEqual(0, fake.state.objects_live);
}

test "ENG-8270 a variant system keeps shaders apart" {
    var ctx = fake.context(testing.allocator);
    var system = variants.VariantSystem.init(testing.allocator, &ctx);
    defer system.deinit();
    try system.registerShader("a", module, "main", layout, &constants);
    try system.registerShader("b", module, "other", layout, &.{});
    const a = try system.getVariant("a", &.{});
    const b = try system.getVariant("b", &.{});
    try testing.expect(a != b);
    try testing.expectEqualStrings("other", fake.state.entry_point.slice());
    try testing.expectError(error.ShaderNotFound, system.getVariant("c", &.{}));
    system.advanceFrame();
    system.advanceFrame();
    _ = try system.getVariant("b", &.{});
    try testing.expectEqual(1, system.evictUnused(1));
    _ = system.getStats();

    // What the builder makes does not depend on the builder.
    var manager = blk: {
        var builder = variants.VariantBuilder.init(testing.allocator);
        defer builder.deinit();
        _ = try builder.addUint(1, "n", 5);
        break :blk try builder.build(&ctx, module, "main", layout);
    };
    defer manager.deinit();
    _ = try manager.getDefault();
    try expectData(&.{5});
}
