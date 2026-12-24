// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Shader Variants
//!
//! Specialization constant combinations with pipeline caching.
//! Allows efficient creation and reuse of shader variants with different
//! specialization constant values.
//!
//! Features:
//! - Type-safe specialization constant definitions
//! - Automatic pipeline variant caching
//! - Lazy compilation, or `precompile`
//! - Variant usage statistics

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("../compute/context.zig").Context;

/// Specialization constant type
pub const SpecType = enum {
    bool_type,
    int32,
    uint32,
    float32,
};

/// Specialization constant definition
pub const SpecConstantDef = struct {
    /// `constant_id` in the shader
    id: u32,
    name: []const u8,
    spec_type: SpecType,
    default_value: SpecValue,
};

/// Specialization constant value
pub const SpecValue = union(SpecType) {
    bool_type: bool,
    int32: i32,
    uint32: u32,
    float32: f32,

    pub fn toBytes(self: SpecValue) [4]u8 {
        return switch (self) {
            .bool_type => |v| std.mem.toBytes(@as(u32, if (v) 1 else 0)),
            .int32 => |v| std.mem.toBytes(v),
            .uint32 => |v| std.mem.toBytes(v),
            .float32 => |v| std.mem.toBytes(v),
        };
    }

    pub fn getSize(self: SpecValue) usize {
        return switch (self) {
            .bool_type => @sizeOf(u32), // VK_TRUE/VK_FALSE are u32
            .int32 => @sizeOf(i32),
            .uint32 => @sizeOf(u32),
            .float32 => @sizeOf(f32),
        };
    }
};

/// Cached pipeline variant
pub const PipelineVariant = struct {
    pipeline: types.Pipeline,
    use_count: u64 = 0,
    last_used_frame: u64 = 0,
};

/// Shader variant manager for a single shader
///
/// The shader module and the layout stay the caller's and must outlive it.
pub const ShaderVariantManager = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,
    /// Owns the entry point and the constants
    arena: std.heap.ArenaAllocator,

    shader_module: types.ShaderModule,
    entry_point: [:0]const u8,
    layout: types.PipelineLayout,

    /// Specialization constant definitions
    constants: []const SpecConstantDef,
    /// Where each constant is in the specialization data
    map_entries: []const types.SpecializationMapEntry,
    default_values: []const SpecValue,

    /// Cached variants by their complete specialization data
    variants: std.StringArrayHashMapUnmanaged(PipelineVariant) = .empty,

    /// Statistics
    total_compilations: u64 = 0,
    cache_hits: u64 = 0,
    current_frame: u64 = 0,

    /// Bytes of one constant; all types of `SpecType` have this size
    const value_size = 4;

    /// Copies `entry_point` and `constants`. Returns InvalidArgument if two
    /// constants have the same id or a default is not of the declared type.
    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *Context,
        shader_module: types.ShaderModule,
        entry_point: []const u8,
        layout: types.PipelineLayout,
        constants: []const SpecConstantDef,
    ) !Self {
        for (constants, 0..) |constant, i| {
            if (constant.default_value != constant.spec_type) return err.Error.InvalidArgument;
            for (constants[0..i]) |other| if (other.id == constant.id) return err.Error.InvalidArgument;
        }
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const owned = try arena.allocator().dupe(SpecConstantDef, constants);
        const map_entries = try arena.allocator().alloc(types.SpecializationMapEntry, constants.len);
        const default_values = try arena.allocator().alloc(SpecValue, constants.len);
        for (owned, map_entries, default_values, 0..) |*constant, *entry, *default, i| {
            constant.name = try arena.allocator().dupe(u8, constant.name);
            entry.* = .{ .constant_id = constant.id, .offset = @intCast(i * value_size), .size = value_size };
            default.* = constant.default_value;
        }
        const owned_entry = try arena.allocator().dupeZ(u8, entry_point);
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .arena = arena,
            .shader_module = shader_module,
            .entry_point = owned_entry,
            .layout = layout,
            .constants = owned,
            .map_entries = map_entries,
            .default_values = default_values,
        };
    }

    /// Destroys all variants, which the device must not be using.
    pub fn deinit(self: *Self) void {
        while (self.variants.count() > 0) self.destroyVariant(self.variants.count() - 1);
        self.variants.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    fn destroyVariant(self: *Self, index: usize) void {
        const key = self.variants.keys()[index];
        self.ctx.device_dispatch.vkDestroyPipeline.?(self.ctx.device, self.variants.values()[index].pipeline, null);
        self.variants.swapRemoveAt(index);
        self.allocator.free(key);
    }

    /// Get or create a variant with the given specialization values, in the
    /// order of the constants. Constants without a value keep their default.
    /// Returns InvalidArgument for too many values or one of the wrong type.
    pub fn getVariant(self: *Self, values: []const SpecValue) !types.Pipeline {
        const data = try self.specializationData(values);
        errdefer self.allocator.free(data);

        if (self.variants.getPtr(data)) |variant| {
            self.allocator.free(data);
            variant.use_count += 1;
            variant.last_used_frame = self.current_frame;
            self.cache_hits += 1;
            return variant.pipeline;
        }

        try self.variants.ensureUnusedCapacity(self.allocator, 1);
        const pipe = try self.compilePipeline(data);
        self.variants.putAssumeCapacityNoClobber(data, .{
            .pipeline = pipe,
            .use_count = 1,
            .last_used_frame = self.current_frame,
        });
        self.total_compilations += 1;
        return pipe;
    }

    /// Get default variant
    pub fn getDefault(self: *Self) !types.Pipeline {
        return self.getVariant(&.{});
    }

    /// Pre-compile a set of variants
    pub fn precompile(self: *Self, variant_sets: []const []const SpecValue) !void {
        for (variant_sets) |values| {
            _ = try self.getVariant(values);
        }
    }

    /// Advance frame counter (for LRU tracking)
    pub fn advanceFrame(self: *Self) void {
        self.current_frame += 1;
    }

    /// Destroy the variants that nobody asked for in the last `max_age`
    /// frames, and return their number. The device must have finished with
    /// them, so `max_age` should exceed the number of frames in flight.
    pub fn evictUnused(self: *Self, max_age: u64) u32 {
        var evicted: u32 = 0;
        var index: usize = self.variants.count();
        while (index > 0) {
            index -= 1;
            if (self.current_frame - self.variants.values()[index].last_used_frame <= max_age) continue;
            // Moves the last variant here, which has been looked at.
            self.destroyVariant(index);
            evicted += 1;
        }
        return evicted;
    }

    fn specializationData(self: *Self, values: []const SpecValue) ![]u8 {
        if (values.len > self.constants.len) return err.Error.InvalidArgument;
        for (values, self.constants[0..values.len]) |value, constant| {
            if (value != constant.spec_type) return err.Error.InvalidArgument;
        }
        const data = try self.allocator.alloc(u8, self.constants.len * value_size);
        for (self.default_values, 0..) |default, i| {
            const value = if (i < values.len) values[i] else default;
            data[i * value_size ..][0..value_size].* = value.toBytes();
        }
        return data;
    }

    fn compilePipeline(self: *Self, data: []const u8) err.Error!types.Pipeline {
        const spec_info = types.SpecializationInfo{
            .map_entry_count = @intCast(self.map_entries.len),
            .p_map_entries = self.map_entries.ptr,
            .data_size = data.len,
            .p_data = data.ptr,
        };
        const create_info = types.ComputePipelineCreateInfo{
            .stage = .{
                .stage = .{ .compute = true },
                .module = self.shader_module,
                .p_name = self.entry_point.ptr,
                .p_specialization_info = &spec_info,
            },
            .layout = self.layout,
        };
        var pipe: types.Pipeline = undefined;
        const result = self.ctx.device_dispatch.vkCreateComputePipelines.?(
            self.ctx.device,
            null,
            1,
            @ptrCast(&create_info),
            null,
            @ptrCast(&pipe),
        );
        if (result != .success) return err.fromVkResult(result);
        return pipe;
    }

    /// Get statistics
    pub fn getStats(self: Self) struct {
        variant_count: usize,
        total_compilations: u64,
        cache_hits: u64,
        hit_rate: f32,
    } {
        const total = self.total_compilations + self.cache_hits;
        return .{
            .variant_count = self.variants.count(),
            .total_compilations = self.total_compilations,
            .cache_hits = self.cache_hits,
            .hit_rate = if (total > 0) @as(f32, @floatFromInt(self.cache_hits)) / @as(f32, @floatFromInt(total)) else 0.0,
        };
    }
};

/// Builder for creating variant managers
pub const VariantBuilder = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    constants: std.ArrayListUnmanaged(SpecConstantDef),

    pub fn init(allocator: std.mem.Allocator) Self {
        return .{
            .allocator = allocator,
            .constants = .empty,
        };
    }

    pub fn deinit(self: *Self) void {
        self.constants.deinit(self.allocator);
    }

    /// Add a boolean constant
    pub fn addBool(self: *Self, id: u32, name: []const u8, default: bool) !*Self {
        try self.constants.append(self.allocator, .{
            .id = id,
            .name = name,
            .spec_type = .bool_type,
            .default_value = .{ .bool_type = default },
        });
        return self;
    }

    /// Add an integer constant
    pub fn addInt(self: *Self, id: u32, name: []const u8, default: i32) !*Self {
        try self.constants.append(self.allocator, .{
            .id = id,
            .name = name,
            .spec_type = .int32,
            .default_value = .{ .int32 = default },
        });
        return self;
    }

    /// Add an unsigned integer constant
    pub fn addUint(self: *Self, id: u32, name: []const u8, default: u32) !*Self {
        try self.constants.append(self.allocator, .{
            .id = id,
            .name = name,
            .spec_type = .uint32,
            .default_value = .{ .uint32 = default },
        });
        return self;
    }

    /// Add a float constant
    pub fn addFloat(self: *Self, id: u32, name: []const u8, default: f32) !*Self {
        try self.constants.append(self.allocator, .{
            .id = id,
            .name = name,
            .spec_type = .float32,
            .default_value = .{ .float32 = default },
        });
        return self;
    }

    /// Build the variant manager, which copies the constants
    pub fn build(
        self: *Self,
        ctx: *Context,
        shader_module: types.ShaderModule,
        entry_point: []const u8,
        layout: types.PipelineLayout,
    ) !ShaderVariantManager {
        return ShaderVariantManager.init(
            self.allocator,
            ctx,
            shader_module,
            entry_point,
            layout,
            self.constants.items,
        );
    }
};

/// Multi-shader variant system
pub const VariantSystem = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,
    /// Owns its keys
    managers: std.StringArrayHashMapUnmanaged(ShaderVariantManager) = .empty,

    pub fn init(allocator: std.mem.Allocator, ctx: *Context) Self {
        return .{ .allocator = allocator, .ctx = ctx };
    }

    pub fn deinit(self: *Self) void {
        for (self.managers.keys(), self.managers.values()) |name, *manager| {
            manager.deinit();
            self.allocator.free(name);
        }
        self.managers.deinit(self.allocator);
        self.* = undefined;
    }

    /// Register a shader with variants. Each name can be used once.
    pub fn registerShader(
        self: *Self,
        name: []const u8,
        shader_module: types.ShaderModule,
        entry_point: []const u8,
        layout: types.PipelineLayout,
        constants: []const SpecConstantDef,
    ) !void {
        if (self.managers.contains(name)) return error.ShaderAlreadyRegistered;
        try self.managers.ensureUnusedCapacity(self.allocator, 1);
        const owned_name = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(owned_name);
        self.managers.putAssumeCapacityNoClobber(owned_name, try ShaderVariantManager.init(
            self.allocator,
            self.ctx,
            shader_module,
            entry_point,
            layout,
            constants,
        ));
    }

    /// Get variant for a registered shader
    pub fn getVariant(self: *Self, shader_name: []const u8, values: []const SpecValue) !types.Pipeline {
        const manager = self.managers.getPtr(shader_name) orelse return error.ShaderNotFound;
        return manager.getVariant(values);
    }

    /// Get default variant
    pub fn getDefault(self: *Self, shader_name: []const u8) !types.Pipeline {
        const manager = self.managers.getPtr(shader_name) orelse return error.ShaderNotFound;
        return manager.getDefault();
    }

    /// Advance frame for all managers
    pub fn advanceFrame(self: *Self) void {
        for (self.managers.values()) |*manager| manager.advanceFrame();
    }

    /// Evict unused variants from all managers
    pub fn evictUnused(self: *Self, max_age: u64) u32 {
        var total: u32 = 0;
        for (self.managers.values()) |*manager| total += manager.evictUnused(max_age);
        return total;
    }

    /// Get total statistics
    pub fn getStats(self: Self) struct {
        shader_count: usize,
        total_variants: usize,
        total_compilations: u64,
        total_cache_hits: u64,
    } {
        var total_variants: usize = 0;
        var total_compilations: u64 = 0;
        var total_cache_hits: u64 = 0;

        for (self.managers.values()) |manager| {
            const stats = manager.getStats();
            total_variants += stats.variant_count;
            total_compilations += stats.total_compilations;
            total_cache_hits += stats.cache_hits;
        }

        return .{
            .shader_count = self.managers.count(),
            .total_variants = total_variants,
            .total_compilations = total_compilations,
            .total_cache_hits = total_cache_hits,
        };
    }
};

// Tests
test {
    _ = @import("variants_test.zig");
}

test "SpecValue toBytes" {
    const bool_val = SpecValue{ .bool_type = true };
    const bytes = bool_val.toBytes();
    try std.testing.expectEqual(@as(u32, 1), std.mem.bytesToValue(u32, &bytes));

    const int_val = SpecValue{ .int32 = -42 };
    const int_bytes = int_val.toBytes();
    try std.testing.expectEqual(@as(i32, -42), std.mem.bytesToValue(i32, &int_bytes));
}

test "VariantBuilder" {
    var builder = VariantBuilder.init(std.testing.allocator);
    defer builder.deinit();

    _ = try builder.addBool(0, "USE_FAST_PATH", true);
    _ = try builder.addUint(1, "WORKGROUP_SIZE", 64);
    _ = try builder.addFloat(2, "THRESHOLD", 0.5);

    try std.testing.expectEqual(@as(usize, 3), builder.constants.items.len);
}
