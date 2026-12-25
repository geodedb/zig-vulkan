// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Decides which barrier a command needs before it uses a resource. Shared by
//! everything that places barriers by itself. Internal to the package.

const std = @import("std");
const types = @import("../vk/types.zig");

const Stage = types.PipelineStageFlags;
const Access = types.AccessFlags;

/// How a command uses a resource.
pub const Use = struct {
    stage: Stage,
    access: Access,

    pub fn merge(self: Use, other: Use) Use {
        return .{ .stage = either(self.stage, other.stage), .access = either(self.access, other.access) };
    }
};

/// The masks of a memory barrier.
pub const Dependency = struct {
    src: Use = .{ .stage = .{}, .access = .{} },
    dst: Use = .{ .stage = .{}, .access = .{} },

    /// A barrier that covers both.
    pub fn merge(self: Dependency, other: Dependency) Dependency {
        return .{ .src = self.src.merge(other.src), .dst = self.dst.merge(other.dst) };
    }

    pub fn isEmpty(self: Dependency) bool {
        return isNone(self.src.stage);
    }

    /// Record the barrier, if there is anything to wait for.
    pub fn record(self: Dependency, pipelineBarrier: anytype, cmd: types.CommandBuffer) bool {
        if (self.isEmpty()) return false;
        const barrier = types.MemoryBarrier{ .src_access_mask = self.src.access, .dst_access_mask = self.dst.access };
        pipelineBarrier(cmd, self.src.stage, self.dst.stage, .{}, 1, @ptrCast(&barrier), 0, null, 0, null);
        return true;
    }
};

/// What the commands so far did with one resource.
pub const AccessState = struct {
    /// The last write, or empty flags.
    write: Use = none,
    /// Reads since then. A later write has to wait for all of them.
    read_stages: Stage = .{},
    /// Where the last write is already visible.
    visible: Use = none,

    const none = Use{ .stage = .{}, .access = .{} };

    pub const Step = struct { state: AccessState, dependency: Dependency };

    /// The barrier that `use` needs, and the state after it.
    pub fn next(self: AccessState, use: Use) Step {
        return if (writes(use.access)) self.nextWrite(use) else self.nextRead(use);
    }

    fn nextRead(self: AccessState, use: Use) Step {
        var state = self;
        state.read_stages = either(self.read_stages, use.stage);
        const is_visible = contains(self.visible.stage, use.stage) and contains(self.visible.access, use.access);
        if (isNone(self.write.stage) or is_visible) return .{ .state = state, .dependency = .{} };
        // With the earlier readers in the barrier, the write becomes visible to
        // every pair of these stages and accesses, as `visible` claims.
        state.visible = self.visible.merge(use);
        return .{ .state = state, .dependency = .{ .src = self.write, .dst = state.visible } };
    }

    fn nextWrite(self: AccessState, use: Use) Step {
        return .{
            .state = .{ .write = .{ .stage = use.stage, .access = both(use.access, all_writes) } },
            // A write after reads only has to wait; it has nothing to make
            // available, so the reads do not appear in the access mask.
            .dependency = .{
                .src = .{ .stage = either(self.write.stage, self.read_stages), .access = self.write.access },
                .dst = use,
            },
        };
    }
};

const all_writes = Access{
    .shader_write = true,
    .color_attachment_write = true,
    .depth_stencil_attachment_write = true,
    .transfer_write = true,
    .host_write = true,
    .memory_write = true,
};

pub fn writes(access: Access) bool {
    return !isNone(both(access, all_writes));
}

fn bits(flags: anytype) u32 {
    return @bitCast(flags);
}

fn isNone(flags: anytype) bool {
    return bits(flags) == 0;
}

fn either(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return @bitCast(bits(a) | bits(b));
}

fn both(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return @bitCast(bits(a) & bits(b));
}

fn contains(set: anytype, subset: @TypeOf(set)) bool {
    return bits(set) & bits(subset) == bits(subset);
}

// =============================================================================
// Tests
// =============================================================================

const compute = Stage{ .compute_shader = true };
const transfer = Stage{ .transfer = true };
const shader_read = Use{ .stage = compute, .access = .{ .shader_read = true } };
const shader_write = Use{ .stage = compute, .access = .{ .shader_write = true } };
const copy_read = Use{ .stage = transfer, .access = .{ .transfer_read = true } };
const copy_write = Use{ .stage = transfer, .access = .{ .transfer_write = true } };

fn expectDependency(expected: Dependency, step: AccessState.Step) !void {
    try std.testing.expectEqual(expected, step.dependency);
}

test "ENG-8270 first use and repeated reads need no barrier" {
    const first = (AccessState{}).next(shader_read);
    try std.testing.expect(first.dependency.isEmpty());
    try std.testing.expect(first.state.next(copy_read).dependency.isEmpty());
    try std.testing.expect((AccessState{}).next(shader_write).dependency.isEmpty());
}

test "ENG-8270 each reader of a write is synchronized once" {
    const written = (AccessState{}).next(shader_write).state;
    const read = written.next(shader_read);
    try expectDependency(.{ .src = shader_write, .dst = shader_read }, read);
    try std.testing.expect(read.state.next(shader_read).dependency.isEmpty());
    // A read elsewhere must still wait for the write, not for the first read.
    const copied = read.state.next(copy_read);
    try expectDependency(.{ .src = shader_write, .dst = shader_read.merge(copy_read) }, copied);
    try std.testing.expect(copied.state.next(shader_read).dependency.isEmpty());
}

test "ENG-8270 a write waits for the last write and every later read" {
    const read = (AccessState{}).next(shader_write).state.next(shader_read).state.next(copy_read).state;
    const step = read.next(copy_write);
    try std.testing.expectEqual(Stage{ .compute_shader = true, .transfer = true }, step.dependency.src.stage);
    try std.testing.expectEqual(Access{ .shader_write = true }, step.dependency.src.access);
    try std.testing.expectEqual(copy_write, step.dependency.dst);

    // Only reads before: an execution barrier without a source access.
    const after_read = (AccessState{}).next(shader_read).state.next(shader_write);
    try std.testing.expectEqual(compute, after_read.dependency.src.stage);
    try std.testing.expectEqual(Access{}, after_read.dependency.src.access);
}

test "ENG-8270 a combined read and write counts as a write" {
    const update = shader_read.merge(shader_write);
    const first = (AccessState{}).next(update);
    // Only the write part has something to make available.
    try std.testing.expectEqual(shader_write, first.state.write);
    try expectDependency(.{ .src = shader_write, .dst = update }, first.state.next(update));
}
