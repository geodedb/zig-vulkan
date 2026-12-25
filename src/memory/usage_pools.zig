// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Memory Pools by Usage Pattern
//!
//! Specialized memory pools optimized for different allocation patterns.
//! Streaming allocations use ring buffers with per-frame recycling, while
//! static allocations use persistent pools with fragmentation-aware allocation.
//!
//! Features:
//! - Ring buffer pools for streaming/per-frame data
//! - Block pools for fixed-size allocations
//! - Linear pools for temporary/scratch allocations
//! - Persistent pools for static resources
//! - Automatic defragmentation hints

const std = @import("std");
const types = @import("../vk/types.zig");
const mem_alloc = @import("../util/allocator.zig");
const alignUpChecked = mem_alloc.Alignment.alignUpChecked;
const Context = @import("../compute/context.zig").Context;

/// Usage pattern hint for pool selection
pub const UsagePattern = enum {
    /// Updated every frame (uniforms, dynamic vertex data)
    streaming,
    /// Uploaded once, read many (textures, static meshes)
    static,
    /// Short-lived temporary allocations
    scratch,
    /// Fixed-size allocations (command buffers, descriptors)
    block,
    /// Staging for transfers
    staging,
    /// Readback from GPU
    readback,
};

/// Ring buffer allocation for streaming data
pub const RingAllocation = struct {
    buffer: types.Buffer,
    offset: u64,
    size: u64,
    mapped_ptr: ?*anyopaque,
    frame: u64,
};

/// Ring buffer pool for per-frame streaming allocations
pub const RingBufferPool = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,

    /// Backing buffer
    buffer: ?types.Buffer = null,
    buffer_memory: ?types.DeviceMemory = null,

    /// Pool parameters
    total_size: u64,
    alignment: u64,

    /// Ring state
    head: u64 = 0,
    tail: u64 = 0,
    current_frame: u64 = 0,
    /// Bytes not yet recycled, including space skipped when wrapping. Needed
    /// because head == tail means both "empty" and "full".
    used: u64 = 0,
    /// The part of `used` that belongs to the current frame.
    frame_used: u64 = 0,

    /// Frame fences for recycling
    frame_ends: std.ArrayListUnmanaged(FrameEnd),

    /// Persistent mapping
    mapped_ptr: ?[*]u8 = null,

    const ring_usage: types.BufferUsageFlags = .{
        .uniform_buffer = true,
        .storage_buffer = true,
        .transfer_src = true,
    };

    const FrameEnd = struct {
        frame: u64,
        offset: u64,
        used: u64,
    };

    /// `alignment` is raised to what the device needs to bind an allocation as
    /// a uniform or storage buffer.
    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *Context,
        size: u64,
        alignment: u64,
    ) !Self {
        var self = Self{
            .allocator = allocator,
            .ctx = ctx,
            .total_size = size,
            .alignment = @max(alignment, offsetAlignment(ctx, ring_usage)),
            .frame_ends = .empty,
        };

        try self.createBuffer();
        return self;
    }

    pub fn deinit(self: *Self) void {
        self.frame_ends.deinit(self.allocator);

        if (self.mapped_ptr != null) {
            self.ctx.device_dispatch.vkUnmapMemory.?(self.ctx.device, self.buffer_memory.?);
        }

        if (self.buffer) |buf| {
            self.ctx.device_dispatch.vkDestroyBuffer.?(self.ctx.device, buf, null);
        }
        if (self.buffer_memory) |mem| {
            self.ctx.device_dispatch.vkFreeMemory.?(self.ctx.device, mem, null);
        }
    }

    fn createBuffer(self: *Self) !void {
        const backing = try createBackingBuffer(self.ctx, self.total_size, ring_usage, .{ .host_visible = true, .host_coherent = true });
        self.buffer = backing.buffer;
        self.buffer_memory = backing.memory;
        self.mapped_ptr = backing.mapped_ptr;
    }

    /// Allocate from the ring buffer
    pub fn allocate(self: *Self, size: u64) !RingAllocation {
        const aligned_size = alignUpChecked(size, self.alignment) orelse return error.RingBufferFull;

        // Check if we need to wait for old frames
        try self.recycleOldFrames();

        // An empty ring can start over and offer all of its space in one piece.
        if (self.used == 0) {
            self.head = 0;
            self.tail = 0;
        }

        // An allocation is contiguous: skip the end of the ring if it is too small.
        const at_end = self.total_size - self.head;
        const skipped = if (aligned_size > at_end) at_end else 0;
        const available = self.total_size - self.used;
        if (skipped > available or aligned_size > available - skipped) {
            return error.RingBufferFull;
        }

        const offset = if (skipped > 0 or at_end == 0) 0 else self.head;
        self.head = offset + aligned_size;
        self.used += skipped + aligned_size;
        self.frame_used += skipped + aligned_size;

        return .{
            .buffer = self.buffer.?,
            .offset = offset,
            .size = size,
            .mapped_ptr = if (self.mapped_ptr) |ptr| @ptrCast(ptr + offset) else null,
            .frame = self.current_frame,
        };
    }

    /// Mark end of frame
    pub fn endFrame(self: *Self) !void {
        try self.frame_ends.append(self.allocator, .{
            .frame = self.current_frame,
            .offset = self.head,
            .used = self.frame_used,
        });
        self.frame_used = 0;
        self.current_frame += 1;
    }

    /// Recycle completed frames
    pub fn recycleOldFrames(self: *Self) !void {
        // In a real implementation, this would check GPU fences
        // For now, keep the current frame and the one before it
        while (self.frame_ends.items.len > 0) {
            const oldest = self.frame_ends.items[0];
            if (oldest.frame + 2 <= self.current_frame) {
                self.tail = oldest.offset;
                self.used -= oldest.used;
                _ = self.frame_ends.orderedRemove(0);
            } else {
                break;
            }
        }
    }

    /// Get buffer handle
    pub fn getBuffer(self: Self) ?types.Buffer {
        return self.buffer;
    }

    /// Get usage statistics
    pub fn getStats(self: Self) struct {
        total_size: u64,
        used_size: u64,
        available_size: u64,
        frame_count: usize,
    } {
        return .{
            .total_size = self.total_size,
            .used_size = self.used,
            .available_size = self.total_size - self.used,
            .frame_count = self.frame_ends.items.len,
        };
    }
};

/// Block in a block pool
pub const Block = struct {
    offset: u64,
    size: u64,
    in_use: bool = false,
};

/// Fixed-size block pool for uniform allocations
pub const BlockPool = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,

    /// Backing buffer
    buffer: ?types.Buffer = null,
    buffer_memory: ?types.DeviceMemory = null,

    /// Block configuration
    block_size: u64,
    block_count: u32,
    /// Distance between blocks: block_size, rounded up so that each block can be
    /// bound at its offset
    block_stride: u64,

    /// Block tracking
    blocks: std.ArrayListUnmanaged(Block),
    free_list: std.ArrayListUnmanaged(u32),

    /// Mapped pointer (if host-visible)
    mapped_ptr: ?[*]u8 = null,

    /// Blocks leaked due to failed free tracking (for diagnostics)
    leaked_blocks: u32 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *Context,
        block_size: u64,
        block_count: u32,
        usage: types.BufferUsageFlags,
        host_visible: bool,
    ) !Self {
        const block_stride = alignUpChecked(block_size, offsetAlignment(ctx, usage)) orelse return error.OutOfHostMemory;
        const total_size = std.math.mul(u64, block_count, block_stride) catch return error.OutOfHostMemory;
        var self = Self{
            .allocator = allocator,
            .ctx = ctx,
            .block_size = block_size,
            .block_count = block_count,
            .block_stride = block_stride,
            .blocks = .empty,
            .free_list = .empty,
        };

        try self.createBuffer(total_size, usage, host_visible);
        errdefer self.deinit();

        // Initialize blocks - safe because we validated no overflow above
        for (0..block_count) |i| {
            try self.blocks.append(allocator, .{
                .offset = @as(u64, @intCast(i)) * block_stride,
                .size = block_size,
                .in_use = false,
            });
            try self.free_list.append(allocator, @intCast(i));
        }

        return self;
    }

    pub fn deinit(self: *Self) void {
        self.blocks.deinit(self.allocator);
        self.free_list.deinit(self.allocator);

        if (self.mapped_ptr != null) {
            self.ctx.device_dispatch.vkUnmapMemory.?(self.ctx.device, self.buffer_memory.?);
        }

        if (self.buffer) |buf| {
            self.ctx.device_dispatch.vkDestroyBuffer.?(self.ctx.device, buf, null);
        }
        if (self.buffer_memory) |mem| {
            self.ctx.device_dispatch.vkFreeMemory.?(self.ctx.device, mem, null);
        }
    }

    fn createBuffer(self: *Self, total_size: u64, usage: types.BufferUsageFlags, host_visible: bool) !void {
        const properties: types.MemoryPropertyFlags = if (host_visible)
            .{ .host_visible = true, .host_coherent = true }
        else
            .{ .device_local = true };
        const backing = try createBackingBuffer(self.ctx, total_size, usage, properties);
        self.buffer = backing.buffer;
        self.buffer_memory = backing.memory;
        self.mapped_ptr = backing.mapped_ptr;
    }

    /// Allocate a block
    pub fn allocate(self: *Self) !struct { index: u32, block: Block, ptr: ?*anyopaque } {
        if (self.free_list.items.len == 0) {
            return error.PoolExhausted;
        }

        const index = self.free_list.pop().?;
        self.blocks.items[index].in_use = true;
        const block = self.blocks.items[index];

        const ptr: ?*anyopaque = if (self.mapped_ptr) |mapped|
            @ptrCast(mapped + block.offset)
        else
            null;

        return .{ .index = index, .block = block, .ptr = ptr };
    }

    /// Free a block
    /// Note: If free list tracking fails, the block is marked as free but
    /// won't be reused until the pool is reset. A warning is logged.
    pub fn free(self: *Self, index: u32) void {
        if (index < self.blocks.items.len and self.blocks.items[index].in_use) {
            self.blocks.items[index].in_use = false;
            self.free_list.append(self.allocator, index) catch |e| {
                // Track leaked blocks for diagnostic purposes
                self.leaked_blocks += 1;
                std.log.warn("BlockPool.free: failed to track freed block {d}: {s} - block leaked (total leaked: {d})", .{
                    index,
                    @errorName(e),
                    self.leaked_blocks,
                });
            };
        }
    }

    /// Get buffer handle
    pub fn getBuffer(self: Self) ?types.Buffer {
        return self.buffer;
    }

    /// Get statistics
    pub fn getStats(self: Self) struct {
        block_size: u64,
        total_blocks: u32,
        used_blocks: u32,
        free_blocks: u32,
    } {
        return .{
            .block_size = self.block_size,
            .total_blocks = self.block_count,
            .used_blocks = self.block_count - @as(u32, @intCast(self.free_list.items.len)),
            .free_blocks = @intCast(self.free_list.items.len),
        };
    }
};

/// Linear allocator for scratch/temporary allocations
pub const LinearPool = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,

    /// Backing buffer
    buffer: ?types.Buffer = null,
    buffer_memory: ?types.DeviceMemory = null,

    /// Pool state
    total_size: u64,
    current_offset: u64 = 0,
    peak_usage: u64 = 0,

    /// Mapped pointer
    mapped_ptr: ?[*]u8 = null,

    pub fn init(allocator: std.mem.Allocator, ctx: *Context, size: u64) !Self {
        var self = Self{
            .allocator = allocator,
            .ctx = ctx,
            .total_size = size,
        };

        try self.createBuffer();
        return self;
    }

    pub fn deinit(self: *Self) void {
        if (self.mapped_ptr != null) {
            self.ctx.device_dispatch.vkUnmapMemory.?(self.ctx.device, self.buffer_memory.?);
        }

        if (self.buffer) |buf| {
            self.ctx.device_dispatch.vkDestroyBuffer.?(self.ctx.device, buf, null);
        }
        if (self.buffer_memory) |mem| {
            self.ctx.device_dispatch.vkFreeMemory.?(self.ctx.device, mem, null);
        }
    }

    fn createBuffer(self: *Self) !void {
        const backing = try createBackingBuffer(self.ctx, self.total_size, .{
            .uniform_buffer = true,
            .storage_buffer = true,
            .transfer_src = true,
            .transfer_dst = true,
        }, .{ .host_visible = true, .host_coherent = true });
        self.buffer = backing.buffer;
        self.buffer_memory = backing.memory;
        self.mapped_ptr = backing.mapped_ptr;
    }

    /// Allocate from linear pool. `alignment` must cover the device's offset
    /// alignment for the way the allocation will be bound.
    pub fn allocate(self: *Self, size: u64, alignment: u64) !struct {
        buffer: types.Buffer,
        offset: u64,
        size: u64,
        ptr: ?*anyopaque,
    } {
        const aligned_offset = alignUpChecked(self.current_offset, alignment) orelse return error.PoolExhausted;
        const end_offset = std.math.add(u64, aligned_offset, size) catch return error.PoolExhausted;

        if (end_offset > self.total_size) {
            return error.PoolExhausted;
        }

        self.current_offset = end_offset;
        self.peak_usage = @max(self.peak_usage, self.current_offset);

        return .{
            .buffer = self.buffer.?,
            .offset = aligned_offset,
            .size = size,
            .ptr = if (self.mapped_ptr) |ptr| @ptrCast(ptr + aligned_offset) else null,
        };
    }

    /// Reset the pool (all allocations invalidated)
    pub fn reset(self: *Self) void {
        self.current_offset = 0;
    }

    /// Get statistics
    pub fn getStats(self: Self) struct {
        total_size: u64,
        used_size: u64,
        peak_usage: u64,
    } {
        return .{
            .total_size = self.total_size,
            .used_size = self.current_offset,
            .peak_usage = self.peak_usage,
        };
    }
};

/// Unified pool manager with pattern-based allocation
///
/// Pointers to pools stay valid until `deinit`, as long as the manager itself
/// is not moved or copied.
pub const PoolManager = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,

    /// Specialized pools
    streaming_pool: ?RingBufferPool = null,
    scratch_pool: ?LinearPool = null,
    staging_pool: ?RingBufferPool = null,
    /// Allocated one by one, because callers keep pointers to them
    block_pools: std.ArrayListUnmanaged(*BlockPool),

    /// Configuration
    default_streaming_size: u64 = 64 * 1024 * 1024, // 64MB
    default_scratch_size: u64 = 16 * 1024 * 1024, // 16MB
    default_staging_size: u64 = 32 * 1024 * 1024, // 32MB

    pub fn init(allocator: std.mem.Allocator, ctx: *Context) Self {
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .block_pools = .empty,
        };
    }

    pub fn deinit(self: *Self) void {
        if (self.streaming_pool) |*pool| pool.deinit();
        if (self.scratch_pool) |*pool| pool.deinit();
        if (self.staging_pool) |*pool| pool.deinit();

        for (self.block_pools.items) |pool| {
            pool.deinit();
            self.allocator.destroy(pool);
        }
        self.block_pools.deinit(self.allocator);
    }

    /// Get or create streaming pool
    pub fn getStreamingPool(self: *Self) !*RingBufferPool {
        if (self.streaming_pool == null) {
            self.streaming_pool = try RingBufferPool.init(
                self.allocator,
                self.ctx,
                self.default_streaming_size,
                256, // 256-byte alignment
            );
        }
        return &self.streaming_pool.?;
    }

    /// Get or create scratch pool
    pub fn getScratchPool(self: *Self) !*LinearPool {
        if (self.scratch_pool == null) {
            self.scratch_pool = try LinearPool.init(
                self.allocator,
                self.ctx,
                self.default_scratch_size,
            );
        }
        return &self.scratch_pool.?;
    }

    /// Get or create staging pool
    pub fn getStagingPool(self: *Self) !*RingBufferPool {
        if (self.staging_pool == null) {
            self.staging_pool = try RingBufferPool.init(
                self.allocator,
                self.ctx,
                self.default_staging_size,
                16, // Raised to the device's offset alignments by init
            );
        }
        return &self.staging_pool.?;
    }

    /// Create a new block pool
    pub fn createBlockPool(
        self: *Self,
        block_size: u64,
        block_count: u32,
        usage: types.BufferUsageFlags,
        host_visible: bool,
    ) !u32 {
        const pool = try self.allocator.create(BlockPool);
        errdefer self.allocator.destroy(pool);
        pool.* = try BlockPool.init(
            self.allocator,
            self.ctx,
            block_size,
            block_count,
            usage,
            host_visible,
        );
        errdefer pool.deinit();
        try self.block_pools.append(self.allocator, pool);
        return @intCast(self.block_pools.items.len - 1);
    }

    /// Get a block pool by index
    pub fn getBlockPool(self: *Self, index: u32) ?*BlockPool {
        if (index < self.block_pools.items.len) {
            return self.block_pools.items[index];
        }
        return null;
    }

    /// Reset per-frame pools
    pub fn resetFrame(self: *Self) void {
        if (self.scratch_pool) |*pool| {
            pool.reset();
        }
    }

    /// End frame (for ring buffers)
    pub fn endFrame(self: *Self) !void {
        if (self.streaming_pool) |*pool| {
            try pool.endFrame();
        }
        if (self.staging_pool) |*pool| {
            try pool.endFrame();
        }
    }

    /// Get overall statistics
    pub fn getStats(self: Self) struct {
        streaming: ?@TypeOf(RingBufferPool.getStats(undefined)),
        scratch: ?@TypeOf(LinearPool.getStats(undefined)),
        staging: ?@TypeOf(RingBufferPool.getStats(undefined)),
        block_pool_count: usize,
    } {
        return .{
            .streaming = if (self.streaming_pool) |pool| pool.getStats() else null,
            .scratch = if (self.scratch_pool) |pool| pool.getStats() else null,
            .staging = if (self.staging_pool) |pool| pool.getStats() else null,
            .block_pool_count = self.block_pools.items.len,
        };
    }
};

// Helper functions

/// The alignment an offset needs so that a descriptor or buffer view of any type
/// in `usage` can point at it. Vulkan reports powers of two, so the largest one covers all.
fn offsetAlignment(ctx: *const Context, usage: types.BufferUsageFlags) u64 {
    const limits = &ctx.device_properties.limits;
    var alignment: u64 = 1;
    if (usage.storage_buffer) alignment = @max(alignment, limits.min_storage_buffer_offset_alignment);
    if (usage.uniform_buffer) alignment = @max(alignment, limits.min_uniform_buffer_offset_alignment);
    if (usage.uniform_texel_buffer or usage.storage_texel_buffer) {
        alignment = @max(alignment, limits.min_texel_buffer_offset_alignment);
    }
    return alignment;
}

const BackingBuffer = struct {
    buffer: types.Buffer,
    memory: types.DeviceMemory,
    /// Set when the memory is host-visible
    mapped_ptr: ?[*]u8,
};

/// Create a buffer with its own memory, persistently mapped when `properties`
/// asks for host-visible memory. Leaves nothing behind on failure.
fn createBackingBuffer(
    ctx: *Context,
    size: u64,
    usage: types.BufferUsageFlags,
    properties: types.MemoryPropertyFlags,
) !BackingBuffer {
    const dispatch = &ctx.device_dispatch;

    var buffer: types.Buffer = undefined;
    if (dispatch.vkCreateBuffer.?(ctx.device, &.{ .size = size, .usage = usage }, null, &buffer) != .success) {
        return error.BufferCreationFailed;
    }
    errdefer dispatch.vkDestroyBuffer.?(ctx.device, buffer, null);

    var requirements: types.MemoryRequirements = undefined;
    dispatch.vkGetBufferMemoryRequirements.?(ctx.device, buffer, &requirements);
    const memory_type_index = mem_alloc.findMemoryType(
        &ctx.memory_properties,
        requirements.memory_type_bits,
        properties,
    ) orelse return error.NoSuitableMemoryType;

    var memory: types.DeviceMemory = undefined;
    if (dispatch.vkAllocateMemory.?(ctx.device, &.{
        .allocation_size = requirements.size,
        .memory_type_index = memory_type_index,
    }, null, &memory) != .success) return error.MemoryAllocationFailed;
    errdefer dispatch.vkFreeMemory.?(ctx.device, memory, null);

    if (dispatch.vkBindBufferMemory.?(ctx.device, buffer, memory, 0) != .success) return error.MemoryBindFailed;

    var mapped: ?*anyopaque = null;
    if (properties.host_visible) {
        if (dispatch.vkMapMemory.?(ctx.device, memory, 0, size, 0, &mapped) != .success) return error.MemoryMapFailed;
    }
    return .{ .buffer = buffer, .memory = memory, .mapped_ptr = @ptrCast(mapped) };
}

// Tests
test "LinearPool basic" {
    // NOTE: Full functional tests require a Vulkan context which cannot be
    // created in unit tests. This placeholder ensures the type compiles correctly.
    // Integration tests with actual GPU are in tests/integration.zig.
    _ = LinearPool;
    _ = RingBufferPool;
    _ = BlockPool;
    _ = PoolManager;
}

const fake = @import("../testing/fake_driver.zig");

const host_and_device = fake.memoryProperties(&.{
    .{ .device_local = true },
    .{ .host_visible = true, .host_coherent = true },
});

test "ENG-8108 usage pools release everything when creation fails" {
    const cases = [_]struct { state: fake.State, expected: anyerror }{
        .{ .state = .{ .allocate_result = .error_out_of_device_memory }, .expected = error.MemoryAllocationFailed },
        .{ .state = .{ .bind_result = .error_out_of_device_memory }, .expected = error.MemoryBindFailed },
        .{ .state = .{ .map_result = .error_memory_map_failed }, .expected = error.MemoryMapFailed },
    };
    const allocator = std.testing.allocator;
    var ctx = fake.bufferContext(allocator, host_and_device);
    for (cases) |case| {
        fake.reset(case.state);
        try std.testing.expectError(case.expected, RingBufferPool.init(allocator, &ctx, 4096, 256));
        try std.testing.expectError(case.expected, LinearPool.init(allocator, &ctx, 4096));
        try std.testing.expectError(case.expected, BlockPool.init(allocator, &ctx, 256, 4, .{ .storage_buffer = true }, true));
        try std.testing.expectEqual(@as(i32, 0), fake.state.memory_live);
        try std.testing.expectEqual(@as(i32, 0), fake.state.buffers_live);
    }

    // Host allocation failures after the buffer exists.
    for (0..8) |fail_index| {
        fake.reset(.{});
        var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = fail_index });
        var manager = PoolManager.init(failing.allocator(), &ctx);
        if (manager.createBlockPool(256, 4, .{ .storage_buffer = true }, true)) |_| {} else |e| {
            try std.testing.expectEqual(error.OutOfMemory, e);
        }
        manager.deinit();
        try std.testing.expectEqual(@as(i32, 0), fake.state.memory_live);
        try std.testing.expectEqual(@as(i32, 0), fake.state.buffers_live);
    }
}

test "ENG-8108 ring buffer pool never hands out memory still in use" {
    fake.reset(.{});
    var ctx = fake.bufferContext(std.testing.allocator, host_and_device);
    var pool = try RingBufferPool.init(std.testing.allocator, &ctx, 1024, 256);
    defer pool.deinit();

    // Frame 0 fills the ring; nothing is left, although head has caught up.
    const first = try pool.allocate(512);
    const second = try pool.allocate(512);
    try std.testing.expectEqual(@as(u64, 0), first.offset);
    try std.testing.expectEqual(@as(u64, 512), second.offset);
    try std.testing.expectEqual(@intFromPtr(first.mapped_ptr.?) + 512, @intFromPtr(second.mapped_ptr.?));
    try std.testing.expectError(error.RingBufferFull, pool.allocate(1));
    try std.testing.expectEqual(@as(u64, 1024), pool.getStats().used_size);

    // Frame 0 may still be in flight during frame 1, and is recycled in frame 2.
    try pool.endFrame();
    try std.testing.expectError(error.RingBufferFull, pool.allocate(1));
    try pool.endFrame();
    _ = try pool.allocate(768);
    try pool.endFrame();
    try pool.endFrame();
    // Everything is recycled, so the whole ring is free in one piece.
    try std.testing.expectEqual(@as(u64, 0), (try pool.allocate(1024)).offset);
}

test "ENG-8108 ring buffer pool counts the space skipped when wrapping" {
    fake.reset(.{});
    var ctx = fake.bufferContext(std.testing.allocator, host_and_device);
    var pool = try RingBufferPool.init(std.testing.allocator, &ctx, 1024, 256);
    defer pool.deinit();

    _ = try pool.allocate(512); // frame 0: [0, 512)
    try pool.endFrame();
    _ = try pool.allocate(256); // frame 1: [512, 768)
    try pool.endFrame();
    // Frame 2: frame 0 is recycled. 768 bytes are free, but only 512 of them
    // are contiguous, below frame 1.
    try std.testing.expectError(error.RingBufferFull, pool.allocate(768));
    try std.testing.expectEqual(@as(u64, 0), (try pool.allocate(512)).offset);
    try std.testing.expectError(error.RingBufferFull, pool.allocate(1));
}

test "ENG-8108 block and linear pools allocate, free and reset" {
    fake.reset(.{});
    var ctx = fake.bufferContext(std.testing.allocator, host_and_device);
    var manager = PoolManager.init(std.testing.allocator, &ctx);
    const index = try manager.createBlockPool(256, 2, .{ .storage_buffer = true }, true);
    const pool = manager.getBlockPool(index).?;
    const first = try pool.allocate();
    const second = try pool.allocate();
    try std.testing.expect(first.block.offset != second.block.offset);
    try std.testing.expect(first.ptr != null);
    try std.testing.expectError(error.PoolExhausted, pool.allocate());
    pool.free(first.index);
    try std.testing.expectEqual(first.index, (try pool.allocate()).index);

    // Device-local blocks are not mapped.
    const device_index = try manager.createBlockPool(256, 2, .{ .storage_buffer = true }, false);
    try std.testing.expectEqual(@as(?*anyopaque, null), (try manager.getBlockPool(device_index).?.allocate()).ptr);

    manager.default_scratch_size = 1024;
    const scratch = try manager.getScratchPool();
    _ = try scratch.allocate(100, 16);
    try std.testing.expectEqual(@as(u64, 256), (try scratch.allocate(100, 256)).offset);
    manager.resetFrame();
    try std.testing.expectEqual(@as(u64, 0), (try scratch.allocate(1024, 16)).offset);
    _ = try manager.getStreamingPool();
    _ = try manager.getStagingPool();
    try manager.endFrame();
    try std.testing.expectEqual(@as(usize, 2), manager.getStats().block_pool_count);

    manager.deinit();
    try std.testing.expectEqual(@as(i32, 0), fake.state.memory_live);
    try std.testing.expectEqual(@as(i32, 0), fake.state.buffers_live);
}

test "ENG-8108 block pool pointers survive creating more pools" {
    fake.reset(.{});
    var ctx = fake.bufferContext(std.testing.allocator, host_and_device);
    var manager = PoolManager.init(std.testing.allocator, &ctx);
    defer manager.deinit();
    const index = try manager.createBlockPool(256, 2, .{ .storage_buffer = true }, true);
    const pool = manager.getBlockPool(index).?;
    for (0..40) |_| _ = try manager.createBlockPool(256, 2, .{ .storage_buffer = true }, true);
    try std.testing.expectEqual(pool, manager.getBlockPool(index).?);
}

test "ENG-8108 pool offsets meet the device's buffer offset alignments" {
    fake.reset(.{});
    var ctx = fake.bufferContext(std.testing.allocator, host_and_device);
    ctx.device_properties.limits.min_storage_buffer_offset_alignment = 64;
    ctx.device_properties.limits.min_uniform_buffer_offset_alignment = 512;
    ctx.device_properties.limits.min_texel_buffer_offset_alignment = 256;
    var manager = PoolManager.init(std.testing.allocator, &ctx);
    defer manager.deinit();
    for ([_]*RingBufferPool{ try manager.getStagingPool(), try manager.getStreamingPool() }) |ring| {
        _ = try ring.allocate(100);
        try std.testing.expectEqual(@as(u64, 512), (try ring.allocate(100)).offset);
    }

    // Blocks keep the size the caller asked for; only their distance grows.
    const cases = [_]struct { usage: types.BufferUsageFlags, distance: u64 }{
        .{ .usage = .{ .storage_buffer = true }, .distance = 128 },
        .{ .usage = .{ .uniform_buffer = true }, .distance = 512 },
        .{ .usage = .{ .uniform_texel_buffer = true }, .distance = 256 },
        .{ .usage = .{ .storage_texel_buffer = true }, .distance = 256 },
        .{ .usage = .{ .transfer_src = true }, .distance = 100 },
    };
    for (cases) |case| {
        var pool = try BlockPool.init(std.testing.allocator, &ctx, 100, 2, case.usage, true);
        defer pool.deinit();
        try std.testing.expectEqual(case.distance, pool.blocks.items[1].offset);
        try std.testing.expectEqual(@as(u64, 100), pool.blocks.items[1].size);
        try std.testing.expectEqual(@as(u64, 100), pool.getStats().block_size);
    }
}

test "ENG-8108 sizes near the integer limit are an error" {
    fake.reset(.{});
    var ctx = fake.bufferContext(std.testing.allocator, host_and_device);
    const huge = std.math.maxInt(u64);

    var linear = try LinearPool.init(std.testing.allocator, &ctx, 1024);
    defer linear.deinit();
    _ = try linear.allocate(100, 16);
    try std.testing.expectError(error.PoolExhausted, linear.allocate(huge, 16));
    try std.testing.expectError(error.PoolExhausted, linear.allocate(16, 1 << 63));
    try std.testing.expectError(error.PoolExhausted, linear.allocate(huge, 1 << 63));
    try std.testing.expectEqual(@as(u64, 100), linear.getStats().used_size);

    var ring = try RingBufferPool.init(std.testing.allocator, &ctx, 1024, 256);
    defer ring.deinit();
    _ = try ring.allocate(100);
    for ([_]u64{ huge, huge - 255 }) |size| try std.testing.expectError(error.RingBufferFull, ring.allocate(size));
    try std.testing.expectEqual(@as(u64, 256), ring.getStats().used_size);

    try std.testing.expectError(error.OutOfHostMemory, BlockPool.init(std.testing.allocator, &ctx, huge, 1, .{ .storage_buffer = true }, true));
}

test "ENG-8108 random ring buffer allocations never overlap memory in use" {
    var ctx = fake.bufferContext(std.testing.allocator, host_and_device);
    for (0..200) |seed| {
        errdefer std.debug.print("seed {d}\n", .{seed});
        fake.reset(.{});
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        const alignment = @as(u64, 16) << random.uintLessThan(u6, 4);
        const total = random.intRangeAtMost(u64, 128, 1024);
        var pool = try RingBufferPool.init(std.testing.allocator, &ctx, total, alignment);
        defer pool.deinit();

        var in_use: std.ArrayListUnmanaged(RingAllocation) = .empty;
        defer in_use.deinit(std.testing.allocator);
        for (0..200) |_| {
            if (random.uintLessThan(u8, 4) == 0) {
                try pool.endFrame();
                var i = in_use.items.len;
                while (i > 0) {
                    i -= 1;
                    if (in_use.items[i].frame + 2 <= pool.current_frame) _ = in_use.swapRemove(i);
                }
                continue;
            }
            const size = random.intRangeAtMost(u64, 1, total / 2);
            const new = pool.allocate(size) catch |e| {
                try std.testing.expectEqual(error.RingBufferFull, e);
                // An empty ring takes anything that fits.
                if (in_use.items.len == 0) try std.testing.expect(mem_alloc.Alignment.alignUp(size, alignment) > total);
                continue;
            };
            try std.testing.expectEqual(@as(u64, 0), new.offset % alignment);
            try std.testing.expect(new.offset + new.size <= total);
            for (in_use.items) |old| {
                try std.testing.expect(new.offset + new.size <= old.offset or old.offset + old.size <= new.offset);
            }
            try in_use.append(std.testing.allocator, new);
        }
    }
}
