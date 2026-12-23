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

    const FrameEnd = struct {
        frame: u64,
        offset: u64,
        used: u64,
    };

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
            .alignment = alignment,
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
        const backing = try createBackingBuffer(self.ctx, self.total_size, .{
            .uniform_buffer = true,
            .storage_buffer = true,
            .transfer_src = true,
        }, .{ .host_visible = true, .host_coherent = true });
        self.buffer = backing.buffer;
        self.buffer_memory = backing.memory;
        self.mapped_ptr = backing.mapped_ptr;
    }

    /// Allocate from the ring buffer
    pub fn allocate(self: *Self, size: u64) !RingAllocation {
        const aligned_size = alignUp(size, self.alignment);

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
        var self = Self{
            .allocator = allocator,
            .ctx = ctx,
            .block_size = block_size,
            .block_count = block_count,
            .blocks = .empty,
            .free_list = .empty,
        };

        // Validate total size doesn't overflow before allocation
        const total_size = std.math.mul(u64, block_count, block_size) catch {
            std.log.err("BlockPool: block_count ({d}) * block_size ({d}) overflows u64", .{ block_count, block_size });
            return error.OutOfHostMemory;
        };
        _ = total_size; // Used by createBuffer internally

        try self.createBuffer(usage, host_visible);
        errdefer self.deinit();

        // Initialize blocks - safe because we validated no overflow above
        for (0..block_count) |i| {
            try self.blocks.append(allocator, .{
                .offset = @as(u64, @intCast(i)) * block_size,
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

    fn createBuffer(self: *Self, usage: types.BufferUsageFlags, host_visible: bool) !void {
        const total_size = self.block_size * @as(u64, self.block_count);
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

    /// Allocate from linear pool
    pub fn allocate(self: *Self, size: u64, alignment: u64) !struct {
        buffer: types.Buffer,
        offset: u64,
        size: u64,
        ptr: ?*anyopaque,
    } {
        const aligned_offset = alignUp(self.current_offset, alignment);
        const end_offset = aligned_offset + size;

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
pub const PoolManager = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,

    /// Specialized pools
    streaming_pool: ?RingBufferPool = null,
    scratch_pool: ?LinearPool = null,
    staging_pool: ?RingBufferPool = null,
    block_pools: std.ArrayListUnmanaged(BlockPool),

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

        for (self.block_pools.items) |*pool| {
            pool.deinit();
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
                16, // Minimal alignment for staging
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
        var pool = try BlockPool.init(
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
            return &self.block_pools.items[index];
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
fn alignUp(value: u64, alignment: u64) u64 {
    return (value + alignment - 1) & ~(alignment - 1);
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

test "alignUp" {
    try std.testing.expectEqual(@as(u64, 256), alignUp(200, 256));
    try std.testing.expectEqual(@as(u64, 256), alignUp(256, 256));
    try std.testing.expectEqual(@as(u64, 512), alignUp(257, 256));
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
