// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Parallel Vulkan operations using thread-pool batched submission.
//!
//! Provides high-performance parallel implementations for CPU-side
//! Vulkan operations including shader variant precompilation,
//! multi-device context creation, and batch command preparation.
//!
//! ## Overview
//!
//! This module enables parallel processing of Vulkan CPU-side operations
//! using the devnw thread-pool. Each parallel function fans out independent
//! work items as a flat batch of tasks (up to MAX_CHUNKS chunks) via
//! submitBatch + WaitGroup, then waits for completion. The caller's thread runs
//! the chunks that the pool has no place for or that a shutdown of the pool
//! cancels, which can be all of them.
//!
//! The functions passed in run on several threads at once. They must not use
//! this module themselves: they would wait for the pool on one of its threads.
//!
//! ## Build Configuration
//!
//! Enable: `-Dthread_pool=true` (default)
//! Disable: `-Dthread_pool=false`
//!
//! ## Usage Example
//!
//! ```zig
//! const parallel = @import("parallel.zig");
//!
//! // Precompile multiple shader variants in parallel
//! const variants = [_][]const parallel.SpecValue{
//!     &.{.{ .constant_id = 0, .value = 1 }},
//!     &.{.{ .constant_id = 0, .value = 2 }},
//! };
//! var compiled: [variants.len]parallel.ShaderCompileResult = undefined;
//! parallel.parallelShaderPrecompile(allocator, &variants, &compiled, myShaderCompiler);
//!
//! // Create the contexts of several devices in parallel
//! const devices = [_]parallel.DeviceInfo{
//!     .{ .physical_device = 1, .queue_family = 0, .device_name = "first" },
//!     .{ .physical_device = 2, .queue_family = 0, .device_name = "second" },
//! };
//! var contexts: [devices.len]parallel.ContextCreateResult = undefined;
//! parallel.parallelContextCreate(allocator, &devices, &contexts, myContextCreator);
//! ```
//!
//! ## Performance Thresholds
//!
//! | Operation        | Threshold   | Sequential Below |
//! |------------------|-------------|------------------|
//! | Shader Precompile| 2 variants  | Yes              |
//! | Device Init      | 2 devices   | Yes              |
//! | Command Prepare  | 4 batches   | Yes              |

const std = @import("std");

/// Zig 0.16.0 compat: monotonic timestamp (ns)
fn nanoTimestamp() i128 {
    return std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io()).nanoseconds;
}
fn getIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}
const tp = @import("thread_pool");

/// Maximum number of parallel chunks any fan-out operation will create.
const MAX_CHUNKS: usize = 64;

// ============================================================================
// Global Thread Pool
// ============================================================================

var global_pool: ?tp.ThreadPool = null;
var pool_mutex: std.Io.Mutex = std.Io.Mutex.init;

/// The pool of this module, made on the first call. The pointer is valid until
/// `deinitPool`.
pub fn getPool() *tp.ThreadPool {
    pool_mutex.lockUncancelable(getIo());
    defer pool_mutex.unlock(getIo());

    if (global_pool == null) {
        global_pool = tp.ThreadPool.init(std.heap.page_allocator, .{}) catch
            @panic("thread-pool: failed to init global pool");
    }
    return &global_pool.?;
}

/// Destroys the pool; the next operation makes a new one. Call it only when no
/// thread uses a pointer from `getPool` or is in an operation of this module.
pub fn deinitPool() void {
    pool_mutex.lockUncancelable(getIo());
    defer pool_mutex.unlock(getIo());

    if (global_pool) |*pool| {
        pool.deinit();
        global_pool = null;
    }
}

// ============================================================================
// Fan-out
// ============================================================================

/// Sets each result to `operation.run` of the item at the same place. With fewer
/// than `min_parallel` items this thread does all the work, otherwise the pool
/// and this thread do. Returns when every result is written.
fn forEach(
    comptime Item: type,
    comptime Result: type,
    items: []const Item,
    results: []Result,
    min_parallel: usize,
    operation: anytype,
) void {
    std.debug.assert(items.len == results.len);
    const Chunk = struct {
        items: []const Item,
        results: []Result,
        operation: @TypeOf(operation),
        done: bool = false,

        fn process(self: *@This()) void {
            for (self.items, self.results) |item, *result| result.* = self.operation.run(item);
            self.done = true;
        }

        fn task(raw: *anyopaque, _: *tp.TaskContext) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.process();
        }
    };
    if (items.len < min_parallel) {
        var all = Chunk{ .items = items, .results = results, .operation = operation };
        return all.process();
    }

    const count = @min(items.len, MAX_CHUNKS);
    var chunks: [MAX_CHUNKS]Chunk = undefined;
    var batch: [MAX_CHUNKS]tp.BatchTask = undefined;
    for (chunks[0..count], batch[0..count], 0..) |*chunk, *task, i| {
        const start = chunkStart(items.len, count, i);
        const end = chunkStart(items.len, count, i + 1);
        chunk.* = .{ .items = items[start..end], .results = results[start..end], .operation = operation };
        task.* = .{ .task_fn = &Chunk.task, .ctx = @ptrCast(chunk) };
    }

    // Not from `pool.waitGroup()`, which needs a pool that is not shut down.
    var wg: tp.WaitGroup = .{};
    // A full pool takes only the first tasks, without an error. With an error it
    // has taken none.
    const submitted = if (getPool().submitBatch(batch[0..count], .{ .wait_group = &wg })) |result| result.submitted else |_| 0;
    for (chunks[submitted..count]) |*chunk| chunk.process();
    wg.wait();
    // A shutdown can cancel tasks that the pool has taken. The wait group counts
    // them as finished, although they never ran.
    for (chunks[0..submitted]) |*chunk| {
        if (!chunk.done) chunk.process();
    }
}

/// Where chunk `i` of `count` starts. The sizes of the chunks differ by at most
/// one item.
fn chunkStart(len: usize, count: usize, i: usize) usize {
    return i * (len / count) + @min(i, len % count);
}

// ============================================================================
// Parallel Shader Variant Precompilation
// ============================================================================

/// Specialization constant value
pub const SpecValue = struct {
    constant_id: u32,
    value: u64,
};

/// Shader compilation result
pub const ShaderCompileResult = struct {
    success: bool,
    variant_index: usize,
    error_msg: ?[]const u8,
};

/// Shader compiler function type
pub const ShaderCompiler = *const fn (variant: []const SpecValue, allocator: std.mem.Allocator) ShaderCompileResult;

/// Precompile multiple shader variants in parallel.
///
/// Each shader variant compilation is independent, enabling
/// parallel generation of specialized pipelines.
///
/// Parameters:
/// - allocator: Memory allocator
/// - variants: Array of specialization constant sets
/// - results: Array to store compilation results
/// - compiler: Function to compile each variant
///
/// Threshold: Uses parallel processing for 2+ variants
pub fn parallelShaderPrecompile(
    allocator: std.mem.Allocator,
    variants: []const []const SpecValue,
    results: []ShaderCompileResult,
    compiler: ShaderCompiler,
) void {
    const Compile = struct {
        compiler: ShaderCompiler,
        allocator: std.mem.Allocator,

        fn run(self: @This(), variant: []const SpecValue) ShaderCompileResult {
            return self.compiler(variant, self.allocator);
        }
    };
    forEach([]const SpecValue, ShaderCompileResult, variants, results, 2, Compile{ .compiler = compiler, .allocator = allocator });
}

// ============================================================================
// Parallel Multi-Device Context Creation
// ============================================================================

/// Device info for context creation
pub const DeviceInfo = struct {
    physical_device: u64,
    queue_family: u32,
    device_name: []const u8,
};

/// Context creation result
pub const ContextCreateResult = struct {
    success: bool,
    context_handle: ?u64,
    error_code: ?i32,
};

/// Context creator function type
pub const ContextCreator = *const fn (device: DeviceInfo, allocator: std.mem.Allocator) ContextCreateResult;

/// Create contexts for multiple GPU devices in parallel.
///
/// Each device context creation is independent, enabling
/// parallel initialization across multiple GPUs.
///
/// Parameters:
/// - allocator: Memory allocator
/// - devices: Array of device info structures
/// - results: Array to store creation results
/// - creator: Function to create each context
///
/// Threshold: Uses parallel processing for 2+ devices
pub fn parallelContextCreate(
    allocator: std.mem.Allocator,
    devices: []const DeviceInfo,
    results: []ContextCreateResult,
    creator: ContextCreator,
) void {
    const Create = struct {
        creator: ContextCreator,
        allocator: std.mem.Allocator,

        fn run(self: @This(), device: DeviceInfo) ContextCreateResult {
            return self.creator(device, self.allocator);
        }
    };
    forEach(DeviceInfo, ContextCreateResult, devices, results, 2, Create{ .creator = creator, .allocator = allocator });
}

// ============================================================================
// Parallel Command Buffer Recording
// ============================================================================

/// Command buffer record input
pub const CommandBufferInput = struct {
    buffer_handle: u64,
    dispatch_x: u32,
    dispatch_y: u32,
    dispatch_z: u32,
    pipeline: u64,
};

/// Command buffer record result
pub const CommandBufferResult = struct {
    success: bool,
    error_code: ?i32,
};

/// Command recorder function type
pub const CommandRecorder = *const fn (input: CommandBufferInput) CommandBufferResult;

/// Record multiple command buffers in parallel.
///
/// Each command buffer recording is independent, enabling
/// parallel preparation of compute dispatches.
///
/// Parameters:
/// - inputs: Array of command buffer inputs
/// - results: Array to store recording results
/// - recorder: Function to record each command buffer
///
/// Threshold: Uses parallel processing for 4+ buffers
pub fn parallelCommandRecord(
    inputs: []const CommandBufferInput,
    results: []CommandBufferResult,
    recorder: CommandRecorder,
) void {
    const Record = struct {
        recorder: CommandRecorder,

        fn run(self: @This(), input: CommandBufferInput) CommandBufferResult {
            return self.recorder(input);
        }
    };
    forEach(CommandBufferInput, CommandBufferResult, inputs, results, 4, Record{ .recorder = recorder });
}

// ============================================================================
// Parallel Buffer Memory Operations
// ============================================================================

/// Buffer copy operation
pub const BufferCopyOp = struct {
    src_buffer: u64,
    dst_buffer: u64,
    src_offset: u64,
    dst_offset: u64,
    size: u64,
};

/// Buffer copy result
pub const BufferCopyResult = struct {
    success: bool,
    bytes_copied: u64,
};

/// Buffer copier function type
pub const BufferCopier = *const fn (op: BufferCopyOp) BufferCopyResult;

/// Copy multiple buffers in parallel.
///
/// Each buffer copy is independent, enabling parallel
/// memory transfer preparation.
///
/// Parameters:
/// - ops: Array of buffer copy operations
/// - results: Array to store copy results
/// - copier: Function to perform each copy
///
/// Threshold: Uses parallel processing for 4+ copies
pub fn parallelBufferCopy(
    ops: []const BufferCopyOp,
    results: []BufferCopyResult,
    copier: BufferCopier,
) void {
    const Copy = struct {
        copier: BufferCopier,

        fn run(self: @This(), op: BufferCopyOp) BufferCopyResult {
            return self.copier(op);
        }
    };
    forEach(BufferCopyOp, BufferCopyResult, ops, results, 4, Copy{ .copier = copier });
}

// ============================================================================
// Tests
// ============================================================================

test "parallel shader precompile" {
    const testCompiler = struct {
        fn compile(variant: []const SpecValue, allocator: std.mem.Allocator) ShaderCompileResult {
            _ = allocator;
            return .{
                .success = variant.len > 0,
                .variant_index = 0,
                .error_msg = null,
            };
        }
    }.compile;

    var variants: [4][]const SpecValue = undefined;
    var results: [4]ShaderCompileResult = undefined;

    const spec_val = SpecValue{ .constant_id = 0, .value = 1 };
    const spec_slice: []const SpecValue = &[_]SpecValue{spec_val};

    for (&variants) |*v| {
        v.* = spec_slice;
    }

    parallelShaderPrecompile(std.testing.allocator, &variants, &results, testCompiler);

    for (results) |result| {
        try std.testing.expect(result.success);
    }
}

test "parallel context create" {
    const testCreator = struct {
        fn create(device: DeviceInfo, allocator: std.mem.Allocator) ContextCreateResult {
            _ = allocator;
            return .{
                .success = device.physical_device != 0,
                .context_handle = device.physical_device,
                .error_code = null,
            };
        }
    }.create;

    var devices: [4]DeviceInfo = undefined;
    var results: [4]ContextCreateResult = undefined;

    for (&devices, 0..) |*d, i| {
        d.* = .{
            .physical_device = i + 1,
            .queue_family = 0,
            .device_name = "Test Device",
        };
    }

    parallelContextCreate(std.testing.allocator, &devices, &results, testCreator);

    for (results) |result| {
        try std.testing.expect(result.success);
    }
}

test "parallel shader precompile - empty variant" {
    const testCompiler = struct {
        fn compile(variant: []const SpecValue, allocator: std.mem.Allocator) ShaderCompileResult {
            _ = allocator;
            return .{
                .success = variant.len > 0,
                .variant_index = 0,
                .error_msg = if (variant.len == 0) "empty variant" else null,
            };
        }
    }.compile;

    var variants: [4][]const SpecValue = undefined;
    var results: [4]ShaderCompileResult = undefined;

    for (&variants) |*v| {
        v.* = &[_]SpecValue{}; // Empty
    }

    parallelShaderPrecompile(std.testing.allocator, &variants, &results, testCompiler);

    for (results) |result| {
        try std.testing.expect(!result.success);
    }
}

test "parallel context create - invalid device" {
    const testCreator = struct {
        fn create(device: DeviceInfo, allocator: std.mem.Allocator) ContextCreateResult {
            _ = allocator;
            return .{
                .success = device.physical_device != 0,
                .context_handle = if (device.physical_device != 0) device.physical_device else null,
                .error_code = if (device.physical_device == 0) @as(?i32, -1) else null,
            };
        }
    }.create;

    var devices: [4]DeviceInfo = undefined;
    var results: [4]ContextCreateResult = undefined;

    for (&devices) |*d| {
        d.* = .{
            .physical_device = 0, // Invalid
            .queue_family = 0,
            .device_name = "Invalid Device",
        };
    }

    parallelContextCreate(std.testing.allocator, &devices, &results, testCreator);

    for (results) |result| {
        try std.testing.expect(!result.success);
        try std.testing.expectEqual(@as(?i32, -1), result.error_code);
    }
}

test "parallel command record" {
    const testRecorder = struct {
        fn record(input: CommandBufferInput) CommandBufferResult {
            return .{
                .success = input.buffer_handle != 0,
                .error_code = null,
            };
        }
    }.record;

    var inputs: [8]CommandBufferInput = undefined;
    var results: [8]CommandBufferResult = undefined;

    for (&inputs, 0..) |*input, i| {
        input.* = .{
            .buffer_handle = @intCast(i + 1),
            .dispatch_x = 32,
            .dispatch_y = 32,
            .dispatch_z = 1,
            .pipeline = 100,
        };
    }

    parallelCommandRecord(&inputs, &results, testRecorder);

    for (results) |result| {
        try std.testing.expect(result.success);
    }
}

test "parallel buffer copy" {
    const testCopier = struct {
        fn copy(op: BufferCopyOp) BufferCopyResult {
            return .{
                .success = op.size > 0,
                .bytes_copied = op.size,
            };
        }
    }.copy;

    var ops: [8]BufferCopyOp = undefined;
    var results: [8]BufferCopyResult = undefined;

    for (&ops, 0..) |*op, i| {
        op.* = .{
            .src_buffer = @intCast(i),
            .dst_buffer = @intCast(i + 100),
            .src_offset = 0,
            .dst_offset = 0,
            .size = 1024,
        };
    }

    parallelBufferCopy(&ops, &results, testCopier);

    for (results) |result| {
        try std.testing.expect(result.success);
        try std.testing.expectEqual(@as(u64, 1024), result.bytes_copied);
    }
}

test "parallel buffer copy - zero size" {
    const testCopier = struct {
        fn copy(op: BufferCopyOp) BufferCopyResult {
            return .{
                .success = op.size > 0,
                .bytes_copied = op.size,
            };
        }
    }.copy;

    var ops: [4]BufferCopyOp = undefined;
    var results: [4]BufferCopyResult = undefined;

    for (&ops) |*op| {
        op.* = .{
            .src_buffer = 1,
            .dst_buffer = 2,
            .src_offset = 0,
            .dst_offset = 0,
            .size = 0, // Zero size
        };
    }

    parallelBufferCopy(&ops, &results, testCopier);

    for (results) |result| {
        try std.testing.expect(!result.success);
    }
}

test "ENG-8274: chunks are even and leave out nothing" {
    for ([_]usize{ 2, 63, 64, 65, 127, 128, 1000 }) |len| {
        const count = @min(len, MAX_CHUNKS);
        try std.testing.expectEqual(0, chunkStart(len, count, 0));
        try std.testing.expectEqual(len, chunkStart(len, count, count));
        for (0..count) |i| {
            const size = chunkStart(len, count, i + 1) - chunkStart(len, count, i);
            try std.testing.expect(size == len / count or size == len / count + 1);
        }
    }
}

test {
    _ = @import("parallel_test.zig");
}
