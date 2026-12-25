# Zig Vulkan Compute Library

A production-grade GPU compute library for Zig, providing a clean, safe API for Vulkan compute operations. Version 0.1.24.

## Status

| Aspect | Info |
|--------|------|
| API Stability | Beta |
| Zig Version | 0.16.0+ |
| Platforms | Linux, Windows (Vulkan-capable) |

## Features

### Core Features

| Feature | Status |
|---------|--------|
| Dynamic Vulkan loading | :white_check_mark: |
| Cross-platform (Linux, Windows, macOS) | :white_check_mark: |
| Graceful degradation when Vulkan unavailable | :white_check_mark: |
| Compute pipeline creation and dispatch | :white_check_mark: |
| Buffer management (staging, storage, readback) | :white_check_mark: |
| SPIR-V shader module loading with validation | :white_check_mark: |
| Memory management with usage hints | :white_check_mark: |
| Command buffer recording | :white_check_mark: |
| Synchronization primitives | :white_check_mark: |
| Timestamp queries for benchmarking | :white_check_mark: |
| Validation layer support | :white_check_mark: |
| Specialization constants | :white_check_mark: |
| Push constants | :white_check_mark: |
| Indirect dispatch | :white_check_mark: |

### Advanced Features

| Feature | Status |
|---------|--------|
| Pooled memory allocator (suballocation) | :white_check_mark: |
| Multi-queue support | :white_check_mark: |
| Timeline semaphores | :white_check_mark: |
| Cross-queue synchronization | :white_check_mark: |
| Async compute coordinator | :white_check_mark: |
| Compute graph (DAG scheduling) | :white_check_mark: |
| Multi-device context | :white_check_mark: |
| Pipeline cache (with disk persistence) | :white_check_mark: |
| Pipeline statistics queries | :white_check_mark: |

Timeline semaphores, pipeline statistics, push descriptors and queues for
transfers have to be requested with `Options.features`, see [Context](#context).

### Production Features

| Feature | Status |
|---------|--------|
| Device lost recovery | :white_check_mark: |
| Memory pressure handling | :white_check_mark: |
| Memory budget monitoring | :white_check_mark: |
| Comprehensive error context | :white_check_mark: |
| Error diagnostics and suggestions | :white_check_mark: |

### Developer Experience

| Feature | Status |
|---------|--------|
| GLSL to SPIR-V compilation | :white_check_mark: |
| HLSL to SPIR-V compilation (DXC) | :white_check_mark: |
| Shader reflection | :white_check_mark: |
| Shader hot-reload | :white_check_mark: |
| Debug labels (RenderDoc/NSight) | :white_check_mark: |
| GPU profiling | :white_check_mark: |

### Extension Support

| Extension | Status |
|-----------|--------|
| Subgroup operations (query) | :white_check_mark: |
| Descriptor indexing (query only) | :white_check_mark: |
| Push descriptors | :white_check_mark: |
| Descriptor update templates | :white_check_mark: |
| Cooperative matrices (query only) | :white_check_mark: |
| Memory budget | :white_check_mark: |
| Ray tracing (query only) | :white_check_mark: |
| Mesh shaders (query only) | :white_check_mark: |

## Requirements

- Zig 0.16.0 or later
- Vulkan runtime (optional at compile time, required at runtime for GPU operations)

## Installation

Add to your `build.zig.zon`:

```zig
.dependencies = .{
    .vulkan = .{
        .url = "https://gitlab.com/devnw/zig/vulkan/-/archive/main/vulkan-main.tar.gz",
        .hash = "...",
    },
},
```

Then in your `build.zig`:

```zig
const vulkan_dep = b.dependency("vulkan", .{
    .target = target,
    .optimize = optimize,
});
exe.root_module.addImport("vulkan", vulkan_dep.module("vulkan"));
```

## Quick Start

```zig
const std = @import("std");
const vulkan = @import("vulkan");

pub fn main() !void {
    var gpa = std.heap.DebugAllocator(.{}).init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    // Check if Vulkan is available
    if (!vulkan.isAvailable()) {
        std.debug.print("Vulkan not available\n", .{});
        return error.VulkanUnavailable;
    }

    // Create a compute context
    var ctx = try vulkan.Context.init(allocator, .{
        .enable_validation = true,  // Enable for debugging
        .prefer_discrete = true,    // Prefer dedicated GPU
    });
    defer ctx.deinit();

    // Print device info
    const info = ctx.deviceInfo();
    std.debug.print("Using: {s}\n", .{info.getName()});

    // Create buffers
    var staging = try vulkan.Buffer.init(&ctx, 4096, .staging);
    defer staging.deinit(&ctx);

    var storage = try vulkan.Buffer.init(&ctx, 4096, .storage);
    defer storage.deinit(&ctx);

    // Write data to staging buffer
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try staging.writeSlice(f32, &data);

    // Record and submit commands...
}
```

## Probing the System

Check Vulkan availability without creating a full context:

```zig
var result = vulkan.probe(allocator);
defer result.deinit(allocator);

if (result.isAvailable()) {
    std.debug.print("Found {} device(s)\n", .{result.device_count});
    for (result.devices) |dev| {
        std.debug.print("  {s} - {s}\n", .{
            dev.getName(),
            @tagName(dev.device_type),
        });
    }
}
```

Probe once, or while a context exists. The Vulkan loader unloads the drivers with
the last instance, and the driver of NVIDIA cannot be loaded again after about 18
times in one process: its devices are then missing without an error.

## Project Structure

```text
vulkan/
├── src/
│   ├── lib.zig              # Public API
│   ├── vk/                  # Low-level Vulkan bindings
│   │   ├── types.zig        # Type definitions
│   │   ├── loader.zig       # Dynamic loader
│   │   └── error.zig        # Error handling
│   ├── compute/             # High-level compute API
│   │   ├── context.zig      # Context management
│   │   ├── buffer.zig       # Buffer operations
│   │   ├── pipeline.zig     # Compute pipelines
│   │   ├── command.zig      # Command buffers
│   │   ├── queue.zig        # Multi-queue support
│   │   ├── extensions.zig   # Extension capabilities
│   │   ├── multi_device.zig # Multi-GPU support
│   │   ├── graph.zig        # Compute graph
│   │   ├── graph_*.zig      # Its submission, profiler and DOT export
│   │   ├── async_compute.zig # Async coordination
│   │   ├── sync_events.zig  # Named sync points, GPU events
│   │   ├── device_features.zig # Optional device features
│   │   ├── hot_pipeline.zig # Pipelines that follow their shader file
│   │   └── profiling.zig    # GPU profiling
│   ├── util/                # Utilities
│   │   ├── allocator.zig    # Memory allocation
│   │   ├── pooled_allocator.zig  # Suballocation
│   │   ├── glsl.zig         # Shader compilation
│   │   ├── shader_tool.zig  # Running the shader compilers
│   │   ├── shader_cache.zig # Cache of compiled shaders
│   │   ├── reflection.zig   # SPIR-V reflection
│   │   ├── error_recovery.zig # Device recovery
│   │   ├── hot_reload.zig   # Shader hot-reload
│   │   └── debug_labels.zig # Debug markers
│   ├── descriptor/          # Descriptor management
│   │   └── template.zig     # Update templates
│   ├── memory/              # Memory pools
│   │   └── usage_pools.zig  # Usage-based pools
│   ├── command/             # Command helpers
│   │   └── batch.zig        # Batch recording
│   └── pipeline/            # Pipeline helpers
│       └── variants.zig     # Shader variants
├── tests/                   # Integration tests
├── bench/                   # Benchmarks
├── examples/                # Example programs
└── docs/                    # Documentation
```

## Building

```bash
# Build library
zig build

# Run unit tests
zig build test

# Run integration tests (requires Vulkan)
zig build test-integration

# The same with the Khronos validation layer, on every device. Any report fails.
scripts/test-validated.sh

# Fail if the tests find fewer devices than this
VULKAN_TEST_MIN_DEVICES=1 zig build test-integration

# Build examples
zig build examples

# Run the probe example
zig build probe

# Run benchmarks
zig build bench
```

## Cross-Compilation

```bash
# Linux ARM64
zig build -Dtarget=aarch64-linux-gnu

# Windows
zig build -Dtarget=x86_64-windows-gnu

# macOS
zig build -Dtarget=aarch64-macos
```

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md) - Design and module structure

## API Overview

### Context

The main entry point for GPU compute operations.

```zig
var ctx = try vulkan.Context.init(allocator, .{
    .app_name = "my_app",
    .enable_validation = true,
    .prefer_discrete = true,
    .enable_timestamps = true,
});
defer ctx.deinit();
```

Some features of a device have to be requested. `Context.init` returns
`FeatureNotPresent` or `ExtensionNotPresent` if the device lacks one, except for
`dedicated_queues`, which then uses the compute queue:

```zig
var ctx = try vulkan.Context.init(allocator, .{
    .features = .{
        .timeline_semaphore = true, // TimelineSemaphore; needs Vulkan 1.2
        .dedicated_queues = true, // Transfers beside compute work
        .pipeline_statistics = true, // PipelineStatisticsQuery, ComputeProfiler
        .push_descriptor = true, // PushDescriptorUpdater
    },
});
```

### Buffers

GPU memory buffers with different usage patterns:

| Usage | Description | Memory Type |
|-------|-------------|-------------|
| `.storage` | GPU read/write | Device-local |
| `.staging` | CPU to GPU upload | Host-visible |
| `.readback` | GPU to CPU download | Host-visible |
| `.uniform` | Constant data | Host-visible |

### Pipelines

Load SPIR-V shaders and create compute pipelines:

```zig
var shader = try vulkan.ShaderModule.initFromBytes(&ctx, @embedFile("shader.spv"));
defer shader.deinit();

var layout = try vulkan.DescriptorSetLayout.init(&ctx, &.{
    .{ .binding = 0, .descriptor_type = .storage_buffer },
    .{ .binding = 1, .descriptor_type = .storage_buffer },
});
defer layout.deinit();

var pipeline = try vulkan.ComputePipeline.init(&ctx, shader, "main", layout, null);
defer pipeline.deinit();
```

### Pipeline Cache

Disk-backed pipeline cache for faster startup:

```zig
var cache = try vulkan.PersistentPipelineCache.init(&ctx, .{
    .cache_path = "pipeline_cache.bin",
    .auto_save = true,
});
defer cache.deinit(); // Auto-saves on deinit

// Use cache for pipeline creation
var pipeline = try vulkan.ComputePipeline.initWithCache(
    &ctx,
    shader,
    "main",
    layout,
    null,
    cache.getInner().*,
);
defer pipeline.deinit();
cache.recordPipelineCreated();
```

### Command Recording

Record and submit GPU commands:

```zig
var cmd = try vulkan.CommandBuffer.init(&ctx);
defer cmd.deinit();

try cmd.begin();
pipeline.bind(cmd.getHandle());
pipeline.bindDescriptorSet(cmd.getHandle(), descriptor_set);
pipeline.dispatch(cmd.getHandle(), 64, 1, 1);
try cmd.end();

try vulkan.Submission.submitAndWait(&ctx, cmd);
```

### Compute Graph

DAG-based task scheduling with automatic barriers:

```zig
var graph = vulkan.ComputeGraph.init(allocator, &ctx);
defer graph.deinit();

const input = try graph.registerResource("input", input_buffer.handle, size);
const output = try graph.registerResource("output", output_buffer.handle, size);

_ = try graph.addTask(.{
    .name = "process",
    .pipeline = pipeline.pipeline,
    .layout = pipeline.layout,
    .descriptor_sets = &.{descriptor_set},
    .workgroups = .{ 64, 1, 1 },
    .resources = &.{
        .{ .handle = input, .access = .read },
        .{ .handle = output, .access = .write },
    },
});

// Submit it and wait, or record it with `execute(cmd)` after `compile()`
_ = try graph.submit(.{});
```

Tasks that share a resource run in the order in which they were added, unless
both only read it.

### Async Compute

Frames of transfers and dispatches, several at a time. The coordinator finds the
dependencies in `reads` and `writes`, and places all barriers and semaphores:

```zig
var coordinator = try vulkan.AsyncCoordinator.init(&ctx, allocator, .{ .frame_count = 2 });
defer coordinator.deinit();

try coordinator.beginFrame();
try coordinator.scheduleTransfer(&staging, &gpu_buffer, .upload);
try coordinator.scheduleCompute(.{
    .pipeline = pipeline.pipeline,
    .layout = pipeline.layout,
    .descriptor_sets = &.{descriptor_set},
    .workgroups = .{ 64, 1, 1 },
    .writes = &.{.write(gpu_buffer.handle)},
});
try coordinator.scheduleTransfer(&gpu_buffer, &readback, .download);
try coordinator.endFrame();
try coordinator.waitAll();
```

With `Options.features` `timeline_semaphore` and `dedicated_queues`, transfers
run on a queue of their own if the device has one. If you wrote a buffer outside
the coordinator, say on which queue before its first use there, or its contents
can be lost:

```zig
try coordinator.declareOwner(&gpu_buffer, .compute);
```

### Memory Pressure Handling

Automatic resource eviction when memory is constrained:

```zig
var handler = vulkan.MemoryPressureHandler.init(allocator, &ctx, .{
    .warning_threshold = 0.8,
    .critical_threshold = 0.95,
    .auto_evict = true,
});
defer handler.deinit();

// fn evictCache(user_data: ?*anyopaque, bytes_needed: usize) vulkan.EvictionResult
// Lower priority = evicted first
try handler.registerResource("cache_buffer", &cache, evictCache, 0, cache_size);

if (!handler.checkAndEvict(bytes_needed)) return error.OutOfDeviceMemory;
```

### Device Lost Recovery

Automatic recovery from GPU hangs:

```zig
var recovery = vulkan.DeviceLostHandler.init(allocator, .{
    .max_recreation_attempts = 3,
});
defer recovery.deinit();

// fn recreateBuffer(user_data: ?*anyopaque) vulkan.RecreationError!void
// Register the context itself with the highest priority.
try recovery.registerResource("my_buffer", &buffer, recreateBuffer, 10);

// On device lost, call:
try recovery.handleDeviceLost(); // Recreates resources by priority
```

### Shader Compilation

Runtime GLSL/HLSL to SPIR-V, with `glslc` or `glslangValidator` and with `dxc`,
which have to be installed:

```zig
// GLSL
if (vulkan.glsl.isCompilerAvailable()) {
    var result = try vulkan.glsl.compile(allocator, .{
        .source = glsl_source,
        .stage = .compute,
    });
    defer result.deinit();
    // Use result.spirv
}

// HLSL (via DXC)
if (vulkan.glsl.isHlslCompilerAvailable()) {
    var result = try vulkan.glsl.compileHlsl(allocator, .{
        .source = hlsl_source,
        .stage = .compute,
        .shader_model = .sm_6_5,
        .target_vulkan = "1.1",
    });
    defer result.deinit();
}
```

## Error Handling

All errors are returned as Zig errors with descriptive names:

```zig
const ctx = vulkan.Context.init(allocator, .{}) catch |err| {
    std.debug.print("Error: {s}\n", .{vulkan.describeError(err)});

    // Get recovery suggestions
    const suggestions = vulkan.Diagnostics.getSuggestions(err);
    for (suggestions) |s| {
        std.debug.print("  Suggestion: {s}\n", .{s});
    }
    return err;
};
```

Common errors:

- `VulkanUnavailable` - Vulkan loader not found
- `NoDevices` - No Vulkan devices found
- `NoComputeQueue` - No compute-capable queue
- `OutOfDeviceMemory` - GPU memory exhausted
- `DeviceLost` - GPU crashed or hung

## Extension Capabilities

Query device capabilities. Create the context with
`.min_api_version = vulkan.vk.API_VERSION_1_1`, because the subgroup properties
are not part of Vulkan 1.0:

```zig
const caps = vulkan.queryAllCapabilities(&ctx, allocator);

if (caps.subgroup) |subgroup| {
    std.debug.print("Subgroup size: {}\n", .{subgroup.subgroup_size});
}

if (caps.cooperative_matrix) |matrix| {
    defer allocator.free(matrix.configurations);
    // Use cooperative matrices for ML workloads if matrix.isAvailable()
}

// Memory budget
const budget = vulkan.queryMemoryBudget(&ctx);
for (0..budget.heap_count) |i| {
    std.debug.print("Heap {}: {} MB / {} MB\n", .{
        i,
        budget.heaps[i].usage / (1024 * 1024),
        budget.heaps[i].budget / (1024 * 1024),
    });
}
```

## Observability

`vulkan` ships an opt-in OpenTelemetry seam. Build with
`-Dwith_otel=true` to compile in instrumentation; the default
(`-Dwith_otel=false`) leaves every span site as a comptime no-op so
the optimizer eliminates the entry/exit calls and the `otel`
dependency is never fetched.

Public Vulkan boundaries emit exactly one span per call, named
`vulkan.{operation}` with the OpenTelemetry `gpu.*` semantic-convention
attributes:

- `gpu.system = "vulkan"`
- `gpu.operation = <method>` (e.g. `queue_submit`, `device_wait_idle`,
  `pipeline_create`, `queue_wait_idle`)

The instrumented entry points are:

| Operation                          | Span name                  | Extra attributes                                        |
|------------------------------------|----------------------------|---------------------------------------------------------|
| `Submission.submit`                | `vulkan.queue_submit`      | `vulkan.cmd_buffer_count`                               |
| `QueueManager.submitCompute`       | `vulkan.queue_submit`      | `vulkan.queue_family="compute"`, `vulkan.cmd_buffer_count` |
| `QueueManager.submitTransfer`      | `vulkan.queue_submit`      | `vulkan.queue_family="transfer"` (or `compute` fallback), `vulkan.cmd_buffer_count` |
| `QueueManager.submitAsyncCompute`  | `vulkan.queue_submit`      | `vulkan.queue_family="async_compute"` (or `compute` fallback), `vulkan.cmd_buffer_count` |
| `Submission.waitQueueIdle`         | `vulkan.queue_wait_idle`   | --                                                      |
| `Context.waitIdle`                 | `vulkan.device_wait_idle`  | --                                                      |
| `ComputePipeline.init`             | `vulkan.pipeline_create`   | -- (no shader bytecode or pipeline state in attrs)      |

Per-record command-buffer ops are deliberately NOT instrumented (high
volume, low signal). Telemetry is non-fatal: every emit and attribute
write is `catch {}`-discarded so a failed exporter or attribute-set
OOM can never propagate into GPU operations.

```bash
zig build test                  # default: -Dwith_otel=false (no-op)
zig build test -Dwith_otel=true # otel compiled in, spans emitted
```

When enabled, the consumer's process bootstrap calls
`vulkan.observability_init.Otel.init(allocator, "service-name")` and
parks the returned value at a stable address (a `var` in `main` or a
heap allocation), then calls `installGlobals(&that_value)` so the
seam can publish its tracer pointer.

For the full integration recipe and template files, see
`otel/docs/integration/RECIPE.md` in the otel repo.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Ensure tests pass: `zig build test`
4. Ensure formatting: `zig fmt --check src tests bench examples`
5. Submit a merge request

## License

Apache-2.0 License - see [LICENSE](LICENSE) for details.

## Related Projects

- [CUDA Compute Library](../cuda) - CUDA sibling library (planned)
- [Geode](https://gitlab.com/devnw/geode) - Graph database using this library
