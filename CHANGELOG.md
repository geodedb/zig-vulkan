# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `parallelShaderPrecompile`, `parallelContextCreate`, `parallelCommandRecord` and `parallelBufferCopy` left results unwritten, without an error, when the thread pool was nearly full or was shutting down. The calling thread now does the work that the pool does not take. The chunks have even sizes: of 127 items, the last chunk had 64 (ENG-8274).
- `zig build test` runs the tests of `parallel`, which it left out (ENG-8274).

## [0.1.24] - 2026-12-22

### Changed

- `thread_pool` is a lazy dependency: builds with `-Dthread_pool=false` no longer fetch it. `zig build --fetch` on its own skips lazy packages; use `--fetch=all` to prepare an offline build (ENG-8108).
- `MockContext.allocations` is an array hash map, so lookups stay fast after many frees (ENG-8108).

### Fixed

- Readback memory falls back to host-coherent memory on devices without a host-cached type (ENG-8108).
- A failed `vkMapMemory` frees the memory and returns the error instead of an unmapped block (ENG-8108).
- `Context.probe` reports an allocation failure in the queue family query through `probe_error` (ENG-8108).
- The instance or device is destroyed when its function table cannot be loaded, also in `MultiDeviceContext` (ENG-8108).
- On Apple platforms, instances enumerate portability drivers such as MoltenVK, and devices that offer `VK_KHR_portability_subset` have it enabled (ENG-8108).
- `PooledAllocator` and `PooledBuffer` compile on Zig 0.16. Readback memory falls back to uncached coherent memory, a failed `vkMapMemory` is returned as an error, freed blocks are not freed again, and `compact` no longer invalidates live suballocations (ENG-8108).
- The usage pools (`RingBufferPool`, `BlockPool`, `LinearPool`, `PoolManager`) compile on Zig 0.16. They return `MemoryMapFailed` instead of an unmapped pool and release everything when creation fails. `RingBufferPool` no longer hands out memory that is still in use (ENG-8108).
- `Context.init` destroys the debug messenger when a later step fails (ENG-8108).
- Timing, compiler detection, sleeping (`retry`, `DeviceLostHandler`, `MemoryBudgetMonitor`) and the benchmark program compile for Windows, and so do all tests. CI compiles them for Windows and macOS with the new `test-compile` step (ENG-8108).
- `MemoryBudgetMonitor.poll` and `startPolling` compile in Debug builds on x86_64, where 128-bit atomics are not available (ENG-8108).
- `Buffer.read` and `readSlice` invalidate, and `write` and `writeSlice` flush, when the memory is not coherent, so reads no longer return stale data. `flush` and `invalidate` round their range to `nonCoherentAtomSize`. Code that uses `getMappedPtr` still has to call them itself (ENG-8108).
- `PooledAllocator.free` ignores every repeated free of an allocation with a warning, also after its memory was allocated again, instead of releasing memory that belongs to another allocation. Alignment padding stays available for allocation (ENG-8108).
- `PoolManager.getBlockPool` pointers stay valid when more pools are created. `PoolManager.block_pools` now holds pointers (ENG-8108).
- `RingBufferPool` and `BlockPool` offsets meet the device's storage and uniform buffer offset alignments, and for `BlockPool` the texel buffer alignment. Sizes near the integer limit return an error in all usage pools (ENG-8108).
- Instances enable `VK_KHR_get_physical_device_properties2` wherever it is offered, because `VK_KHR_portability_subset` depends on it (ENG-8108).
- `DescriptorSetLayout` copies its bindings instead of keeping the caller's slice (ENG-8108).
- `version` and `version_string` match the package version again (ENG-8108).

### Security

- Windows no longer searches the current directory or `PATH` for `vulkan-1.dll` (ENG-8108).
- macOS no longer searches the current directory for the Vulkan loader or MoltenVK (ENG-8108).

## [0.1.23] - 2026-12-21

### Changed

- Align thread-pool v0.2.12, otel v0.1.32 for Geode (SONNY-6477). Includes optional thread pool builds and strict non-CPU selection (SONNY-4874, SONNY-4966).

## [0.1.22] - 2026-12-14

### Changed

- Converge the OTel dependency on v0.1.31 for SONNY-6477.

## [0.1.21] - 2026-11-17

### Changed

- otel v0.1.29 -> v0.1.30, whose tree (slog, json, config, yaml, metrics, tls, grpc-zig v0.1.16) is on thread-pool v0.2.11, so this library and its consumers resolve a single otel and thread-pool (SONNY-6630).

## [0.1.15] - 2026-09-15

### Changed

- Converge grpc_zig v0.1.10 (GAP-0838 diamond sync).

## [0.1.14] - 2026-09-12

### Changed

- Converge thread_pool v0.2.7, fips v0.1.1, protobuf v0.1.5, config v0.1.13 (GAP-0838 diamond sync).

## [0.1.13] - 2026-09-12

### Changed

- Converge thread_pool v0.2.7, fips v0.1.1, protobuf v0.1.5 (GAP-0838 diamond sync).

## [0.1.0] - 2026-01-24

### Added

#### Core Features
- Basic Vulkan compute context with cross-platform support (Linux, Windows, macOS)
- Dynamic Vulkan loader with graceful degradation when Vulkan unavailable
- Buffer creation and memory management with usage hints (storage, staging, readback, uniform)
- SPIR-V shader module loading
- Compute pipeline creation with specialization constants and push constants
- Command buffer recording and submission
- Fence and semaphore synchronization
- Timeline semaphores for advanced synchronization
- Cross-queue synchronization utilities

#### Compute Graph
- Compute graph (DAG) for automatic dependency scheduling
- Multi-queue support with `TaskQueueHint`
- AsyncCoordinator integration (`submitAsync`, `submitAsyncAndWait`)
- DOT graph visualization export for debugging
- GPU timestamp profiling

#### Memory Management
- Pooled memory allocator with suballocation support
- Multi-device context for multi-GPU systems
- Memory pressure handling with eviction callbacks
- Memory budget monitoring and alerts

#### Shader Tooling
- GLSL to SPIR-V runtime compilation
- HLSL to SPIR-V compilation via DXC
- Shader reflection for automatic descriptor layout
- HotReloadablePipeline for shader hot-reload during development
- ShaderCache for compilation caching with disk persistence

#### Pipeline Features
- Pipeline cache with disk persistence
- Pipeline statistics queries
- Indirect dispatch support
- Descriptor update templates

#### Production Features
- Device lost recovery with automatic resource recreation
- Comprehensive error context with diagnostic suggestions
- Validation layer integration
- VkEvent type support for fine-grained GPU synchronization
- Debug labels for RenderDoc/NSight integration

#### Testing and CI
- Mock testing framework for CI without GPU
- Extension capability queries (subgroups, descriptor indexing, etc.)
- Timestamp queries for GPU profiling
- Benchmark regression tracking with configurable thresholds
- GPU runner support in GitLab CI
- API documentation generation

#### Examples
- Example compute shaders for ML operations (ReLU, softmax, conv2d)
- Example compute shaders for algorithms (reduction, prefix sum)

[Unreleased]: https://gitlab.com/devnw/zig/vulkan/-/compare/v0.1.0...main
[0.1.0]: https://gitlab.com/devnw/zig/vulkan/-/releases/v0.1.0
