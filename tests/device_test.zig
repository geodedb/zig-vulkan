// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Runs the higher-level features on every Vulkan device of the system, and
//! skips where there is none. scripts/test-validated.sh runs the same with the
//! validation layer.

test {
    _ = @import("keep_drivers.zig");
    _ = @import("device/binary_semaphores.zig");
    _ = @import("device/commands_test.zig");
    _ = @import("device/async_test.zig");
    _ = @import("device/graph_test.zig");
    _ = @import("device/pipeline_test.zig");
    _ = @import("device/queries_test.zig");
    _ = @import("device/docs_test.zig");
}
