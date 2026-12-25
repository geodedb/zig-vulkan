// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Blocking sleep that works on every target. `std.c.nanosleep` does not exist
//! on Windows. Internal to the package.

const std = @import("std");

/// Block the calling thread for at least `milliseconds`.
pub fn sleepMs(milliseconds: u64) void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const duration = std.Io.Duration.fromNanoseconds(@as(i96, milliseconds) * std.time.ns_per_ms);
    // Only a task of an Io can be canceled, and nothing here runs as one.
    io.sleep(duration, .awake) catch |e| switch (e) {
        error.Canceled => {},
    };
}

test "ENG-8108 sleepMs waits" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const start = std.Io.Clock.awake.now(io).nanoseconds;
    sleepMs(5);
    // Windows timers tick every 15.6 ms and may round down by a fraction.
    try std.testing.expect(std.Io.Clock.awake.now(io).nanoseconds - start >= 4 * std.time.ns_per_ms);
}
