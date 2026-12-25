// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

const std = @import("std");
const err = @import("../vk/error.zig");
const types = @import("../vk/types.zig");
const recovery = @import("error_recovery.zig");

const testing = std.testing;
const DeviceLostHandler = recovery.DeviceLostHandler;
const DeviceLostChecker = recovery.DeviceLostChecker;
const RecreationError = recovery.RecreationError;
const quiet = recovery.DeviceLostConfig{ .recreation_delay_ms = 0, .max_recreation_attempts = 2, .enable_logging = false };

/// Fails with `failure` until it was called more than `failures` times
fn Flaky(comptime failure: anyerror) type {
    return struct {
        var calls: u32 = 0;
        var failures: u32 = 0;

        fn run() anyerror!u32 {
            calls += 1;
            return if (calls <= failures) failure else calls;
        }

        fn start(count: u32) *const fn () anyerror!u32 {
            calls = 0;
            failures = count;
            return run;
        }
    };
}

test "ENG-8270 retry gives up at once where another try cannot help" {
    const config = recovery.RetryConfig{ .base_delay_ms = 0, .max_retries = 2 };
    inline for (.{
        .{ error.Timeout, 3 },
        .{ error.DeviceLost, 1 },
        .{ error.FeatureNotPresent, 1 },
        .{ error.SomethingElse, 3 },
    }) |case| {
        const operation = Flaky(case[0]);
        try testing.expectError(case[0], recovery.retry(u32, config, operation.start(100)));
        try testing.expectEqual(case[1], operation.calls);
    }
    var all = config;
    all.transient_only = false;
    try testing.expectEqual(2, try recovery.retry(u32, all, Flaky(error.DeviceLost).start(1)));
}

test "ENG-8270 retry works with an error set of its own" {
    const operation = struct {
        fn run() error{Busy}!void {
            return error.Busy;
        }
    };
    try testing.expectError(error.Busy, recovery.retry(void, .{ .base_delay_ms = 0, .max_retries = 1 }, operation.run));
}

test "ENG-8270 retry survives extreme delays" {
    for ([_]f32{ 1e30, std.math.inf(f32), -1, std.math.nan(f32) }) |multiplier| {
        const config = recovery.RetryConfig{ .base_delay_ms = std.math.maxInt(u64), .max_delay_ms = 1, .backoff_multiplier = multiplier };
        try testing.expectEqual(3, try recovery.retry(u32, config, Flaky(error.Timeout).start(2)));
    }
}

test "ENG-8270 error contexts and summaries can be printed" {
    var collector = recovery.ErrorCollector.init(testing.allocator, 2);
    defer collector.deinit();
    collector.record(err.Error.DeviceLost, "submit", "gone");
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try collector.printSummary(&text.writer);
    try testing.expectEqualStrings("Error summary: 1 error(s)\n  - [submit] DeviceLost: gone (retries: 0)\n", text.written());

    var none = recovery.ErrorCollector.init(testing.allocator, 0);
    defer none.deinit();
    none.record(err.Error.DeviceLost, "submit", "gone");
    try testing.expectEqual(0, none.count());
}

/// A device that comes back when it is recreated
const App = struct {
    lost: bool = true,
    can_recreate: bool = true,
    recreated: u32 = 0,

    fn compute(self: *App) anyerror!u32 {
        return if (self.lost) error.DeviceLost else 42;
    }

    fn fail(_: *App) error{Other}!u32 {
        return error.Other;
    }

    fn recreate(user_data: ?*anyopaque) RecreationError!void {
        const self: *App = @ptrCast(@alignCast(user_data.?));
        self.recreated += 1;
        if (!self.can_recreate) return RecreationError.RecreationFailed;
        self.lost = false;
    }
};

test "ENG-8270 an operation runs again after the device came back" {
    var app = App{};
    var handler = DeviceLostHandler.init(testing.allocator, quiet);
    defer handler.deinit();
    var guard = try recovery.AutoUnregister(App).init(&handler, "device", &app, App.recreate, 1);
    // Whatever error set the operation has
    try testing.expectEqual(42, try handler.execute(u32, App.compute, &app));
    try testing.expectEqual(1, app.recreated);
    try testing.expectError(error.Other, recovery.withDeviceRecovery(&handler, u32, App.fail, &app));
    try testing.expectEqual(1, app.recreated);

    app = .{ .can_recreate = false };
    try testing.expectError(RecreationError.MaxAttemptsExceeded, handler.execute(u32, App.compute, &app));
    try testing.expectEqual(2, app.recreated);
    guard.deinit();
    try testing.expectEqual(0, handler.getStats().registered_resources);
}

test "ENG-8270 a checker returns every failure and recovers once" {
    var app = App{};
    var handler = DeviceLostHandler.init(testing.allocator, quiet);
    defer handler.deinit();
    try handler.registerResource("device", &app, App.recreate, 1);
    var checker = DeviceLostChecker.init(&handler);

    try checker.check(types.Result.success);
    try checker.check(@as(i32, 0));
    try testing.expectError(err.Error.OutOfHostMemory, checker.check(types.Result.error_out_of_host_memory));
    try testing.expectError(err.Error.OutOfHostMemory, checker.checkCatch(@as(i32, -1)));
    try testing.expectEqual(0, app.recreated);

    try testing.expectError(err.Error.DeviceLost, checker.check(types.Result.error_device_lost));
    try testing.expectError(err.Error.DeviceLost, checker.checkCatch(types.Result.error_device_lost));
    try testing.expectEqual(2, app.recreated);
    checker.auto_recover = false;
    try testing.expectError(err.Error.DeviceLost, checker.check(types.Result.error_device_lost));
    try testing.expectEqual(2, app.recreated);

    checker.auto_recover = true;
    app.can_recreate = false;
    try testing.expectError(RecreationError.MaxAttemptsExceeded, checker.check(types.Result.error_device_lost));
    try testing.expectError(err.Error.DeviceLost, checker.checkCatch(types.Result.error_device_lost));
    try testing.expectEqualStrings("DeviceLostChecker.checkCatch", handler.error_log.lastError().?.location);
}

test "ENG-8270 the global handler recovers an operation" {
    const Global = recovery.GlobalDeviceLostHandler;
    const operation = Flaky(error.DeviceLost);
    try testing.expectError(error.DeviceLost, recovery.withDeviceRecoverySimple(u32, operation.start(1)));
    Global.init(testing.allocator, quiet);
    defer Global.deinit();
    var app = App{};
    try Global.registerResource("device", &app, App.recreate, 1);
    try testing.expectEqual(2, try recovery.withDeviceRecoverySimple(u32, operation.start(1)));
    try testing.expectEqual(1, app.recreated);
    try testing.expectError(error.DeviceLost, recovery.withDeviceRecoverySimple(u32, operation.start(100)));
    try testing.expectEqual(3, operation.calls);
    try Global.handleDeviceLost();
}

test "ENG-8270 guards and results" {
    const add = struct {
        fn one(value: **u32) void {
            value.*.* += 1;
        }
        fn two(value: *u32) void {
            value.* += 2;
        }
    };
    var total: u32 = 0;
    {
        var guard = recovery.ResourceGuard(*u32).init(&total, add.one);
        defer guard.deinit();
        try testing.expectEqual(&total, guard.get().?.*);
        var released = recovery.ResourceGuard(*u32).init(&total, add.one);
        defer released.deinit();
        try testing.expectEqual(&total, released.release());
        try testing.expectEqual(null, released.get());
        var scope = recovery.ScopeGuard(*u32).init(&total, add.two);
        defer scope.deinit();
    }
    try testing.expectEqual(3, total);

    const Result = recovery.ResultWithContext(u32);
    try testing.expectEqual(5, try (Result{ .ok = 5 }).unwrap());
    const failed = Result{ .err = .{ .code = err.Error.Timeout, .context = .{
        .error_code = err.Error.Timeout,
        .location = "here",
        .message = "",
        .timestamp = 0,
        .retry_count = 0,
    } } };
    try testing.expect(failed.isErr() and !failed.isOk());
    try testing.expectError(err.Error.Timeout, failed.unwrap());
}
