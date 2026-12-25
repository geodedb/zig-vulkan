// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! GraphViz export of a compute graph

const std = @import("std");
const ComputeGraph = @import("graph.zig").ComputeGraph;

/// Write the graph in the DOT language
pub fn write(graph: *const ComputeGraph, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll(
        \\digraph ComputeGraph {
        \\    rankdir=TB;
        \\    node [shape=box, style=filled];
        \\
        \\    subgraph cluster_resources {
        \\        label="Resources";
        \\        style=dashed;
        \\        node [shape=ellipse, fillcolor=lightblue];
        \\
    );
    for (graph.resources.items, 0..) |resource, id| {
        try writer.print("        R{d} [label=\"", .{id});
        try writeEscaped(writer, resource.name);
        try writer.print("\\n({d} bytes)\"];\n", .{resource.size});
    }
    try writer.writeAll("    }\n\n    // Tasks\n");
    for (graph.tasks.items) |task| {
        try writer.print("    T{d} [label=\"", .{task.id});
        try writeEscaped(writer, task.name);
        try writer.print("\", fillcolor={s}];\n", .{switch (task.queue_hint) {
            .compute => "lightyellow",
            .transfer => "lightgreen",
            .auto => "lightgray",
        }});
    }
    try writer.writeAll("\n    // Dependencies\n");
    for (graph.tasks.items) |task| {
        for (task.dependencies.items) |dependency| try writer.print("    T{d} -> T{d};\n", .{ dependency, task.id });
    }
    try writer.writeAll("\n    // Resource usage\n");
    for (graph.tasks.items) |task| {
        for (task.resources) |usage| {
            if (usage.access.isRead()) try writer.print("    R{d} -> T{d} [style=dashed];\n", .{ usage.handle.id, task.id });
            if (usage.access.isWrite()) try writer.print("    T{d} -> R{d} [style=dashed];\n", .{ task.id, usage.handle.id });
        }
    }
    try writer.writeAll("}\n");
}

/// The inside of a quoted DOT string
fn writeEscaped(writer: *std.Io.Writer, text: []const u8) std.Io.Writer.Error!void {
    for (text) |byte| switch (byte) {
        '"', '\\' => try writer.print("\\{c}", .{byte}),
        '\n' => try writer.writeAll("\\n"),
        else => try writer.writeByte(byte),
    };
}
