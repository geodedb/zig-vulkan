// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! Descriptor Set Templates
//!
//! Provides cached descriptor update templates for faster descriptor set updates.
//! Instead of rebuilding VkWriteDescriptorSet arrays each frame, templates allow
//! pre-computing the update structure and only changing the actual resource handles.
//!
//! Features:
//! - Pre-compiled update templates
//! - Batch updates with minimal overhead
//! - Support for push descriptors
//! - Template caching by name
//!
//! Templates need a context for Vulkan 1.1 (`Options.min_api_version`), push
//! descriptors one with `Options.features.push_descriptor`.

const std = @import("std");
const types = @import("../vk/types.zig");
const err = @import("../vk/error.zig");
const Context = @import("../compute/context.zig").Context;

/// Entry in a descriptor update template
pub const TemplateEntry = struct {
    /// Binding index in the descriptor set
    binding: u32,
    /// Array element within the binding
    array_element: u32 = 0,
    /// Number of descriptors to update
    descriptor_count: u32 = 1,
    /// Type of descriptor
    descriptor_type: types.DescriptorType,
    /// Offset in the data blob where this entry's data starts
    offset: usize,
    /// Stride between array elements (0 for tightly packed ones)
    stride: usize = 0,
};

/// Data for buffer descriptor updates, laid out as Vulkan reads it
pub const BufferData = extern struct {
    buffer: ?types.Buffer = null,
    offset: u64 = 0,
    range: u64 = types.WHOLE_SIZE,
};

/// Data for image descriptor updates, laid out as Vulkan reads it
pub const ImageData = extern struct {
    sampler: ?types.Sampler = null,
    image_view: ?types.ImageView = null,
    image_layout: types.ImageLayout = .general,
};

/// Data for texel buffer views
pub const TexelBufferData = extern struct {
    buffer_view: ?types.BufferView = null,
};

/// Union of all descriptor data types
pub const DescriptorData = union {
    buffer: BufferData,
    image: ImageData,
    texel_buffer: TexelBufferData,
};

/// Alignment of the data for `UpdateTemplate.update`
pub const data_alignment = @alignOf(BufferData);

/// Pre-compiled descriptor update template
pub const UpdateTemplate = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,

    /// Vulkan descriptor update template handle
    handle: types.DescriptorUpdateTemplate,

    /// Template entries for reference
    entries: []const TemplateEntry,

    /// Associated descriptor set layout
    layout: types.DescriptorSetLayout,

    /// Size of the data blob needed for updates
    data_size: usize,

    /// Name for debugging
    name: []const u8,

    /// Copies `entries` and `name`. Returns FeatureNotPresent unless the
    /// context is for Vulkan 1.1 or later.
    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *Context,
        layout: types.DescriptorSetLayout,
        entries: []const TemplateEntry,
        name: []const u8,
    ) !Self {
        if (!ctx.supportsApiVersion(types.API_VERSION_1_1)) return err.Error.FeatureNotPresent;
        if (entries.len == 0) return err.Error.InvalidArgument;

        const vk_entries = try allocator.alloc(types.DescriptorUpdateTemplateEntry, entries.len);
        defer allocator.free(vk_entries);
        var data_size: usize = 0;
        for (entries, vk_entries) |entry, *vk_entry| {
            const size = descriptorSize(entry.descriptor_type) orelse return error.UnsupportedDescriptorType;
            if (entry.descriptor_count == 0 or entry.offset % data_alignment != 0) return err.Error.InvalidArgument;
            vk_entry.* = .{
                .dst_binding = entry.binding,
                .dst_array_element = entry.array_element,
                .descriptor_count = entry.descriptor_count,
                .descriptor_type = entry.descriptor_type,
                .offset = entry.offset,
                .stride = if (entry.stride > 0) entry.stride else size,
            };
            data_size = @max(data_size, entry.offset + vk_entry.stride * (entry.descriptor_count - 1) + size);
        }

        const owned_entries = try allocator.dupe(TemplateEntry, entries);
        errdefer allocator.free(owned_entries);
        const owned_name = try allocator.dupe(u8, name);
        errdefer allocator.free(owned_name);

        const create_info = types.DescriptorUpdateTemplateCreateInfo{
            .descriptor_update_entry_count = @intCast(vk_entries.len),
            .p_descriptor_update_entries = vk_entries.ptr,
            .descriptor_set_layout = layout,
        };
        var handle: types.DescriptorUpdateTemplate = undefined;
        const result = ctx.device_dispatch.vkCreateDescriptorUpdateTemplate.?(ctx.device, &create_info, null, &handle);
        if (result != .success) return err.fromVkResult(result);

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .handle = handle,
            .entries = owned_entries,
            .layout = layout,
            .data_size = data_size,
            .name = owned_name,
        };
    }

    pub fn deinit(self: *Self) void {
        self.ctx.device_dispatch.vkDestroyDescriptorUpdateTemplate.?(self.ctx.device, self.handle, null);
        self.allocator.free(self.entries);
        self.allocator.free(self.name);
        self.* = undefined;
    }

    /// Update a descriptor set using this template. Returns InvalidArgument if
    /// `data` is shorter than `data_size` or not aligned to `data_alignment`.
    pub fn update(self: *const Self, descriptor_set: types.DescriptorSet, data: []const u8) err.Error!void {
        if (data.len < self.data_size) return err.Error.InvalidArgument;
        if (!std.mem.isAligned(@intFromPtr(data.ptr), data_alignment)) return err.Error.InvalidArgument;
        self.ctx.device_dispatch.vkUpdateDescriptorSetWithTemplate.?(self.ctx.device, descriptor_set, self.handle, data.ptr);
    }
};

/// How many bytes of data one descriptor takes, or null if not supported
fn descriptorSize(descriptor_type: types.DescriptorType) ?usize {
    return switch (descriptor_type) {
        .uniform_buffer,
        .storage_buffer,
        .uniform_buffer_dynamic,
        .storage_buffer_dynamic,
        => @sizeOf(BufferData),

        .sampler,
        .combined_image_sampler,
        .sampled_image,
        .storage_image,
        .input_attachment,
        => @sizeOf(ImageData),

        .uniform_texel_buffer,
        .storage_texel_buffer,
        => @sizeOf(TexelBufferData),

        else => null,
    };
}

/// Builder for constructing update templates
pub const TemplateBuilder = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    entries: std.ArrayListUnmanaged(TemplateEntry),
    current_offset: usize = 0,

    pub fn init(allocator: std.mem.Allocator) Self {
        return .{
            .allocator = allocator,
            .entries = .empty,
        };
    }

    pub fn deinit(self: *Self) void {
        self.entries.deinit(self.allocator);
    }

    /// Add a buffer binding
    pub fn addBuffer(
        self: *Self,
        binding: u32,
        desc_type: types.DescriptorType,
    ) !*Self {
        try self.entries.append(self.allocator, .{
            .binding = binding,
            .descriptor_type = desc_type,
            .offset = self.current_offset,
            .descriptor_count = 1,
        });
        self.current_offset += @sizeOf(BufferData);
        return self;
    }

    /// Add a buffer array binding
    pub fn addBufferArray(
        self: *Self,
        binding: u32,
        desc_type: types.DescriptorType,
        count: u32,
    ) !*Self {
        try self.entries.append(self.allocator, .{
            .binding = binding,
            .descriptor_type = desc_type,
            .offset = self.current_offset,
            .descriptor_count = count,
            .stride = @sizeOf(BufferData),
        });
        self.current_offset += @sizeOf(BufferData) * count;
        return self;
    }

    /// Add an image/sampler binding
    pub fn addImage(
        self: *Self,
        binding: u32,
        desc_type: types.DescriptorType,
    ) !*Self {
        try self.entries.append(self.allocator, .{
            .binding = binding,
            .descriptor_type = desc_type,
            .offset = self.current_offset,
            .descriptor_count = 1,
        });
        self.current_offset += @sizeOf(ImageData);
        return self;
    }

    /// Add an image array binding
    pub fn addImageArray(
        self: *Self,
        binding: u32,
        desc_type: types.DescriptorType,
        count: u32,
    ) !*Self {
        try self.entries.append(self.allocator, .{
            .binding = binding,
            .descriptor_type = desc_type,
            .offset = self.current_offset,
            .descriptor_count = count,
            .stride = @sizeOf(ImageData),
        });
        self.current_offset += @sizeOf(ImageData) * count;
        return self;
    }

    /// Build the template
    pub fn build(
        self: *Self,
        ctx: *Context,
        layout: types.DescriptorSetLayout,
        name: []const u8,
    ) !UpdateTemplate {
        return UpdateTemplate.init(
            self.allocator,
            ctx,
            layout,
            self.entries.items,
            name,
        );
    }

    /// Get the required data size for updates
    pub fn getDataSize(self: Self) usize {
        return self.current_offset;
    }
};

/// Helper for building update data blobs
/// The blob needs `align(data_alignment)`. A range of 0 means the whole buffer
/// from the offset on.
/// All write methods include bounds checking to prevent buffer overflows.
pub const UpdateDataBuilder = struct {
    const Self = @This();

    data: []u8,
    offset: usize = 0,

    pub fn init(buffer: []u8) Self {
        return .{ .data = buffer };
    }

    /// Write buffer data at current offset
    /// Panics if write would exceed buffer capacity
    pub fn writeBuffer(self: *Self, buffer: ?types.Buffer, offset: u64, range: u64) *Self {
        const end = self.offset + @sizeOf(BufferData);
        if (end > self.data.len) {
            @panic("UpdateDataBuilder.writeBuffer: buffer overflow");
        }
        const buf_data = BufferData{
            .buffer = buffer,
            .offset = offset,
            .range = if (range == 0) types.WHOLE_SIZE else range,
        };
        @memcpy(
            self.data[self.offset..][0..@sizeOf(BufferData)],
            std.mem.asBytes(&buf_data),
        );
        self.offset = end;
        return self;
    }

    /// Write image data at current offset
    /// Panics if write would exceed buffer capacity
    pub fn writeImage(
        self: *Self,
        sampler: ?types.Sampler,
        image_view: ?types.ImageView,
        layout: types.ImageLayout,
    ) *Self {
        const end = self.offset + @sizeOf(ImageData);
        if (end > self.data.len) {
            @panic("UpdateDataBuilder.writeImage: buffer overflow");
        }
        const img_data = ImageData{
            .sampler = sampler,
            .image_view = image_view,
            .image_layout = layout,
        };
        @memcpy(
            self.data[self.offset..][0..@sizeOf(ImageData)],
            std.mem.asBytes(&img_data),
        );
        self.offset = end;
        return self;
    }

    /// Write buffer data at specific offset
    /// Panics if write would exceed buffer capacity
    pub fn writeBufferAt(self: *Self, at: usize, buffer: ?types.Buffer, offset: u64, range: u64) *Self {
        const end = at + @sizeOf(BufferData);
        if (end > self.data.len) {
            @panic("UpdateDataBuilder.writeBufferAt: buffer overflow");
        }
        const buf_data = BufferData{
            .buffer = buffer,
            .offset = offset,
            .range = if (range == 0) types.WHOLE_SIZE else range,
        };
        @memcpy(
            self.data[at..][0..@sizeOf(BufferData)],
            std.mem.asBytes(&buf_data),
        );
        return self;
    }

    /// Write image data at specific offset
    /// Panics if write would exceed buffer capacity
    pub fn writeImageAt(
        self: *Self,
        at: usize,
        sampler: ?types.Sampler,
        image_view: ?types.ImageView,
        layout: types.ImageLayout,
    ) *Self {
        const end = at + @sizeOf(ImageData);
        if (end > self.data.len) {
            @panic("UpdateDataBuilder.writeImageAt: buffer overflow");
        }
        const img_data = ImageData{
            .sampler = sampler,
            .image_view = image_view,
            .image_layout = layout,
        };
        @memcpy(
            self.data[at..][0..@sizeOf(ImageData)],
            std.mem.asBytes(&img_data),
        );
        return self;
    }

    /// Get remaining capacity in bytes
    pub fn remaining(self: Self) usize {
        return self.data.len -| self.offset;
    }

    /// Check if there's enough space for a buffer entry
    pub fn canWriteBuffer(self: Self) bool {
        return self.remaining() >= @sizeOf(BufferData);
    }

    /// Check if there's enough space for an image entry
    pub fn canWriteImage(self: Self) bool {
        return self.remaining() >= @sizeOf(ImageData);
    }

    /// Reset for reuse
    pub fn reset(self: *Self) *Self {
        self.offset = 0;
        return self;
    }
};

/// Cache for descriptor update templates
///
/// Ownership model: Each UpdateTemplate owns its name string. The cache uses
/// template.name as the hash map key, creating a lifecycle dependency where
/// the key is valid as long as the template exists. When removing templates,
/// always use remove() which handles cleanup correctly.
pub const TemplateCache = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    ctx: *Context,
    /// Maps template names to template pointers. Keys point to template-owned strings.
    templates: std.StringHashMapUnmanaged(*UpdateTemplate) = .empty,

    pub fn init(allocator: std.mem.Allocator, ctx: *Context) Self {
        return .{
            .allocator = allocator,
            .ctx = ctx,
        };
    }

    pub fn deinit(self: *Self) void {
        var iter = self.templates.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.*.deinit();
            self.allocator.destroy(entry.value_ptr.*);
        }
        self.templates.deinit(self.allocator);
    }

    /// Get or create a template. Returns InvalidArgument if the name stands for
    /// a template with another layout or other entries.
    pub fn getOrCreate(
        self: *Self,
        name: []const u8,
        layout: types.DescriptorSetLayout,
        entries: []const TemplateEntry,
    ) !*UpdateTemplate {
        if (self.templates.get(name)) |template| {
            if (template.layout != layout or template.entries.len != entries.len) return err.Error.InvalidArgument;
            for (template.entries, entries) |known, entry| {
                if (!std.meta.eql(known, entry)) return err.Error.InvalidArgument;
            }
            return template;
        }

        try self.templates.ensureUnusedCapacity(self.allocator, 1);
        const template = try self.allocator.create(UpdateTemplate);
        errdefer self.allocator.destroy(template);
        template.* = try UpdateTemplate.init(self.allocator, self.ctx, layout, entries, name);
        self.templates.putAssumeCapacityNoClobber(template.name, template);
        return template;
    }

    /// Get an existing template
    pub fn get(self: Self, name: []const u8) ?*UpdateTemplate {
        return self.templates.get(name);
    }

    /// Remove a template from cache
    pub fn remove(self: *Self, name: []const u8) void {
        if (self.templates.fetchRemove(name)) |entry| {
            entry.value.deinit();
            self.allocator.destroy(entry.value);
        }
    }

    /// Get number of cached templates
    pub fn count(self: Self) usize {
        return self.templates.count();
    }
};

/// Push descriptor update helper
///
/// Needs a pipeline layout whose set was made with
/// `DescriptorSetLayout.initPushDescriptor`.
pub const PushDescriptorUpdater = struct {
    const Self = @This();

    ctx: *Context,
    allocator: std.mem.Allocator,
    pushes: std.ArrayListUnmanaged(Push) = .empty,
    writes: std.ArrayListUnmanaged(types.WriteDescriptorSet) = .empty,

    const Push = struct {
        binding: u32,
        descriptor_type: types.DescriptorType,
        info: union(enum) {
            buffer: types.DescriptorBufferInfo,
            image: types.DescriptorImageInfo,
        },
    };

    pub fn init(allocator: std.mem.Allocator, ctx: *Context) Self {
        return .{ .ctx = ctx, .allocator = allocator };
    }

    pub fn deinit(self: *Self) void {
        self.pushes.deinit(self.allocator);
        self.writes.deinit(self.allocator);
        self.* = undefined;
    }

    /// Add a buffer to push. A range of 0 means the whole buffer from the
    /// offset on.
    pub fn pushBuffer(
        self: *Self,
        binding: u32,
        desc_type: types.DescriptorType,
        buffer: types.Buffer,
        offset: u64,
        range: u64,
    ) !void {
        // Vulkan has no dynamic offsets for push descriptors.
        if (desc_type != .uniform_buffer and desc_type != .storage_buffer) return err.Error.InvalidArgument;
        try self.pushes.append(self.allocator, .{
            .binding = binding,
            .descriptor_type = desc_type,
            .info = .{ .buffer = .{
                .buffer = buffer,
                .offset = offset,
                .range = if (range == 0) types.WHOLE_SIZE else range,
            } },
        });
    }

    /// Add an image to push
    pub fn pushImage(
        self: *Self,
        binding: u32,
        desc_type: types.DescriptorType,
        sampler: ?types.Sampler,
        image_view: ?types.ImageView,
        layout: types.ImageLayout,
    ) !void {
        try self.pushes.append(self.allocator, .{
            .binding = binding,
            .descriptor_type = desc_type,
            .info = .{ .image = .{ .sampler = sampler, .image_view = image_view, .image_layout = layout } },
        });
    }

    /// Record the update. Returns FeatureNotPresent unless the context has
    /// push descriptors.
    pub fn push(self: *Self, cmd: types.CommandBuffer, layout: types.PipelineLayout, set: u32) err.Error!void {
        if (!self.ctx.options.features.push_descriptor) return err.Error.FeatureNotPresent;
        if (self.pushes.items.len == 0) return;

        // Only now, as the list may have moved while it grew.
        self.writes.clearRetainingCapacity();
        self.writes.ensureTotalCapacity(self.allocator, self.pushes.items.len) catch return err.Error.OutOfHostMemory;
        for (self.pushes.items) |*entry| {
            var write = types.WriteDescriptorSet{
                .dst_set = null, // Not used for push descriptors
                .dst_binding = entry.binding,
                .descriptor_count = 1,
                .descriptor_type = entry.descriptor_type,
            };
            switch (entry.info) {
                .buffer => |*info| write.p_buffer_info = @ptrCast(info),
                .image => |*info| write.p_image_info = @ptrCast(info),
            }
            self.writes.appendAssumeCapacity(write);
        }
        self.ctx.device_dispatch.vkCmdPushDescriptorSetKHR.?(
            cmd,
            .compute,
            layout,
            set,
            @intCast(self.writes.items.len),
            self.writes.items.ptr,
        );
    }

    /// Reset for next frame
    pub fn reset(self: *Self) void {
        self.pushes.clearRetainingCapacity();
    }
};

// Tests
test {
    _ = @import("template_test.zig");
}

test "TemplateBuilder basic" {
    var builder = TemplateBuilder.init(std.testing.allocator);
    defer builder.deinit();

    _ = try builder.addBuffer(0, .uniform_buffer);
    _ = try builder.addBuffer(1, .storage_buffer);
    _ = try builder.addImage(2, .combined_image_sampler);

    try std.testing.expectEqual(@as(usize, 3), builder.entries.items.len);
    try std.testing.expectEqual(
        @sizeOf(BufferData) * 2 + @sizeOf(ImageData),
        builder.getDataSize(),
    );
}

test "UpdateDataBuilder" {
    var buffer: [256]u8 = undefined;
    var data_builder = UpdateDataBuilder.init(&buffer);

    _ = data_builder.writeBuffer(null, 0, 1024);
    try std.testing.expectEqual(@sizeOf(BufferData), data_builder.offset);

    _ = data_builder.writeImage(null, null, .general);
    try std.testing.expectEqual(@sizeOf(BufferData) + @sizeOf(ImageData), data_builder.offset);

    _ = data_builder.reset();
    try std.testing.expectEqual(@as(usize, 0), data_builder.offset);
}
