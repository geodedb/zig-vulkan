// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2025 CodePros

//! GLSL to SPIR-V Compilation Wrapper
//!
//! Provides utilities for compiling GLSL shaders to SPIR-V bytecode.
//! The compilers are external programs, which run at runtime.
//!
//! ## Runtime Compilation
//!
//! ```zig
//! const glsl = @import("vulkan").glsl;
//!
//! // Compile GLSL source to SPIR-V
//! var result = try glsl.compile(allocator, .{
//!     .source = @embedFile("shader.comp"),
//!     .stage = .compute,
//! });
//! defer result.deinit();
//!
//! // Use the compiled SPIR-V
//! var shader = try ShaderModule.initFromSpirv(&ctx, result.spirv);
//! ```
//!
//! ## Build-time Compilation
//!
//! For production, prefer to compile shaders in build.zig:
//!
//! ```zig
//! const glslc = b.addSystemCommand(&.{ "glslc", "-fshader-stage=compute", "-o" });
//! const spirv = glslc.addOutputFileArg("compute.spv");
//! glslc.addFileArg(b.path("shaders/compute.glsl"));
//! exe.root_module.addAnonymousImport("compute_shader", .{ .root_source_file = spirv });
//! // In the program: ShaderModule.initFromBytes(&ctx, @embedFile("compute_shader"))
//! ```
//!
//! ## Requirements
//!
//! Runtime compilation requires one of:
//! - glslc (from Vulkan SDK)
//! - glslangValidator (from Vulkan SDK)
//!
//! HLSL needs dxc, the DirectX Shader Compiler.
//!
//! The compiler is searched in PATH and common installation locations. When a
//! shader does not compile, the messages of the compiler are logged.

const std = @import("std");
const shader_tool = @import("shader_tool.zig");
const shader_cache = @import("shader_cache.zig");

pub const ShaderCache = shader_cache.ShaderCache;
pub const ShaderCacheConfig = shader_cache.ShaderCacheConfig;
pub const compileWithCache = shader_cache.compileWithCache;

/// Shader stage for compilation
pub const ShaderStage = enum {
    vertex,
    fragment,
    compute,
    geometry,
    tessellation_control,
    tessellation_evaluation,
    ray_generation,
    ray_intersection,
    ray_any_hit,
    ray_closest_hit,
    ray_miss,
    task,
    mesh,

    /// Get the glslc stage flag
    pub fn toGlslcFlag(self: ShaderStage) []const u8 {
        return switch (self) {
            .vertex => "-fshader-stage=vertex",
            .fragment => "-fshader-stage=fragment",
            .compute => "-fshader-stage=compute",
            .geometry => "-fshader-stage=geometry",
            .tessellation_control => "-fshader-stage=tesscontrol",
            .tessellation_evaluation => "-fshader-stage=tesseval",
            .ray_generation => "-fshader-stage=rgen",
            .ray_intersection => "-fshader-stage=rint",
            .ray_any_hit => "-fshader-stage=rahit",
            .ray_closest_hit => "-fshader-stage=rchit",
            .ray_miss => "-fshader-stage=rmiss",
            .task => "-fshader-stage=task",
            .mesh => "-fshader-stage=mesh",
        };
    }

    /// Get file extension for shader stage
    pub fn fileExtension(self: ShaderStage) []const u8 {
        return switch (self) {
            .vertex => ".vert",
            .fragment => ".frag",
            .compute => ".comp",
            .geometry => ".geom",
            .tessellation_control => ".tesc",
            .tessellation_evaluation => ".tese",
            .ray_generation => ".rgen",
            .ray_intersection => ".rint",
            .ray_any_hit => ".rahit",
            .ray_closest_hit => ".rchit",
            .ray_miss => ".rmiss",
            .task => ".task",
            .mesh => ".mesh",
        };
    }
};

/// GLSL version/profile
pub const GlslVersion = enum {
    @"450",
    @"460",

    pub fn toString(self: GlslVersion) []const u8 {
        return switch (self) {
            .@"450" => "450",
            .@"460" => "460",
        };
    }
};

/// Optimization level for shader compilation
pub const OptimizationLevel = enum {
    /// No optimization (debug)
    none,
    /// Size optimization
    size,
    /// Performance optimization
    performance,

    pub fn toGlslcFlag(self: OptimizationLevel) ?[]const u8 {
        return switch (self) {
            .none => "-O0",
            .size => "-Os",
            .performance => "-O",
        };
    }
};

/// Compilation options
pub const CompileOptions = struct {
    /// GLSL source code
    source: []const u8,
    /// Shader stage
    stage: ShaderStage,
    /// Name of the entry point in the SPIR-V. In the source it is always
    /// `main`. Only glslangValidator can give it another name.
    entry_point: []const u8 = "main",
    /// GLSL version for sources without a `#version` line
    version: GlslVersion = .@"450",
    /// Optimization level
    optimization: OptimizationLevel = .performance,
    /// Generate debug info
    debug_info: bool = false,
    /// Target Vulkan version (e.g., "1.0", "1.1", "1.2", "1.3")
    target_vulkan: []const u8 = "1.0",
    /// Additional defines (name=value pairs)
    defines: []const Define = &.{},
    /// Include paths for #include directives
    include_paths: []const []const u8 = &.{},
};

/// Preprocessor define
pub const Define = struct {
    name: []const u8,
    value: ?[]const u8 = null,
};

/// Compilation result
pub const CompileResult = struct {
    /// Compiled SPIR-V bytecode (as u32 words)
    spirv: []const u32,
    /// Allocator used (for cleanup)
    allocator: std.mem.Allocator,

    pub fn deinit(self: *CompileResult) void {
        self.allocator.free(self.spirv);
        self.* = undefined;
    }
};

/// Compilation error
pub const CompileError = error{
    /// No GLSL compiler found on system
    CompilerNotFound,
    /// Compilation failed (syntax error, etc.)
    CompilationFailed,
    /// Invalid shader source
    InvalidSource,
    /// Out of memory
    OutOfMemory,
    /// I/O error during compilation
    IoError,
    /// Process execution failed
    ProcessError,
};

/// Compiler backend
pub const CompilerBackend = enum {
    glslc,
    glslang_validator,

    pub fn executable(self: CompilerBackend) []const u8 {
        return switch (self) {
            .glslc => "glslc",
            .glslang_validator => "glslangValidator",
        };
    }
};

/// GLSL compiler wrapper
pub const Compiler = struct {
    allocator: std.mem.Allocator,
    backend: CompilerBackend,
    compiler_path: []const u8,

    const Self = @This();

    /// Find and initialize a GLSL compiler
    pub fn init(allocator: std.mem.Allocator) CompileError!Self {
        // Try to find glslc first (preferred)
        if (shader_tool.find(allocator, "glslc")) |path| {
            return Self{
                .allocator = allocator,
                .backend = .glslc,
                .compiler_path = path,
            };
        }

        // Fall back to glslangValidator
        if (shader_tool.find(allocator, "glslangValidator")) |path| {
            return Self{
                .allocator = allocator,
                .backend = .glslang_validator,
                .compiler_path = path,
            };
        }

        return CompileError.CompilerNotFound;
    }

    /// Initialize with a specific compiler path, which must outlive this struct
    pub fn initWithPath(allocator: std.mem.Allocator, path: []const u8, backend: CompilerBackend) Self {
        return Self{
            .allocator = allocator,
            .backend = backend,
            .compiler_path = path,
        };
    }

    pub fn deinit(self: *Self) void {
        self.* = undefined;
    }

    /// Compile GLSL source to SPIR-V
    pub fn compile(self: Self, options: CompileOptions) CompileError!CompileResult {
        var arguments = shader_tool.Arguments.init(self.allocator);
        defer arguments.deinit();
        try arguments.add(&.{self.compiler_path});
        switch (self.backend) {
            .glslc => try addGlslcArguments(&arguments, options),
            .glslang_validator => try addGlslangArguments(&arguments, options),
        }
        try arguments.addPreprocessor(options.defines, options.include_paths);

        const version_line = switch (options.version) {
            inline else => |version| "#version " ++ @tagName(version) ++ "\n#line 1\n",
        };
        return shader_tool.compile(self.allocator, &arguments, .{
            .source = .{ if (hasVersionLine(options.source)) "" else version_line, options.source },
            .extension = ".glsl",
            .output_flag = "-o",
        });
    }

    fn addGlslcArguments(arguments: *shader_tool.Arguments, options: CompileOptions) CompileError!void {
        // glslc ignores the name of the entry point for GLSL.
        if (!std.mem.eql(u8, options.entry_point, "main")) {
            std.log.warn("[glsl] glslc cannot name the entry point '{s}'", .{options.entry_point});
            return CompileError.InvalidSource;
        }
        try arguments.add(&.{options.stage.toGlslcFlag()});
        try arguments.print("--target-env=vulkan{s}", .{options.target_vulkan});
        if (options.optimization.toGlslcFlag()) |flag| try arguments.add(&.{flag});
        if (options.debug_info) try arguments.add(&.{"-g"});
    }

    fn addGlslangArguments(arguments: *shader_tool.Arguments, options: CompileOptions) CompileError!void {
        // The stages have the names of the file extensions, without the dot.
        try arguments.add(&.{ "-V", "-S", options.stage.fileExtension()[1..], "--target-env" });
        try arguments.print("vulkan{s}", .{options.target_vulkan});
        try arguments.add(&.{ "-e", options.entry_point, "--source-entrypoint", "main" });
        switch (options.optimization) {
            .none => try arguments.add(&.{"-Od"}),
            .size => try arguments.add(&.{"-Os"}),
            .performance => {},
        }
        if (options.debug_info) try arguments.add(&.{"-g"});
    }

    fn hasVersionLine(source: []const u8) bool {
        var lines = std.mem.splitScalar(u8, source, '\n');
        while (lines.next()) |line| {
            const directive = std.mem.trimStart(u8, line, " \t");
            if (!std.mem.startsWith(u8, directive, "#")) continue;
            if (std.mem.startsWith(u8, std.mem.trimStart(u8, directive[1..], " \t"), "version")) return true;
        }
        return false;
    }
};

/// Check if a GLSL compiler is available on the system
pub fn isCompilerAvailable() bool {
    const allocator = std.heap.page_allocator;
    var compiler = Compiler.init(allocator) catch return false;
    compiler.deinit();
    return true;
}

/// Convenience function to compile GLSL to SPIR-V
pub fn compile(allocator: std.mem.Allocator, options: CompileOptions) CompileError!CompileResult {
    var compiler = try Compiler.init(allocator);
    defer compiler.deinit();
    return compiler.compile(options);
}

/// Compile GLSL file to SPIR-V. Includes are relative to the file.
pub fn compileFile(allocator: std.mem.Allocator, path: []const u8, stage: ShaderStage) CompileError!CompileResult {
    const max_source_size = 10 * 1024 * 1024;
    const source = std.Io.Dir.cwd().readFileAlloc(
        shader_tool.getIo(),
        path,
        allocator,
        .limited(max_source_size),
    ) catch |e| return if (e == error.OutOfMemory) CompileError.OutOfMemory else CompileError.IoError;
    defer allocator.free(source);

    return compile(allocator, .{
        .source = source,
        .stage = stage,
        .include_paths = &.{std.fs.path.dirname(path) orelse "."},
    });
}

// =============================================================================
// HLSL Compilation Support
// =============================================================================

/// HLSL shader model
pub const HlslShaderModel = enum {
    sm_6_0,
    sm_6_1,
    sm_6_2,
    sm_6_3,
    sm_6_4,
    sm_6_5,
    sm_6_6,
    sm_6_7,

    pub fn toString(self: HlslShaderModel) []const u8 {
        return switch (self) {
            .sm_6_0 => "6_0",
            .sm_6_1 => "6_1",
            .sm_6_2 => "6_2",
            .sm_6_3 => "6_3",
            .sm_6_4 => "6_4",
            .sm_6_5 => "6_5",
            .sm_6_6 => "6_6",
            .sm_6_7 => "6_7",
        };
    }
};

/// HLSL target profile for DXC
pub const HlslProfile = struct {
    stage: ShaderStage,
    shader_model: HlslShaderModel,

    pub fn toProfileString(self: HlslProfile, buf: []u8) []const u8 {
        const stage_prefix = switch (self.stage) {
            .compute => "cs",
            .vertex => "vs",
            .fragment => "ps",
            .geometry => "gs",
            .tessellation_control => "hs",
            .tessellation_evaluation => "ds",
            .ray_generation => "lib",
            .ray_intersection => "lib",
            .ray_any_hit => "lib",
            .ray_closest_hit => "lib",
            .ray_miss => "lib",
            .task => "as",
            .mesh => "ms",
        };
        return std.fmt.bufPrint(buf, "{s}_{s}", .{ stage_prefix, self.shader_model.toString() }) catch "cs_6_0";
    }
};

/// HLSL compilation options
pub const HlslCompileOptions = struct {
    /// HLSL source code
    source: []const u8,
    /// Shader stage
    stage: ShaderStage,
    /// Entry point name
    entry_point: []const u8 = "main",
    /// Shader model. Ray tracing stages need 6.3, 16-bit types 6.2.
    shader_model: HlslShaderModel = .sm_6_0,
    /// Optimization level
    optimization: OptimizationLevel = .performance,
    /// Generate debug info
    debug_info: bool = false,
    /// Target Vulkan version
    target_vulkan: []const u8 = "1.0",
    /// Additional defines
    defines: []const Define = &.{},
    /// Include paths
    include_paths: []const []const u8 = &.{},
    /// Enable 16-bit types
    enable_16bit_types: bool = false,
    /// Matrix row-major layout
    row_major_matrices: bool = false,
};

/// HLSL compiler (DXC) wrapper
pub const HlslCompiler = struct {
    allocator: std.mem.Allocator,
    dxc_path: []const u8,

    const Self = @This();

    /// Find and initialize DXC compiler
    pub fn init(allocator: std.mem.Allocator) CompileError!Self {
        if (shader_tool.find(allocator, "dxc")) |path| {
            return Self{
                .allocator = allocator,
                .dxc_path = path,
            };
        }
        return CompileError.CompilerNotFound;
    }

    /// Initialize with specific DXC path, which must outlive this struct
    pub fn initWithPath(allocator: std.mem.Allocator, path: []const u8) Self {
        return Self{
            .allocator = allocator,
            .dxc_path = path,
        };
    }

    pub fn deinit(self: *Self) void {
        self.* = undefined;
    }

    /// Compile HLSL to SPIR-V
    pub fn compile(self: Self, options: HlslCompileOptions) CompileError!CompileResult {
        return self.compileAndLog(options, true);
    }

    fn compileAndLog(self: Self, options: HlslCompileOptions, log_failure: bool) CompileError!CompileResult {
        var arguments = shader_tool.Arguments.init(self.allocator);
        defer arguments.deinit();
        try arguments.add(&.{ self.dxc_path, "-spirv" });
        try arguments.print("-fspv-target-env=vulkan{s}", .{options.target_vulkan});

        var profile_buf: [32]u8 = undefined;
        const profile = HlslProfile{ .stage = options.stage, .shader_model = options.shader_model };
        try arguments.add(&.{ "-T", profile.toProfileString(&profile_buf), "-E", options.entry_point });
        try arguments.add(&.{switch (options.optimization) {
            .none => "-Od",
            .size => "-O1", // DXC has nothing for size
            .performance => "-O3",
        }});
        if (options.debug_info) try arguments.add(&.{"-Zi"});
        if (options.enable_16bit_types) try arguments.add(&.{"-enable-16bit-types"});
        if (options.row_major_matrices) try arguments.add(&.{"-Zpr"});
        try arguments.addPreprocessor(options.defines, options.include_paths);

        return shader_tool.compile(self.allocator, &arguments, .{
            .source = .{ "", options.source },
            .extension = ".hlsl",
            .output_flag = "-Fo",
            .log_failure = log_failure,
        });
    }
};

/// Check if HLSL compiler (DXC) is available
pub fn isHlslCompilerAvailable() bool {
    const allocator = std.heap.page_allocator;
    var compiler = HlslCompiler.init(allocator) catch return false;
    compiler.deinit();
    return true;
}

// =============================================================================
// Compiler Availability Detection
// =============================================================================

/// Compiler availability information
pub const CompilerInfo = struct {
    /// Whether GLSL compiler is available
    glsl_available: bool = false,
    /// Whether HLSL compiler (DXC) is available
    hlsl_available: bool = false,
    /// GLSL compiler backend in use
    glsl_backend: ?CompilerBackend = null,
    /// GLSL compiler path
    glsl_path: ?[]const u8 = null,
    /// DXC compiler path
    dxc_path: ?[]const u8 = null,
    /// DXC version (if detected), owned
    dxc_version: ?[]const u8 = null,
    /// Maximum supported shader model
    max_shader_model: ?HlslShaderModel = null,

    /// Free the version. `allocator` is the one given to `detectCompilers`.
    pub fn deinit(self: *CompilerInfo, allocator: std.mem.Allocator) void {
        if (self.dxc_version) |version| allocator.free(version);
        self.* = undefined;
    }

    pub fn format(self: CompilerInfo, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.writeAll("CompilerInfo{\n");
        try writer.print("  GLSL: {s}\n", .{if (self.glsl_available) "available" else "not found"});
        if (self.glsl_backend) |backend| {
            try writer.print("    Backend: {s}\n", .{backend.executable()});
        }
        try writer.print("  HLSL (DXC): {s}\n", .{if (self.hlsl_available) "available" else "not found"});
        if (self.dxc_version) |ver| {
            try writer.print("    Version: {s}\n", .{ver});
        }
        if (self.max_shader_model) |sm| {
            try writer.print("    Max SM: {s}\n", .{sm.toString()});
        }
        try writer.writeAll("}");
    }
};

/// Detect all available shader compilers. Free the result with `deinit`.
pub fn detectCompilers(allocator: std.mem.Allocator) CompilerInfo {
    var info = CompilerInfo{};

    // Check GLSL compiler
    if (Compiler.init(allocator)) |compiler| {
        info.glsl_available = true;
        info.glsl_backend = compiler.backend;
        info.glsl_path = compiler.compiler_path;
    } else |_| {}

    // Check HLSL compiler
    if (HlslCompiler.init(allocator)) |compiler| {
        info.hlsl_available = true;
        info.dxc_path = compiler.dxc_path;

        // Try to detect DXC version
        info.dxc_version = detectDxcVersion(allocator, compiler.dxc_path);
        info.max_shader_model = detectMaxShaderModel(compiler);
    } else |_| {}

    return info;
}

fn detectDxcVersion(allocator: std.mem.Allocator, dxc_path: []const u8) ?[]const u8 {
    const result = shader_tool.spawn(allocator, &.{ dxc_path, "--version" }) catch return null;
    defer allocator.free(result.stdout);
    defer allocator.free(result.stderr);

    // "libdxcompiler.so: 1.8(...)(1.8.2407.7)", or without the colon
    var lines = std.mem.tokenizeAny(u8, result.stdout, "\r\n");
    const line = lines.next() orelse return null;
    const start = if (std.mem.indexOf(u8, line, ": ")) |colon| colon + 2 else 0;
    return allocator.dupe(u8, line[start..]) catch null;
}

fn detectMaxShaderModel(compiler: HlslCompiler) ?HlslShaderModel {
    var models = std.mem.reverseIterator(std.enums.values(HlslShaderModel));
    while (models.next()) |model| {
        var result = compiler.compileAndLog(.{
            .source = "[numthreads(1, 1, 1)] void main() {}",
            .stage = .compute,
            .shader_model = model,
        }, false) catch continue;
        result.deinit();
        return model;
    }
    return null;
}

/// Compile HLSL to SPIR-V
pub fn compileHlsl(allocator: std.mem.Allocator, options: HlslCompileOptions) CompileError!CompileResult {
    var compiler = try HlslCompiler.init(allocator);
    defer compiler.deinit();
    return compiler.compile(options);
}

// =============================================================================
// Unified Shader Compiler
// =============================================================================

/// Source language for shader compilation
pub const SourceLanguage = enum {
    glsl,
    hlsl,
};

/// Unified shader compilation options
pub const UnifiedCompileOptions = struct {
    /// Shader source code
    source: []const u8,
    /// Source language
    language: SourceLanguage,
    /// Shader stage
    stage: ShaderStage,
    /// Entry point name
    entry_point: []const u8 = "main",
    /// Optimization level
    optimization: OptimizationLevel = .performance,
    /// Generate debug info
    debug_info: bool = false,
    /// Target Vulkan version
    target_vulkan: []const u8 = "1.0",
    /// Additional defines
    defines: []const Define = &.{},
    /// Include paths
    include_paths: []const []const u8 = &.{},
};

/// Unified shader compiler supporting both GLSL and HLSL
pub const UnifiedCompiler = struct {
    allocator: std.mem.Allocator,
    glsl_compiler: ?Compiler,
    hlsl_compiler: ?HlslCompiler,

    const Self = @This();

    /// Initialize with all available compilers
    pub fn init(allocator: std.mem.Allocator) Self {
        return Self{
            .allocator = allocator,
            .glsl_compiler = Compiler.init(allocator) catch null,
            .hlsl_compiler = HlslCompiler.init(allocator) catch null,
        };
    }

    pub fn deinit(self: *Self) void {
        if (self.glsl_compiler) |*c| c.deinit();
        if (self.hlsl_compiler) |*c| c.deinit();
    }

    /// Check if a language is supported
    pub fn supportsLanguage(self: Self, lang: SourceLanguage) bool {
        return switch (lang) {
            .glsl => self.glsl_compiler != null,
            .hlsl => self.hlsl_compiler != null,
        };
    }

    /// Compile shader to SPIR-V
    pub fn compile(self: Self, options: UnifiedCompileOptions) CompileError!CompileResult {
        switch (options.language) {
            .glsl => {
                const compiler = self.glsl_compiler orelse return CompileError.CompilerNotFound;
                return compiler.compile(.{
                    .source = options.source,
                    .stage = options.stage,
                    .entry_point = options.entry_point,
                    .optimization = options.optimization,
                    .debug_info = options.debug_info,
                    .target_vulkan = options.target_vulkan,
                    .defines = options.defines,
                    .include_paths = options.include_paths,
                });
            },
            .hlsl => {
                const compiler = self.hlsl_compiler orelse return CompileError.CompilerNotFound;
                return compiler.compile(.{
                    .source = options.source,
                    .stage = options.stage,
                    .entry_point = options.entry_point,
                    .optimization = options.optimization,
                    .debug_info = options.debug_info,
                    .target_vulkan = options.target_vulkan,
                    .defines = options.defines,
                    .include_paths = options.include_paths,
                });
            },
        }
    }

    /// Get available languages
    pub fn getAvailableLanguages(self: Self) []const SourceLanguage {
        if (self.glsl_compiler != null) {
            return if (self.hlsl_compiler != null) &.{ .glsl, .hlsl } else &.{.glsl};
        }
        return if (self.hlsl_compiler != null) &.{.hlsl} else &.{};
    }
};

/// Convenience function to compile any shader
pub fn compileShader(allocator: std.mem.Allocator, options: UnifiedCompileOptions) CompileError!CompileResult {
    var compiler = UnifiedCompiler.init(allocator);
    defer compiler.deinit();
    return compiler.compile(options);
}

/// Detect source language from file extension
pub fn detectLanguage(path: []const u8) ?SourceLanguage {
    const ext = std.fs.path.extension(path);

    // GLSL extensions
    if (std.mem.eql(u8, ext, ".glsl") or
        std.mem.eql(u8, ext, ".vert") or
        std.mem.eql(u8, ext, ".frag") or
        std.mem.eql(u8, ext, ".comp") or
        std.mem.eql(u8, ext, ".geom") or
        std.mem.eql(u8, ext, ".tesc") or
        std.mem.eql(u8, ext, ".tese"))
    {
        return .glsl;
    }

    // HLSL extensions
    if (std.mem.eql(u8, ext, ".hlsl") or
        std.mem.eql(u8, ext, ".hlsli") or
        std.mem.eql(u8, ext, ".fx") or
        std.mem.eql(u8, ext, ".csh") or
        std.mem.eql(u8, ext, ".vsh") or
        std.mem.eql(u8, ext, ".psh"))
    {
        return .hlsl;
    }

    return null;
}

// =============================================================================
// Tests
// =============================================================================

test {
    _ = @import("glsl_test.zig");
}

test "HlslShaderModel toString" {
    try std.testing.expectEqualStrings("6_0", HlslShaderModel.sm_6_0.toString());
    try std.testing.expectEqualStrings("6_5", HlslShaderModel.sm_6_5.toString());
}

test "HlslProfile toProfileString" {
    var buf: [32]u8 = undefined;
    const profile = HlslProfile{ .stage = .compute, .shader_model = .sm_6_0 };
    try std.testing.expectEqualStrings("cs_6_0", profile.toProfileString(&buf));
}

test "detectLanguage" {
    try std.testing.expectEqual(SourceLanguage.glsl, detectLanguage("shader.glsl").?);
    try std.testing.expectEqual(SourceLanguage.glsl, detectLanguage("shader.comp").?);
    try std.testing.expectEqual(SourceLanguage.hlsl, detectLanguage("shader.hlsl").?);
    try std.testing.expect(detectLanguage("shader.unknown") == null);
}

test "ShaderStage file extensions" {
    try std.testing.expectEqualStrings(".comp", ShaderStage.compute.fileExtension());
    try std.testing.expectEqualStrings(".vert", ShaderStage.vertex.fileExtension());
    try std.testing.expectEqualStrings(".frag", ShaderStage.fragment.fileExtension());
}

test "ShaderStage glslc flags" {
    try std.testing.expectEqualStrings("-fshader-stage=compute", ShaderStage.compute.toGlslcFlag());
    try std.testing.expectEqualStrings("-fshader-stage=vertex", ShaderStage.vertex.toGlslcFlag());
}

test "OptimizationLevel flags" {
    try std.testing.expectEqualStrings("-O0", OptimizationLevel.none.toGlslcFlag().?);
    try std.testing.expectEqualStrings("-O", OptimizationLevel.performance.toGlslcFlag().?);
}

test "GlslVersion toString" {
    try std.testing.expectEqualStrings("450", GlslVersion.@"450".toString());
    try std.testing.expectEqualStrings("460", GlslVersion.@"460".toString());
}

test "CompileOptions defaults" {
    const opts = CompileOptions{
        .source = "void main() {}",
        .stage = .compute,
    };
    try std.testing.expectEqualStrings("main", opts.entry_point);
    try std.testing.expectEqual(GlslVersion.@"450", opts.version);
    try std.testing.expectEqual(OptimizationLevel.performance, opts.optimization);
}
