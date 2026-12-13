# softgl

A small software rasterizer with a GLSL-like C++ shader language. Everything is
header-only, the pipeline runs on a work-stealing thread pool, and shading is
evaluated four pixels at a time.

The project started as an exercise: OpenGL tutorials explain the API, but not
how the pipeline fits together. softgl implements the interesting parts —
shader linking, task/mesh/fragment stages, compute dispatch, triangle setup,
perspective-correct interpolation, tile binning and parallel rasterization.

## Features

- **Shader language in C++.** `TASK_SHADER`, `MESH_SHADER` and `FRAGMENT_SHADER`
  declare stages; `UNIFORM`, `ATTRIBUTE_IN`, `VARYING_OUT`, `VARYING`,
  `FLAT_VARYING_OUT` and `FLAT_VARYING` declare their interfaces. Names and
  types are checked when the program is linked.
- **Task, mesh and fragment stages.** A task shader culls work and emits mesh
  workgroups through a payload queue. A mesh shader writes vertices plus
  triangle indices, or a plain triangle list. A fragment shader runs once per
  2x2 quad.
- **Workgroup execution.** A task, mesh or compute shader can declare a local
  size. Each local invocation is a coroutine. `SHARED` memory belongs to one
  workgroup. `co_await barrier()` suspends the invocation until every local
  invocation arrives, then releases the whole phase together.
- **Compute.** `COMPUTE_SHADER` runs workgroups on the graphics work-stealing
  pool. Every shader uses `GROUP_MAIN()`. `co_return` completes an invocation.
  `co_await barrier()` suspends it until its workgroup completes the phase.
  `SHARED` declares workgroup memory. `BUFFER`
  exposes read-only or read-write storage buffers, and `atomicAdd`, `atomicMin`,
  `atomicMax` and the other atomics operate on them. `dispatch` records a
  compute launch as workgroup counts and `Queue::submit` runs it.
  `COMPUTE_SHADER` declares the three workgroup dimensions
  `gl_LocalSizeX/Y/Z`, and `dispatch_indirect` reads a
  `VkDispatchIndirectCommand`-style `DispatchIndirect` record at submit.
- **Indirect mesh tasks.** `CommandBuffer::draw_indirect` reads
  `MeshTasksIndirect` records. Each record supplies a task count and a base
  instance. The record array is caller owned and lives through submit.
  `gl_DrawID` and `gl_BaseInstance` reach the task and mesh stages.
- **Blending.** Each pipeline owns a `PipelineState`: culling, depth
  test/write, the depth comparison and blending. The blend state selects
  source and destination factors and the operation for color and alpha.
- **Record and submit.** `CommandBuffer` records render passes, pipeline and
  descriptor binds, push constants, draws and dispatches. `Queue::submit`
  replays the recording synchronously; `reset` discards it.
- **Runtime textures.** `Texture2D` uses one type for RGBA8, sRGB and RGBA32F
  data, with an optional mip chain. `Texture3D` samples a volume at an explicit
  level of detail for voxel cone tracing.
- **Ray queries.** `gl::Tracing` is a two-level BVH over triangle meshes and
  instances, built with parallel binned SAH. `gl::RayQuery` and `gl::RayQueryLanes` run
  the GLSL ray query state machine in compute and fragment shaders.
- **Parallel by default.** Job groups, compute work, mesh work, binning and
  tile rasterization all use the same work-stealing job system.
- **No external renderer.** softgl has no dependencies. Windowed examples use
  `MiniFB`, image decoding uses `stb_image`.

## Layout

```
include/softgl/          public API (header-only)
  math.hpp               vec2/vec3/vec4, mat4 and camera helpers
  lane.hpp               4-wide scalar and vector math
  texture.hpp            Texture2D with runtime formats and mip generation
  texture3d.hpp          Texture3D sampling with an explicit level of detail
  tracing.hpp            BVH builder, gl::Tracing and shader ray queries
  shader.hpp             shader macros, RenderProgram/ComputeProgram and DescriptorSet
  pipeline.hpp           PipelineState, GraphicsPipeline and ComputePipeline
  command_buffer.hpp     attachment views, CommandBuffer recording and Queue submit
  job_system.hpp         work-stealing thread pool
  softgl.hpp             umbrella header

examples/
  triangle/              minimal one-triangle program
  blend/                 offscreen blend check
  compute/               storage buffers, shared memory and atomics
  terrain/               task culling and mesh tessellation
  meshlet/               clustered mesh with task and mesh culling
  flight_helmet/         Filament-style PBR renderer, view and benchmark
    ibl.hpp              environment map, SH, DFG and shadow helpers
  rayquery/              rasterized spheres with ray queried shadows (view and bench)
  cornell_box/           Cornell box with glass and metal spheres, view and bench
  vct/                   voxel cone traced reference scene, view and bench
  ddgi/                  ray queried irradiance probes using the VCT scene

third_party/stb/         stb_image.h
glm/                     external math library, not used by softgl
minifb/                  submodule
assets/                  local model and texture data (not in git)
tools/                   asset conversion scripts
CMakeLists.txt
```

## Build

Initialize the submodules once:

```sh
git submodule update --init --recursive
```

Then configure and build:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOFTGL_NATIVE=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `SOFTGL_BUILD_EXAMPLES` | `ON` | Build the example programs. |
| `SOFTGL_NATIVE` | `OFF` | Add `-march=native` / `/arch:AVX2`. |
| `SOFTGL_FAST_MATH` | `ON` | Add `-ffast-math` / `/fp:fast`. |
| `BUILD_TESTING` | `ON` | Register the command buffer regression check with CTest. |

`SOFTGL_NATIVE` is recommended for local runs; leave it off for redistributable
binaries.

The API is header-only, so a program can also include `include/softgl` directly
and link with its own build system. The only required compile option is
`-fms-extensions` for Clang/GCC, because the shader macros use anonymous
structs.

## Run

```sh
./build/examples/triangle/triangle        # esc quits
./build/examples/blend/blend              # offscreen blend check
./build/examples/compute/compute          # compute storage/atomics check
./build/examples/terrain/terrain          # keys 1-4 change tessellation
./build/examples/meshlet/meshlet_view     # grid of clustered tori
./build/examples/meshlet/meshlet_bench 60 frame_meshlet.ppm 3 0
./build/examples/flight_helmet/helmet_view
./build/examples/flight_helmet/helmet_bench assets/flight_helmet 60 frame.ppm
./build/examples/rayquery/rayquery_view      # real-time ray queried shadows
./build/examples/rayquery/rayquery_bench 3 frame_rayquery.ppm
./build/examples/cornell_box/cornell_view      # real-time Cornell box
./build/examples/cornell_box/cornell_bench 3 frame_cornell.ppm
./build/examples/vct/vct_view                  # voxel cone traced indirect light
./build/examples/vct/vct_bench 3 frame_vct.ppm
./build/examples/ddgi/ddgi_view                # dynamic diffuse GI, same VCT assets
./build/examples/ddgi/ddgi_bench assets/vct 3 frame_ddgi.ppm
./build/examples/ddgi/ddgi_check assets/vct     # numeric and rendering checks
```

`meshlet_view` orbits with the left mouse button, zooms with the wheel, switches
between the cluster and triangle mesh paths with `m`, selects culling with
`1`-`4` (none, cone, frustum, both), and toggles auto rotation with space.
`meshlet_bench` takes `[frames] [output.ppm] [culling] [mode]`.

`helmet_view` rotates while the left mouse button is held. `helmet_bench` takes
`[asset-dir] [frames] [output.ppm]` and prints average, median and percentile
frame times. `rayquery_view` orbits while the left mouse button is held, zooms
with the wheel, toggles the shadows with `s` and auto rotation with space.
`rayquery_bench` takes `[frames] [output.ppm]`.

`cornell_view` orbits while the left mouse button is held, zooms with the
wheel, toggles the shadows with `s`, toggles the reflected and refracted rays
with `b`, and toggles auto rotation with space. Both programs take an optional
asset directory (`assets/cbox` by default). `cornell_bench` takes
[asset-dir] [frames] [output.ppm].

`vct_view` renders the reference voxel cone tracing scene: the Cornell box with
a dragon, a bunny and a glass monkey. It orbits and zooms like the other views.
`s` toggles the voxel traced shadows, `b` the mirror and glass cones, `g` the indirect
light and `r` the glossy reflection. The example takes an optional asset
directory and volume resolution (`assets/vct` and `64` by default). `vct_bench`
takes [asset-dir] [frames] [output.ppm] [voxel-dim] [gi] [glossy] [bounce]
[shadows] [cache] [box-voxelization]. Set the last argument to 1 to measure
voxelization with BoxQuery. A full rebuild streams triangles by default.

Set `SOFTGL_THREADS` to override the worker count (for example
`SOFTGL_THREADS=4`).

`ddgi_view` shares the VCT models, materials, placements and camera. Drag to
orbit, use the wheel to zoom, and press space to rotate. `g` toggles indirect
diffuse light, `s` toggles ray queried shadows, `b` toggles reflection and
refraction, `p` shows depth-tested probes, `t` toggles temporal sampling,
`l` switches the light between
bright and dim, and `r` clears probe history. Light changes converge over
subsequent frames. The view takes [asset-dir] [probe-dim] [rays-per-probe],
defaulting to `assets/vct`, `8` and `128`.

`ddgi_bench` takes [asset-dir] [frames] [output.ppm] [probe-dim] [rays]
[warmup] [gi] [specular] [shadows] [light] [show-probes] [temporal]. Defaults are
`assets/vct 3 frame_ddgi.ppm 8 128 16 1 1 1 1 0 1`. Warmup updates only the
probe field. Every measured frame updates it again; no frame cache is used.
`ddgi_check` runs numeric checks without assets, and adds rendering checks
when an asset directory is supplied.

The DDGI example stores 6x6 directional irradiance and 12x12 distance moments
per probe in octahedral maps. Rotated sphere samples, temporal blending,
visibility-weighted trilinear interpolation and normal/view bias follow
[Ray-Traced Irradiance Fields](https://jcgt.org/published/0008/02/01/).
Probe rays read the previous field for diffuse multi-bounce lighting. Separate
trace and blend compute passes avoid feedback races. At setup, `gl::BoxQuery`
checks the full reach of each probe and the space between receiver cells and
the lamp. An empty probe domain skips probe rays. A glass-free receiver cell
uses an any-hit ray for shadows. Other cells trace closest hits for glass
transmission.
Each pixel uses one closest-hit camera query. Its hit supplies the position,
material and normals for lighting and glossy rays. The scene geometry stays
static. Probes inside surfaces are disabled at startup. There is no probe relocation
or scrolling. Direct lighting uses 32 samples on the shared lamp mesh. Each
sample uses the emitter cosine, inverse square distance, surface response, and
ray transmittance. The lamp emits into the room. Gamma output and the glossy
lobe follow the VCT example. A stationary view uses eight lamp samples and
four glossy samples per pixel per frame. It averages four frames in linear
light. Camera motion and `temporal=0` use all 32 lamp and 16 glossy samples
per frame. Setting changes clear the pixel history. The temporal history
uses about 20 MiB at 660x660. Probe updates run on every frame.
Shadow rays exclude the emissive lamp. Each hit on the translucent head
attenuates the ray by the shared opacity and material tint.
Glossy secondary hits use lit surface colour plus DDGI to retain the VCT
material approximation. Probe hits apply the shared diffuse reflectivity,
so a pure metal contributes no diffuse bounce.
Glass bends the ray at its first interface and composites up to four surface
layers with the shared opacity. This deliberately retains the reference's
translucent material model; it is not a physical dielectric path tracer.
The visibility and filtering methods differ, so the images need not match
pixel for pixel. Use `b` to inspect the diffuse GI separately.

### Flight Helmet assets

The helmet example expects this directory:

```
assets/flight_helmet/
  helmet.bin
  FlightHelmet_Materials_*_BaseColor.png
  FlightHelmet_Materials_*_Normal.png
  FlightHelmet_Materials_*_OcclusionRoughMetal.png
  env/default_env_ibl.ktx
  env/default_env_skybox.ktx
```

The files are not committed because of their size. The model and textures come
from the Khronos Flight Helmet glTF sample. `tools/convert_helmet.js` converts a
decoded `mesh.json` into the compact `helmet.bin` layout used by the renderer.

### VCT assets

The VCT and DDGI examples share this directory:

```
assets/vct/
  cornell.obj
  dragon.obj
  bunny.obj
  susanne.obj
  quad.obj
```

The files are not committed because of their size. They come from the
voxel-cone-tracing reference project. `dragon.obj` alone holds 871k triangles.

## API tour

A complete program has three stages. They are templates so the same code can be
statically linked for `float` or another scalar type.

```cpp
template<typename T>
struct Task {
  TASK_SHADER(Task, T);

  void main() {
    gl_TaskCount = 1;
  }
};

template<typename T>
struct Mesh {
  MESH_SHADER(Mesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;

  UNIFORM(mvp, mat4);
  ATTRIBUTE_IN(position, vec3);
  ATTRIBUTE_IN(color, vec3);
  VARYING_OUT(vColor, vec3);

  void main() {
    for (std::size_t i=0; i<3; ++i) {
      gl_Position[i] = mvp * vec4(position[i], T(1.0));
      vColor[i] = color[i];
    }
    gl_VertexCount = 3;
  }
};

template<typename T>
struct Fragment {
  FRAGMENT_SHADER(Fragment, T);

  VARYING(vColor, vec3);

  void main() {
    gl_FragColor = vec4(vColor, T(1.0));
  }
};
```

A fragment shader runs for every lane of the 2×N pixel block, including lanes
whose pixel the triangle does not cover. Read `gl_CoverageMask` to find the
lanes that own a pixel: `1.0` when the lane covers a pixel and passes the
depth test, `0.0` otherwise. The varyings of an uncovered lane are
extrapolated, so they can hold garbage. Use the mask to skip work:

```cpp
lane::f covered = gtf(gl_CoverageMask, lane::f(0.5f));
```

The uncovered lanes still run. They stay active so `dFdx` and `dFdy` can read
their neighbours in the same block.

A fragment stage can also declare an integer output. `FRAGMENT_SHADER_UINT`
adds `gl_FragUint`, one u32 per lane, which an R32_UINT target stores
unchanged; the format and the output are checked against each other and a
mismatch throws.

Link the stages into a program, wrap the program in a pipeline, and fill one
descriptor set:

```cpp
using Program = gl::RenderProgram<float, Task, Mesh, Fragment>;

gl::GraphicsPipeline<Program> pipeline{Program(1, 1)};  // mesh workgroups, tasks

gl::DescriptorSet<Program> descriptors;
descriptors.set_uniform("mvp", &mvp);
descriptors.set_mesh_attribute("position", position);
descriptors.set_mesh_attribute("color", color);
```

`RenderProgram` and `ComputeProgram` are the linked shader programs.
`GraphicsPipeline` and `ComputePipeline` are the public pipeline classes. A
graphics pipeline owns one program plus its fixed `PipelineState`; a compute
pipeline owns one program. `CommandBuffer::bind_pipeline` accepts either
class; the internal `detail::GraphicsProgram` and `detail::ComputeProgram`
concepts describe the program shape each one needs. A `DescriptorSet` holds
the binding tables of one program kind, so a set matches exactly one program
type.

A binding stores the address that a `set_*` call receives.
`bind_descriptor_set` copies those addresses into the recording at record
time, and the shader reads the pointees when the command runs. Keep every
bound object alive through `Queue::submit`.

Record a pass and submit it. The caller owns the color and depth pixels, and
the command buffer copies the attachment views at record time:

```cpp
gl::CommandBuffer commands;
gl::Queue queue;

std::vector<unsigned char> pixels(width * height * 4);   // BGRA8
std::vector<float> depth(width * height);

commands.begin_rendering(
  gl::ImageView::bgra8(width, height, (unsigned char (*)[4])pixels.data()),
  gl::DepthView{width, height, depth.data()},
  gl::LoadOp::Load, gl::LoadOp::Clear);
commands.bind_pipeline(pipeline);
commands.bind_descriptor_set(descriptors);
commands.draw(1);            // one triangle per task
commands.end_rendering();

queue.submit(commands);
```

`begin_rendering` takes an `ImageView`, an optional `DepthView`, and a
`LoadOp` for each attachment. `LoadOp::Load` leaves the pixels untouched and
`LoadOp::Clear` writes the `ClearValue`. `ClearValue::color` is RGBA in float
order; a BGRA8 target stores the clear value in blue, green, red, alpha byte
order. `ClearValue::depth` defaults to `1.0f`, the far plane of the standard
window depth range. Clearing depth requires a
depth attachment, and both attachments must share the dimensions.
`ImageView::bgra8` wraps a byte target with one byte per channel;
`ImageView::rgba32` wraps a float target with four floats per pixel;
`ImageView::r32uint` wraps an integer target with one u32 per pixel and is
cleared with `ClearValue::r32uint`. The
command buffer never allocates the pixels: they stay caller owned and must
live through `Queue::submit`. One recording can hold several passes in
sequence; each pass names its own attachments.

A fixed program draws with a positive `triangles_per_task` argument and uses the legacy
task mask. An emitting program needs no argument: the task shader fills the
mesh workgroup queue, and every emitted workgroup runs:

```cpp
commands.draw();
```

`draw_fullscreen()` skips binning and is used for fullscreen post-processing
passes. Every draw and dispatch requires all declared uniform, attribute and
buffer fields to be bound.

A bound pipeline starts a fresh scope: `bind_pipeline` clears the current
descriptor set and scopes out earlier push constants, and the command buffer
keeps the pipeline pointer, so the pipeline object must also stay alive
through `submit`. Bind the pipeline first, then provide the bindings for that
draw. A uniform can also arrive as a push constant:

```cpp
commands.bind_pipeline(pipeline);
commands.bind_descriptor_set(descriptors);
commands.push_constants("mvp", mvp);
```

`push_constants` checks the name and the exact C++ type against the bound
program at record time and copies the value into the command node, so later
changes to the source value are not visible. For one uniform, a pushed value
overrides the descriptor binding.

The task count can also come from buffers. Each record supplies a task count
and a base instance:

```cpp
gl::MeshTasksIndirect dispatch[2] = {
  { 1, 0 },
  { 3, 1 }
};

commands.draw_indirect(dispatch, 2);
```

The recording keeps the record pointer, not the records: the array must stay
alive through `Queue::submit`. The record index reaches the shaders as
`gl_DrawID`. `gl_BaseInstance` is the record's base instance.
`gl_WorkGroupID.x` is local to the record.

`Queue::submit` runs the recording synchronously, in order, and leaves it
intact: the buffer can be submitted again, and only `reset` discards the
recording and the binding state. A submit that throws keeps the recording,
and submitting again replays every command from the start; after any
exception while recording or submitting, `reset` restores a clean state.
`submit` takes no locks, so the same pipeline must not be submitted by
concurrent submits.

A task or mesh workgroup stage declares its size and uses a coroutine body.
`SHARED(name, count, type)` gives every invocation of one workgroup the same
storage:

```cpp
struct Item { unsigned instance; };

template<typename T>
struct Task {
  TASK_SHADER_GROUP(Task, T, 32, 1, 1); // 32 local invocations
  TASK_PAYLOAD(Item);                   // the mesh stage declares the same type
  SHARED(scratch, 32, unsigned);

  GROUP_MAIN() {
    scratch[gl_LocalInvocationIndex] = gl_LocalInvocationIndex;

    co_await barrier();                 // all 32 writes are visible here

    if (gl_LocalInvocationIndex == 0) {
      taskPayloadSharedEXT.instance = 0;
      EmitMeshTasks(1, 1, 1);
    }

    co_return;
  }
};
```

`gl_LocalInvocationIndex` is the linear invocation number, x first. The
group macros declare the workgroup dimensions `gl_LocalSizeX/Y/Z`, the same
Vulkan `local_size_x/y/z` values as `COMPUTE_SHADER`; a 1D workgroup is
`(N, 1, 1)`. `barrier()` suspends until every invocation arrives. The
scheduler then releases all of them together. The meshlet example uses the
same pattern to cull clusters, compact a shared list, and emit the survivors.
A mesh stage uses `MESH_SHADER_INDEXED_GROUP` or `MESH_SHADER_GROUP`.

For that program, both stages declare the same payload type with
`TASK_PAYLOAD` and `MESH_PAYLOAD`. The task stage uses `TASK_SHADER_EMIT`,
writes `taskPayloadSharedEXT`, and calls `EmitMeshTasks(x, y, z)`. The mesh
stage reads the payload and `gl_WorkGroupID`. An indexed mesh stage uses
`MESH_SHADER_INDEXED`, declares `gl_MaxVertices` and `gl_MaxPrimitives`, and
writes `gl_Position`, `gl_PrimitiveTriangleIndicesEXT`, `gl_VertexCount` and
`gl_PrimitiveCount`. A mesh shader without `gl_MaxPrimitives` writes a
triangle list and keeps the older interface.

A compute shader declares a workgroup. Every compute shader uses the same
`GROUP_MAIN()` entry. An invocation without a barrier runs to completion:

```cpp
template<typename T>
struct Scale {
  COMPUTE_SHADER(Scale, T, 64, 1, 1);

  UNIFORM(count, unsigned);
  BUFFER(input, float const *);
  BUFFER(output, float *);

  GROUP_MAIN() {
    unsigned i = gl_GlobalInvocationID.x;

    if (i < count)
      output[i] = input[i] * 2.0f;

    co_return;
  }
};
```

A body that uses shared memory adds `SHARED` and `co_await barrier()`. A barrier
suspends the invocation and returns the worker to the pool, so no worker blocks:

```cpp
template<typename T>
struct Reduce {
  COMPUTE_SHADER(Reduce, T, 64, 1, 1);

  UNIFORM(count, unsigned);
  BUFFER(input, float const *);
  BUFFER(sum, float *);
  SHARED(tile, 64, float);

  GROUP_MAIN() {
    unsigned i = gl_GlobalInvocationID.x;
    tile[gl_LocalInvocationIndex] = i < count ? input[i] : 0.0f;

    co_await barrier();

    if (gl_LocalInvocationIndex == 0) {
      float s = 0.0f;

      for (unsigned j=0; j<64; ++j)
        s += tile[j];

      gl::atomicAdd(sum, s);
    }
  }
};

using Compute = gl::ComputeProgram<float, Reduce>;

gl::ComputePipeline<Compute> pipeline{Compute()};

gl::DescriptorSet<Compute> descriptors;
descriptors.set_uniform("count", &count);
descriptors.set_buffer("input", &input_ptr);
descriptors.set_buffer("sum", &sum_ptr);

// The same command buffer serves compute. Reset discards the earlier
// recording, then record the dispatch outside every render pass.
commands.reset();
commands.bind_pipeline(pipeline);
commands.bind_descriptor_set(descriptors);
commands.dispatch((count + 63) / 64);

queue.submit(commands);
```

`BUFFER(name, type)` declares a storage buffer. A `float const *` binding is
read-only; a `float *` binding is read-write. `atomicAdd`, `atomicMin`,
`atomicMax`, `atomicAnd`, `atomicOr`, `atomicXor`, `atomicExchange` and
`atomicCompSwap` operate on buffer elements. Shared memory is zeroed before
each workgroup. The local size is the declared workgroup size. A submitted
dispatch finishes before `Queue::submit` returns.

`COMPUTE_SHADER(Name, T, X, Y, Z)` declares the three workgroup dimensions
`gl_LocalSizeX/Y/Z`, the Vulkan `local_size_x/y/z` values; a 1D workgroup is
`(N, 1, 1)`. Their product is the invocation count of one workgroup and must
stay within 1024. The runtime linearizes the local IDs x-first:
`gl_LocalInvocationIndex = x + y * sizeX + z * sizeX * sizeY`, and
`gl_GlobalInvocationID = gl_WorkGroupID * gl_WorkGroupSize +
gl_LocalInvocationID`.

`CommandBuffer::dispatch` takes the `vkCmdDispatch` workgroup counts x, y
and z. `CommandBuffer::dispatch_indirect` takes the `vkCmdDispatchIndirect`
record: a caller-owned `DispatchIndirect { unsigned x, y, z; }`, read at
submit instead of record time, so a compute command earlier in the same
recording can write it. Zero counts are a no-op; an overflowing product
throws.

`IMAGE(name, gl::Image2D)` declares a compute image binding and
`DescriptorSet::set_image` binds the address of the caller's `gl::Image2D*`
variable, like a `BUFFER` binds a pointer variable. `gl::Image2D` is a
caller-owned, non-owning 2D image with the formats `R32_SFLOAT`, `R32_UINT`,
`D32_SFLOAT` and `RGBA8_UNORM`; `D32_SFLOAT` is read-only. Every mip level is a separate
caller-owned array of `max(1, base >> level)` texels per side, and the level
count must stay within the complete mip chain `floor(log2(max(width,
height))) + 1`; two levels may not share one pointer. The image never
allocates, copies or generates a level, and render passes and compute
dispatches of one recording read and write the same caller-owned pixels
directly.

```cpp
float level0[64 * 64], level1[32 * 32];
void *levels[] = {level0, level1};
gl::Image2D image = gl::Image2D::create(gl::ImageFormat::R32_SFLOAT,
                                        64, 64, 2, levels);
gl::Image2D *image_ptr = &image;
descriptors.set_image("view", &image_ptr);
```

`imageLoad<T>(image, level, x, y)` and `imageStore(image, level, x, y, v)`
take integer coordinates and an explicit level. The texel type is strict:
`float` for `R32_SFLOAT` and `D32_SFLOAT`, `unsigned` for `R32_UINT` and
`vec<4,float>` for `RGBA8_UNORM`. An `RGBA8_UNORM` texel is four unsigned
chars in R, G, B, A order; a load divides each stored byte by 255 and a
store clamps each channel to [0, 1] and quantizes it to a byte with
round-half-up. A format mismatch, an out-of-bounds coordinate, an invalid
level, a null or invalid descriptor or a store to `D32_SFLOAT` throws
`std::runtime_error`; nothing wraps or clips silently.

A `GraphicsPipeline` owns its `PipelineState`: culling, depth test/write,
the depth comparison and blending. Every draw in a pass uses the state of its
bound pipeline. The depth states follow Vulkan: `depth_test` enables the
comparison, `depth_write` enables the write, and `depth_compare` selects the
`DepthCompare` operation over the window z in [0, 1]. The two enables are
independent: a disabled test passes every fragment without comparing, while
`DepthCompare::Always` passes the comparison and still follows the write
state. The default is test on, write on, `Less`, and the depth clear value
is 1.0. Set the blend fields before the pipeline is built:

```cpp
gl::PipelineState state;
state.blend.enable = true;
state.blend.src_color = gl::BlendFactor::SrcAlpha;
state.blend.dst_color = gl::BlendFactor::OneMinusSrcAlpha;

gl::GraphicsPipeline<Program> pipeline{Program(1, 1), state};
```

Depth bias is off by default. `depth_bias`, `depth_bias_constant_factor`,
`depth_bias_slope_factor` and `depth_bias_clamp` follow the Vulkan D32 rule:
the bias is `m * slope + r * constant`, where `m` is the largest absolute
screen-space depth slope of the primitive and `r` is `2^(e-23)` for the
primitive's window-depth exponent `e`. A positive clamp keeps `min(bias,
clamp)`, a negative clamp keeps `max(bias, clamp)`, and zero or NaN clamps
nothing. The offset is added to the interpolated window z before the depth
test and write, and `gl_FragCoord.z` carries the same offset value. A draw
that enables bias requires a depth attachment.

`Texture2D` holds one resource with a runtime `TextureFormat`:

```cpp
gl::Texture2D texture(pixels, width, height, gl::TextureFormat::RGBA8_sRGB);
gl::build_mipmaps(texture, mip_storage);
```

The formats are `RGBA8`, `RGBA8_sRGB` and `RGBA32F`. `texture()` filters and
decodes sRGB data. `texture_gl()` and `texture_gl_nearest()` use GL
conventions. `build_mipmaps` has an overload for RGBA8 byte storage and one for
RGBA32F float storage.

### Ray queries

`gl::TracingBuilder` copies triangle meshes and builds one BVH per mesh plus a
BVH over instances. `tracing()` returns a plain view that a shader binds like
any other uniform:

```cpp
gl::TracingBuilder builder;
unsigned mesh = builder.add_mesh(positions.data(), vertex_count,
                                 indices.data(), triangle_count, normals.data());
for (std::size_t i=0; i<models.size(); ++i)
  builder.add_instance(mesh, models[i]);
builder.build();

gl::Tracing tracing = builder.tracing();
descriptors.set_uniform("tracing", &tracing);
```

The builder uses parallel binned SAH with 16 bins per axis. It collapses the
binary tree into BVH4 nodes. Each wide node stores up to four child boxes in
structure-of-arrays order. One ray tests all four boxes with SIMD on x86.
Triangle leaves hold up to four primitives. Each top-level leaf holds one
instance.

A fragment shader uses `gl::RayQueryLanes`, which traces one ray per lane of the
2x2 quad:

```cpp
FRAGMENT_SHADER(Fragment, T);
using f = ::gl::lane::f;
UNIFORM(tracing, ::gl::Tracing);
UNIFORM(lightDir, vec3);
VARYING(vPosition, vec3);
VARYING(vNormal, vec3);

void main() {
  vec3 origin = vPosition + normalize(vNormal) * f(0.01f);

  gl::RayQueryLanes query;
  query.initialize(tracing, gl::RayQuery::FlagTerminateOnFirstHit, 0xFFu,
                   origin, f(0.001f), lightDir, f(1e30f));
  while (query.proceed() != 0)
    query.confirm();

  f shadow = f(1.0f) - query.committed();
}
```

`initialize` sets the ray and starts the traversal. `proceed` advances to the
next candidate and returns a lane mask. `confirm` commits the candidate and
lowers the ray interval. When `proceed` returns zero the traversal is over.
`committed()`, `t()`, `barycentrics()`, `position()`, `normal()` and
`shading_normal()` then read the hit. `FlagTerminateOnFirstHit` commits the first
hit and stops, which is what a shadow ray needs. The scalar `gl::RayQuery` has
the same methods, so a compute shader traces rays one invocation at a time.

Both levels share the builder. A top-level leaf selects an instance, the ray
transforms into object space once, and a bottom-level leaf tests its triangles.
The traversal visits the nearer child first, and the current best `t` filters
both levels. An affine transform preserves the ray parameter, so one `t` works
in world and object space. Normals transform with the inverse transpose.

`examples/rayquery` shows the result in real time. The view orbits the camera
and traces the shadow rays again on each frame. The bench renders to a file and
compares 1024 random queries with a linear scan before the first frame.

Use `gl::BoxQuery` with the same `gl::Tracing` view to find triangles that
intersect a world-space axis-aligned box. The instance mask selects which
geometry to test. Each successful `proceed()` exposes one hit. Query order
is unspecified. Contact at a face, edge, or corner counts as a hit.

```cpp
gl::BoxQuery query;
query.initialize(tracing, 0xFFu, box_min, box_max);
while (query.proceed()) {
  use_triangle(query.instance(), query.primitive());
}
```

For an occupancy test, call `proceed()` once.
`BoxQuery::Mode::Candidates` enumerates triangles from overlapping BVH
leaves for a caller that performs its own intersection test. Call
`triangle()` for the current candidate's world-space vertices.

### Voxel cone tracing

`examples/vct` uses ray queries for camera visibility and compute passes for
voxel cone tracing. It uses the reference project's Cornell box
with a dragon, a bunny, a glass monkey and a ceiling light. The object files
keep their object transforms and material colours. Three passes build the
volume.

- `voxelize` projects each triangle on its dominant axis, tests the voxel
  centres, and writes one packed 32 bit key per surface voxel. The key stores
  the material, a quantized normal and an emitter flag. `atomicMax` keeps the
  emitter when two surfaces share a voxel. The optional BoxQuery path gives
  each 8x8x8 block its own projection region and writes directly to its voxels.
- `inject` shades every surface voxel with the point light below the lamp, as
  the reference does. The attenuation is bounded: `1 / (1 + (1.1 d)^2)`. The
  volume is RGBA8, so each channel is clamped to [0, 1]. The pass writes
  premultiplied radiance and opacity at the reference light strength of one.
  This direct injection stays a reference approximation: it applies the light
  without an occlusion test, so the injected light bleeds. Geometric
  visibility comes from the voxel shadow cone that the shading pass marches
  toward the light.
- `mip` builds a 2x2x2 box filtered chain with rounded averages, so the
  premultiplied sum stays valid at every level.

The volume is 64^3 by default, the resolution of the reference, so it takes
about 1 MB. Other power-of-two resolutions scale the cone step with the voxel
size.

The shading pass adds these traces:

- One shadow cone marches from each shaded point toward the point light. Two
  mip reads per step widen with distance. The reference weights and response
  keep the soft penumbra and the layered translucent shadow. The injector maps
  material transparency to voxel alpha with `pow(1 - transparency, 4)`.
- Nine diffuse cones for the indirect light. They sample nine cosine weighted
  hemisphere directions around the normal, and every cone carries weight 1/9.
  All nine cones start at the same point a few voxels off the surface. The
  march steps by the cone footprint diameter, so the centre line has no gap
  between samples, and the last step truncates at the cutoff. Each sample is
  premultiplied RGBA and composites front to back. Its alpha rescales to the
  actual world step ds with `alpha' = 1 - (1 - alpha)^(ds / d_mip)`, where
  d_mip is the world width of the mip voxel at that level; the premultiplied
  rgb scales by `alpha' / alpha`, so the radiance is unchanged. Each mip
  level is corrected for the step before the levels blend, because the
  correction does not commute with the lerp. Outside the volume, the sample
  fades over one cone radius. This limits how much a cone can gather from
  the edge voxels.
- One specular cone along the mirror direction for the dragon.
- One specular cone along the mirror direction for the bunny. A rough surface
  gathers light over a wide cone, and the march reads that spread.
- One refraction cone for the glass monkey. The injector uses the reference
  `pow(1 - transparency, 4)` alpha conversion. The example keeps the screenshot
  glass value, so the cyan injected surface remains visible.

A cone step that leaves the room reads the room's edge voxels, as the reference
does. A march that stopped there would lose the step in one go, and the place
where it loses the step moves across a flat wall as a line.

VCT uses the point light below the ceiling quad and a voxel shadow cone for
visibility. DDGI samples the rectangular emitter mesh with ray queries.
These images show each method with its intended light model. At high volume
resolutions, VCT mip taps can form layered penumbrae and focus-like bands.
The DDGI penumbra follows the emitter and occluder geometry. Finite lamp
sampling can leave faint bands in the transition.

The reference shades one pixel at a time, with one surface point for each
pixel. A cone pass does the same for each pixel of its grid. Each cone picks
its level from the footprint and samples the volume with `gl::texture3d`:

```cpp
gl::Texture3D volume{radiance.data(), 64, 64, 64,
                     gl::TextureFormat::RGBA8};
volume.mip[1] = level1;
volume.levels = 7;

gl::vec4 c = gl::texture3d(volume, uv, lod);
```

A fractional level blends the two nearest mip levels.

Every indirect path reads the volume. The dragon and bunny use the same
specular cone with their own diffusion values. The glass uses a cone along the
refracted view direction.

The output is gamma 2.2 only. The reference has no tone curve.

The scene holds 877k triangles. It uses the same material meshes to build
the voxel volume and triangle BVH at startup. One compute pass queries the
closest camera hit at each pixel. The pass uses the hit to evaluate lighting
and writes the final color directly to the frame buffer.

`Renderer::set_cache` reuses a full-resolution frame while the camera and
lighting settings stay the same. The viewer enables the cache. The benchmark
traces every frame by default.


## How it works

**Linking.** Shader members are recorded with hidden friend probes counted by
`__COUNTER__`. `gl::RenderProgram` collects the probe lists of all stages, checks that a
name has one type across stages, and builds name-indexed binding tables.

**Vertex assembly.** A mesh workgroup runs its shader body and writes into its
own slab. `gl_Position` and the mesh varyings point into that slab, so a mesh
workgroup never allocates. A mesh shader with `gl_MaxPrimitives` writes unique
vertices and triangle indices; the vertex and primitive limits are independent.
A mesh shader without it writes a triangle list.

**Task emission.** A task shader that uses `TASK_SHADER_EMIT` and
`TASK_PAYLOAD` calls `EmitMeshTasks(x, y, z)`. Each call appends the current
payload to a work queue. The draw runs one mesh workgroup per record, and the
mesh shader reads its payload plus `gl_WorkGroupID`, the position inside the
emitted batch. The mesh workgroup count is the sum of the emissions, so culling
and LOD selection shape the work before any mesh shader runs. A legacy task
shader instead sets `gl_TaskCount`, and a fixed mesh invocation mask selects
the work.

**Clipping.** Each emitted primitive crosses the near plane at most once. A
fully visible primitive is appended unchanged. A crossing primitive becomes a
three or four point polygon, split into one or two triangles. The new vertices
interpolate position and varyings and join the workgroup vertex pool. The
clipped list is separate from the mesh index list, so a new triangle never
overwrites an unread primitive. The clip plane is w = 1e-3, not w = 0. A vertex
on the plane divides into huge pixel coordinates. The 1e-3 guard keeps the edge
values in range.

**Binning.** After the mesh stage, the renderer projects the workgroup vertex
pool, turns its primitive list into raster triangles, and appends each triangle
to per-slice bins for every 16x16 tile it touches. Binning is parallel over
workgroup ranges. The bins store triangle indices, so a vertex shared by
several primitives is projected and interpolated once.

**Rasterization.** One 16x16 bin is one job. Each triangle visits fragment
blocks within its clipped tile bounds. Edge tests reject empty blocks before
perspective interpolation. The top-left fill rule assigns shared edges to
one triangle. One coverage mask controls the fragment output for a block.
Window depth is already perspective-divided into [0, 1], so the fragment
interpolates it screen-linearly like gl_FragCoord.w; varyings stay
perspective-correct. The test compares against the stored depth with the
pipeline's `DepthCompare`, and the write follows the depth write state.

**Flat varyings.** `FLAT_VARYING_OUT` and `FLAT_VARYING` declare a flat
varying. The rasterizer does not interpolate it. Every fragment of one
primitive reads the value of the provoking vertex. Clipping copies the value
to the new vertices. The flat value skips the interpolation weight product.

**Ray queries.** The builder bins each axis into 16 buckets and keeps the split
with the lowest surface area cost. The primitives are partitioned in place, so a
leaf is one contiguous range of the order array. Every leaf keeps its nearest
hit, so traversal order cannot hide a nearer triangle. Instances store both
affine transforms and the inverse transpose for normals. The top-level and
bottom-level traversals share one stack; entries carry the instance index, so a
ray switches object space only when it pops a different instance. A ray tests a
triangle with Moller-Trumbore. Misses reject using signed numerators before
division. Opaque queries commit candidates internally. Any-hit queries stop
after the first triangle intersection. Only an exactly parallel ray is rejected.

**Meshlets.** The meshlet example builds clusters on the CPU. Triangles grow
over shared-edge adjacency until a cluster holds 64 vertices or 126 triangles.
Each cluster stores a bounding sphere, a normal cone and its triangles as
8-bit local indices, four triangles packed into three words. One task
workgroup of 32 invocations runs per instance. The invocations cull the
clusters in a strided loop and write a visibility flag for each cluster. A
barrier follows. Invocation 0 compacts the flags in cluster order, and a
second barrier follows. Invocation 0 then emits one mesh workgroup for each
surviving cluster, with `{instance, cluster}` in the payload. A cluster is
rejected when the bounding sphere misses the camera frustum or when
`dot(view, axis) < -sin(cone angle)`: the whole normal cone then faces away.
The test is conservative, so culling off and on produce the same image.

The cluster mesh workgroup uses 8 invocations. Invocation 0 sets the output
counts, a barrier follows, and the invocations then write disjoint vertices
and primitives. It writes the 64 unique vertices once and indexes 126
primitives into them. The primitive path makes the task emit one workgroup per
primitive instead, and each workgroup writes three vertices. Both paths draw
the same clusters and produce the same pixels. On a 230k triangle scene the
cluster path is about two and a half times as fast as the primitive path,
because it transforms each shared vertex once and enters binning once per
cluster. The task emission cost is part of the measurement.

**Workgroup execution.** A task, mesh or compute stage can declare a local
size X, Y and Z. Each invocation is a coroutine. A workgroup runs in phases.
An invocation runs until it reaches a barrier or returns. The next phase
starts after the current phase has ended for every invocation.

Small graphics workgroups run on the calling worker. A compute dispatch with
enough workgroups to fill the pool also runs each group on one worker.
Other groups use the work-stealing pool for their local invocations.
Each coroutine group owns its frame storage. A completed invocation releases
its frame. A suspended invocation continues after the workgroup completes
the phase. Workgroups with sufficient parallel work run each invocation
immediately on the current worker until it completes or reaches a barrier.

Place each barrier in uniform control flow. All local invocations must reach
the same barriers in the same order. Use storage-buffer atomics to coordinate
workgroups.

**Indirect mesh tasks.** `CommandBuffer::draw_indirect` reads an array of
`MeshTasksIndirect` records. A record supplies a task count and a base
instance. The recording keeps the record pointer, so the array must stay
alive through `Queue::submit`. The records are flattened into the linked task
capacity. Within a record, `gl_WorkGroupID.x` starts at zero. `gl_DrawID` is
the record index and `gl_BaseInstance` is the record's base. A task owns a
fixed slice of the emission queue, so a smaller count does not change the
per-task quota. The mesh workgroup count still comes from the task emissions.

The pipeline implements the dataflow of the modern task/mesh stages: dynamic
workgroup creation, a task payload, `gl_WorkGroupID` inside the emitted batch,
independent vertex and primitive output limits, indexed primitives shared
inside a workgroup, local invocations, shared memory, barriers, and indirect
mesh-task dispatch. Graphics and compute use the same workgroup coroutine
model and the same work-stealing pool: a barrier suspends an invocation and
never blocks a worker.

**Scheduling.** Task, mesh, fragment, compute, binning and rasterization all use
the same work-stealing pool. The pool spins for a short while before a worker
blocks. Consecutive passes therefore do not pay a scheduler wake-up per
`parallel_for`. By default the pool creates one worker per hardware thread
minus one, because the calling thread also runs range work.

**Shading.** Fragment shaders operate on `gl::lane::vec2/3/4`. One backend
struct supplies the arithmetic: SSE (4 lanes), AVX2 (8 lanes) or a scalar loop.
The algorithm is written once. The default is SSE. Define `SOFTGL_LANE8` with
`-mavx2` to use 8 lanes. On the flight helmet scene the 8-lane build is 0.5 to
3 ms slower per frame, because the fragment stage is limited by texture
sampling and memory, not by lane arithmetic. Texture sampling, `dFdx`/`dFdy`
and most vector operations are defined on those types.

**Math.** `math.hpp` provides the plain types `gl::vec2/3/4` and `gl::mat4`.
Uniforms, attributes and CPU code use these types. The header also provides
`dot`, `cross`, `normalize`, `min`, `max`, `lookAt`, `perspective` and `rotate`.
The plain types and the lane types stay separate. softgl does not depend on an
external math library.
