# softgl

A header-only C++23 software rasterizer with a GLSL-like shader language.

Shaders are ordinary C++ structs. A `CommandBuffer` records draws and
dispatches. `Queue::submit` replays the recording on a work-stealing thread
pool. softgl runs entirely on the CPU and has no external renderer.

```mermaid
graph TB
  subgraph App["examples"]
    A["triangle / terrain / meshlet / helmet<br/>rayquery / cornell / vct / ddgi / virtual_mesh"]
  end
  subgraph API["include/softgl (header-only)"]
    SH["shader.hpp<br/>stage macros, RenderProgram"]
    PL["pipeline.hpp<br/>PipelineState, Graphics/ComputePipeline"]
    CB["command_buffer.hpp<br/>CommandBuffer, Queue"]
    TX["texture.hpp / texture3d.hpp / image.hpp"]
    TR["tracing.hpp<br/>Tracing, RayQuery, BoxQuery"]
    JS["job_system.hpp<br/>work-stealing pool"]
  end
  A --> PL
  A --> CB
  CB --> PL
  PL --> SH
  CB --> TX
  CB --> TR
  CB --> JS
  TR --> JS
```

## Highlights

- **Shaders are C++ structs.** `TASK_SHADER`, `MESH_SHADER`, `FRAGMENT_SHADER`
  and `COMPUTE_SHADER` declare a stage. `UNIFORM`, `ATTRIBUTE_IN`,
  `VARYING_OUT`, `VARYING`, `BUFFER`, `IMAGE` and `SHARED` declare its
  interface. Names and types are checked when the program links.
- **Task, mesh and fragment stages.** A task shader culls work and emits mesh
  workgroups. A mesh shader writes vertices plus indexed primitives, or a
  plain triangle list. A fragment shader runs once per 2x2 pixel quad.
- **Workgroup execution.** A stage can declare a local size. Each invocation
  is a coroutine. `co_await barrier()` suspends it until every invocation of
  the workgroup arrives, without blocking a worker.
- **Record and submit.** `CommandBuffer` records render passes, pipeline and
  descriptor binds, push constants, draws and dispatches. `Queue::submit`
  replays the recording synchronously. The caller owns all pixels and buffers.
- **Runtime resources.** `Texture2D` supports RGBA8, sRGB and RGBA32F data
  with mip chains. `Texture3D` samples a volume at an explicit level of
  detail. `Image2D` backs compute `imageLoad`/`imageStore`.
- **Ray queries.** `gl::Tracing` builds a parallel binned-SAH BVH4 over
  meshes and instances. `RayQuery`, `RayQueryLanes` and `BoxQuery` run in
  compute and fragment shaders.
- **Portable SIMD.** Fragment math uses NEON on ARM64, SSE (4 lanes) or AVX2
  (8 lanes, `SOFTGL_LANE8`) on x86, and a scalar loop elsewhere.
- **Virtual geometry.** The `virtual_mesh` example streams compressed mesh
  pages, culls clusters against a Hi-Z pyramid, and renders a visibility
  buffer. It ships with a canyon scene.

## Build

softgl needs a C++23 compiler, CMake 3.20 or newer, and the `minifb` and
`glm` submodules.

```sh
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOFTGL_NATIVE=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

| Option | Default | Meaning |
| --- | --- | --- |
| `SOFTGL_BUILD_EXAMPLES` | `ON` | Build the example programs. |
| `SOFTGL_NATIVE` | `OFF` | Tune for the host CPU. Uses `-march=native` or `/arch:AVX2` on x86. ARM64 selects NEON automatically. |
| `SOFTGL_FAST_MATH` | `ON` | Add `-ffast-math` or `/fp:fast`. |
| `BUILD_TESTING` | `ON` | Register the CTest checks. |

`SOFTGL_NATIVE` is recommended for local runs and off for redistributable
binaries.

The API is header-only. A program can include `include/softgl` and use its
own build system. With Clang or GCC, add `-fms-extensions`; the shader
macros use anonymous structs.

## Run

The default build type is Release. Run a program from the repository root.
Each path below lives under `build/`.

| Program | Purpose |
| --- | --- |
| `examples/triangle/triangle` | Smallest complete program: one triangle. |
| `examples/blend/blend` | Offscreen blend-factor check. |
| `examples/compute/compute` | Storage buffers, shared memory and atomics. |
| `examples/terrain/terrain` | Task culling and mesh tessellation. |
| `examples/meshlet/meshlet_view` | Clustered mesh with task and mesh culling. |
| `examples/flight_helmet/helmet_view` | Filament-style PBR renderer. |
| `examples/rayquery/rayquery_view` | Rasterized spheres, ray queried shadows. |
| `examples/cornell_box/cornell_view` | Cornell box with glass and metal. |
| `examples/vct/vct_view` | Voxel cone traced indirect light. |
| `examples/ddgi/ddgi_view` | Ray queried irradiance probes. |
| `examples/virtual_mesh/virtual_mesh_view` | Streamed virtual geometry. |

Each interactive view also has a benchmark that renders to a PPM file and
prints frame-time statistics:

| Benchmark | Arguments |
| --- | --- |
| `meshlet_bench` | `[frames] [output.ppm] [culling] [mode]` |
| `helmet_bench` | `[asset-dir] [frames] [output.ppm]` |
| `rayquery_bench` | `[frames] [output.ppm]` |
| `cornell_bench` | `[asset-dir] [frames] [output.ppm]` |
| `vct_bench` | `[asset-dir] [frames] [output.ppm] [voxel-dim] [gi] [glossy] [bounce] [shadows] [cache] [box-voxelization]` |
| `ddgi_bench` | `[asset-dir] [frames] [output.ppm] [probe-dim] [rays] [warmup] [gi] [specular] [shadows] [light] [show-probes] [temporal]` |
| `virtual_mesh_bench` | flags; run with `--help` |

### Controls

All views quit with `esc`. Most views orbit with the left mouse button and
zoom with the wheel.

| View | Keys |
| --- | --- |
| `terrain` | `1`-`4` tessellation detail |
| `meshlet_view` | `m` cluster/triangle path, `1`-`4` culling, `space` auto-rotate |
| `rayquery_view` | `s` shadows, `space` auto-rotate |
| `cornell_view` | `s` shadows, `b` reflection/refraction, `space` auto-rotate |
| `vct_view` | `s` shadows, `b` glass, `g` indirect, `r` glossy, `space` auto-rotate |
| `ddgi_view` | `g` GI, `s` shadows, `b` specular, `p` probes, `t` temporal, `l` light, `r` reset, `space` auto-rotate |
| `virtual_mesh_view` | `1`-`5` debug modes, `x` culling, `h` Hi-Z, `r` reference, `[`/`]` LOD, `F1`-`F6` canyon bookmarks |

Set `SOFTGL_THREADS` to override the worker count, for example
`SOFTGL_THREADS=4`. By default the pool creates one worker per hardware
thread minus one; the calling thread also runs work.

## Architecture

### Layout

```
include/softgl/          public API, header-only
  math.hpp               vec2/vec3/vec4, mat4, camera helpers
  lane.hpp               4/8-wide SIMD math for shader code
  texture.hpp            Texture2D, runtime formats, mip generation
  texture3d.hpp          Texture3D sampling at an explicit LOD
  image.hpp              Image2D, imageLoad, imageStore
  tracing.hpp            BVH builder, Tracing, RayQuery, BoxQuery
  shader.hpp             shader macros, RenderProgram, DescriptorSet
  pipeline.hpp           PipelineState, GraphicsPipeline, ComputePipeline
  command_buffer.hpp     attachments, CommandBuffer, Queue
  job_system.hpp         work-stealing thread pool
  softgl.hpp             umbrella header

examples/                one directory per demo
third_party/stb/         stb_image.h
minifb/                  git submodule, window and input
glm/                     git submodule, not used by softgl
assets/                  local model data, not tracked by git
tools/                   asset conversion scripts
```

### Frame flow

```mermaid
flowchart LR
  T["Task shader<br/>cull and emit"] --> M["Mesh shader<br/>vertices + primitives"]
  M --> C["Near-plane clip"]
  C --> B["16x16 tile bins"]
  B --> R["Parallel raster<br/>2x2 fragment quads"]
  R --> F["Fragment shader<br/>4-lane SIMD"]
  F --> O["Color / depth attachments"]
```

Binning and rasterization are parallel over workgroup ranges and tiles. A
vertex shared by several primitives is projected and interpolated once.

### Record and submit

```mermaid
sequenceDiagram
  autonumber
  participant App
  participant CB as CommandBuffer
  participant Q as Queue
  participant P as Pipeline + JobSystem
  App->>CB: begin_rendering / bind / draw
  Note over CB: records command nodes,<br/>copies binding addresses
  App->>Q: submit(commands)
  Q->>P: replay task, mesh, bin, raster, fragment
  P-->>Q: done
  Q-->>App: return (synchronous)
```

`submit` takes no locks and leaves the recording intact. Only `reset`
discards it. Every bound object, pixel array and indirect record must stay
alive through `submit`.

## Core API

### Shader stages

```cpp
template<typename T>
struct Task {
  TASK_SHADER(Task, T);
  void main() { gl_TaskCount = 1; }
};

template<typename T>
struct Mesh {
  MESH_SHADER(Mesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;

  UNIFORM(mvp, mat4);
  ATTRIBUTE_IN(position, vec3);
  VARYING_OUT(vColor, vec3);

  void main() {
    for (std::size_t i = 0; i < 3; ++i) {
      gl_Position[i] = mvp * vec4(position[i], T(1.0));
      vColor[i] = vec3(1.0);
    }
    gl_VertexCount = 3;
  }
};

template<typename T>
struct Fragment {
  FRAGMENT_SHADER(Fragment, T);
  VARYING(vColor, vec3);
  void main() { gl_FragColor = vec4(vColor, T(1.0)); }
};
```

`gl_CoverageMask` is `1.0` for lanes that cover a pixel and pass the depth
test. Uncovered lanes still run, so `dFdx` and `dFdy` can read their
neighbours.

### Pipelines and command buffer

```cpp
using Program = gl::RenderProgram<float, Task, Mesh, Fragment>;
gl::GraphicsPipeline<Program> pipeline{Program(1, 1)};
gl::DescriptorSet<Program> descriptors;

descriptors.set_uniform("mvp", &mvp);
descriptors.set_mesh_attribute("position", position);

gl::CommandBuffer commands;
gl::Queue queue;

commands.begin_rendering(
    gl::ImageView::bgra8(width, height, pixels),
    gl::DepthView{width, height, depth.data()},
    gl::LoadOp::Load, gl::LoadOp::Clear);
commands.bind_pipeline(pipeline);
commands.bind_descriptor_set(descriptors);
commands.draw(1);
commands.end_rendering();

queue.submit(commands);
```

`PipelineState` holds culling, depth test/write, depth compare and blend
state. A uniform can also be pushed per draw with
`push_constants(name, value)`. `draw()` runs the task emission path;
`draw(triangles_per_task)` uses the legacy task count; `draw_fullscreen()`
skips binning; `draw_indirect()` reads `MeshTasksIndirect` records.

### Compute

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
      for (unsigned j = 0; j < 64; ++j) s += tile[j];
      gl::atomicAdd(sum, s);
    }
  }
};

commands.reset();
commands.bind_pipeline(pipeline);
commands.bind_descriptor_set(descriptors);
commands.dispatch((count + 63) / 64);
queue.submit(commands);
```

`dispatch_indirect` reads a caller-owned `DispatchIndirect` at submit time.
Zero counts are a no-op. Atomics include add, min, max, and, or, xor,
exchange and compare-swap.

### Ray queries

```cpp
gl::TracingBuilder builder;
unsigned mesh = builder.add_mesh(positions.data(), vertex_count,
                                 indices.data(), triangle_count, normals.data());
builder.add_instance(mesh, model);
builder.build();

gl::Tracing tracing = builder.tracing();
descriptors.set_uniform("tracing", &tracing);
```

In a fragment shader, `gl::RayQueryLanes` traces one ray per lane:

```cpp
gl::RayQueryLanes query;
query.initialize(tracing, gl::RayQuery::FlagTerminateOnFirstHit, 0xFFu,
                 origin, f(0.001f), lightDir, f(1e30f));
while (query.proceed() != 0)
  query.confirm();
f shadow = f(1.0f) - query.committed();
```

`gl::RayQuery` has the same interface for scalar compute code.
`gl::BoxQuery` enumerates or tests triangles against a world-space box.

### Resources and threading

- `Texture2D`: formats `RGBA8`, `RGBA8_sRGB`, `RGBA32F`; optional mips;
  `texture()`, `texture_gl()`, `texture_gl_nearest()`, `build_mipmaps`.
- `Texture3D`: sampling at an explicit LOD, with fractional-level blending.
- `Image2D`: formats `R32_SFLOAT`, `R32_UINT`, `D32_SFLOAT` and
  `RGBA8_UNORM`; levels are caller-owned arrays; `D32_SFLOAT` is read-only.
- `JobSystem`: work stealing, `parallel_for`, job groups. Task, mesh,
  fragment, compute, binning and rasterization share one pool.

## Virtual mesh

`virtual_mesh` streams compressed mesh pages from `.vgm` files. Each page
decodes to clusters of triangles. A page DAG lets the culler skip a subtree
when a parent page covers it at the current LOD.

```mermaid
flowchart TB
  subgraph CPU["CPU: residency and streaming"]
    DEM["Page demand<br/>from visible clusters"] --> ADM["Admission<br/>budget / stale blocks / priority"]
    ADM --> DEC["Async decode<br/>vm_page_decode_queue on JobSystem"]
    DEC --> INS["Deferred install<br/>install_pages_batch"]
  end
  subgraph GPU["GPU: frame passes"]
    CC["Cluster cull<br/>frustum + previous Hi-Z"] --> TC["Triangle cull<br/>current Hi-Z"]
    TC --> VIS["Visibility raster<br/>vis buffer + depth"]
    VIS --> HZ["Hi-Z build"]
    HZ --> AO["GTAO"]
    VIS --> RES["Resolve fragment<br/>material + shadow + light"]
    AO --> RES
    RES --> POST["Volumetric light + post"]
  end
  INS -.-> CC
  CC -.-> DEM
```

The renderer keeps a fixed page pool. Admission respects the pool budget,
reclaims stale blocks, and prioritizes demanded pages. Decoding runs on the
job system. A decoded page waits in a deferred list until a slot is
available, then `install_pages_batch` copies it into the pool.

### Canyon scene

The canyon scene loads twelve assets plus two ground textures from
`assets/`, places them through `canyon_scene.hpp`, and provides six camera
bookmarks.

```sh
./build/examples/virtual_mesh/virtual_mesh_view \
    --scene canyon --asset-dir assets
```

`F1`-`F6` select the bookmarks. `1`-`5` switch debug views: shaded,
cluster id, LOD, normal and page age. `x` toggles culling, `h` toggles Hi-Z,
`r` toggles the reference path, and `[`/`]` change the LOD threshold.

Headless rendering and screenshots:

```sh
# render N frames and print per-frame statistics
./build/examples/virtual_mesh/virtual_mesh_view \
    --scene canyon --asset-dir assets --headless --shot-frames 8

# render MODE+1 frames and write /tmp/triangle-shot-MODE.ppm
./build/examples/virtual_mesh/virtual_mesh_view \
    --scene canyon --asset-dir assets --shot 3
```

Other options: `--lod-px X`, `--no-hiz`, `--no-shadow`, `--no-stream`,
`--ref`, `--no-prev-hiz`, `--bookmark N`, `--dump-frames DIR COUNT
[STRIDE]`, and `--textures DIFF NORMAL ARM`.

## Assets

`assets/` is ignored by git. The working copy currently contains the
virtual-mesh assets: 51 `.vgm` files and 157 `.jpg` textures. The canyon
scene uses the `cs_*` assets and `cs_sandstone_*` textures.

The other examples expect their own directories. These are not included.

### Flight helmet

```
assets/flight_helmet/
  helmet.bin
  FlightHelmet_Materials_*_BaseColor.png
  FlightHelmet_Materials_*_Normal.png
  FlightHelmet_Materials_*_OcclusionRoughMetal.png
  env/default_env_ibl.ktx
  env/default_env_skybox.ktx
```

The model and textures come from the Khronos Flight Helmet glTF sample.
`tools/convert_helmet.js` converts a decoded `mesh.json` into `helmet.bin`.

### VCT and DDGI

```
assets/vct/
  cornell.obj  dragon.obj  bunny.obj  susanne.obj  quad.obj
```

The files come from the voxel-cone-tracing reference project. `dragon.obj`
alone holds 871k triangles.

### Cornell box

```
assets/cbox/
  walls.obj  rightwall.obj  leftwall.obj
  sphere1.obj  sphere2.obj  light.obj
```

## Tests

`ctest` registers five checks:

| Test | Covers |
| --- | --- |
| `command_buffer_check` | recording, attachment validation, draw/dispatch paths |
| `job_system_check` | work stealing, `parallel_for`, job groups |
| `vct_check` | voxelization, mip and cone numerics |
| `virtual_mesh_check` | Hi-Z build and reduce |
| `virtual_mesh_asset_check_self_check` | `.vgm` container and page decode |

Two extra programs are not registered with CTest: `ddgi_check` runs numeric
checks without assets and rendering checks with an asset directory;
`vmz8_decode_check` compares one decoded page against a reference binary.

## Design notes

- **Linking.** Each shader member registers a hidden friend probe. The
  program collects the probes, checks that each name has one type across
  stages, and builds name-indexed binding tables.
- **Mesh assembly.** Each mesh workgroup writes into its own vertex slab.
  Clipping splits only near-plane crossings. The clipped list is separate
  from the mesh index list.
- **Binning.** Triangles are appended to 16x16 tile bins once per
  workgroup. Bins store indices, not vertices.
- **Rasterization.** One bin is one job. Edge tests reject empty blocks
  before interpolation. Window depth is screen-linear; varyings are
  perspective-correct. The top-left fill rule resolves shared edges.
- **Workgroups.** An invocation is a coroutine. A barrier suspends it and
  returns the worker to the pool. Place barriers in uniform control flow.
- **BVH.** Parallel binned SAH with 16 bins per axis, collapsed to BVH4.
  Affine instances keep one ray parameter across both levels. Normals use
  the inverse transpose.
- **Virtual pages.** A page DAG drives LOD bypass and refinement. The pool
  evicts by priority and page age. Page decode and rendering share one job
  system; `SOFTGL_THREADS` sets its worker count.
