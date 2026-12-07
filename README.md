# softgl

A small software rasterizer with a GLSL-like C++ shader language. Everything is
header-only, the pipeline runs on a work-stealing thread pool, and shading is
evaluated four pixels at a time.

The project started as an exercise: OpenGL tutorials explain the API, but not
how the pipeline fits together. softgl implements the interesting parts —
shader linking, task/mesh/fragment stages, triangle setup, perspective-correct
interpolation, tile binning and parallel rasterization.

## Features

- **Shader language in C++.** `TASK_SHADER`, `MESH_SHADER` and `FRAGMENT_SHADER`
  declare stages; `UNIFORM`, `ATTRIBUTE_IN`, `VARYING_OUT` and `VARYING` declare
  their interfaces. Names and types are checked when the program is linked.
- **Task, mesh and fragment stages.** A task shader culls work and emits mesh
  workgroups through a payload queue. A mesh shader writes vertices plus
  triangle indices, or a plain triangle list. A fragment shader runs once per
  2x2 quad.
- **Workgroup execution.** A task or mesh shader can declare a local size. Each
  local invocation runs as a coroutine. `SHARED` memory belongs to one
  workgroup. `co_await barrier()` releases all invocations together.
- **Indirect dispatch.** `draw_indirect` reads the task count from a buffer.
  The task stage then emits the mesh workgroups.
- **Parallel by default.** Job groups, mesh work, binning and tile rasterization
  all use the same work-stealing job system.
- **No external renderer.** softgl has no dependencies. Windowed examples use
  `MiniFB`, image decoding uses `stb_image`.

## Layout

```
include/softgl/          public API (header-only)
  math.hpp               vec2/vec3/vec4, mat4 and camera helpers
  lane.hpp               4-wide scalar and vector math
  texture.hpp            Sampler2D, Sampler2DFloat and mip generation
  shader.hpp             shader macros and gl::Link
  context.hpp            depth buffer, tile bins and rasterizer
  job_system.hpp         work-stealing thread pool
  softgl.hpp             umbrella header

examples/
  triangle/              minimal one-triangle program
  terrain/               task culling and mesh tessellation
  meshlet/               clustered mesh with task and mesh culling
  flight_helmet/         Filament-style PBR renderer, view and benchmark
    ibl.hpp              environment map, SH, DFG and shadow helpers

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
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `SOFTGL_BUILD_EXAMPLES` | `ON` | Build the example programs. |
| `SOFTGL_NATIVE` | `OFF` | Add `-march=native` / `/arch:AVX2`. |
| `SOFTGL_FAST_MATH` | `ON` | Add `-ffast-math` / `/fp:fast`. |

`SOFTGL_NATIVE` is recommended for local runs; leave it off for redistributable
binaries.

The API is header-only, so a program can also include `include/softgl` directly
and link with its own build system. The only required compile option is
`-fms-extensions` for Clang/GCC, because the shader macros use anonymous
structs.

## Run

```sh
./build/examples/triangle/triangle        # esc quits
./build/examples/terrain/terrain          # keys 1-4 change tessellation
./build/examples/meshlet/meshlet_view     # grid of clustered tori
./build/examples/meshlet/meshlet_bench 60 frame_meshlet.ppm 3 0
./build/examples/flight_helmet/helmet_view
./build/examples/flight_helmet/helmet_bench assets/flight_helmet 60 frame.ppm
```

`meshlet_view` orbits with the left mouse button, zooms with the wheel, switches
between the cluster and triangle mesh paths with `m`, selects culling with
`1`-`4` (none, cone, frustum, both), and toggles auto rotation with space.
`meshlet_bench` takes `[frames] [output.ppm] [culling] [mode]`.

`helmet_view` rotates while the left mouse button is held. `helmet_bench` takes
`[asset-dir] [frames] [output.ppm]` and prints average, median and percentile
frame times.

Set `SOFTGL_THREADS` to override the worker count (for example
`SOFTGL_THREADS=4`).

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

Link the stages, create a program, and bind its inputs:

```cpp
using Program = gl::Link<float, Task, Mesh, Fragment>;

Program program(1, 1);          // mesh workgroups, tasks
program.uniform.set("mvp", &mvp);
program.mesh_attribute.set("position", position);
program.mesh_attribute.set("color", color);
```

Create a context, point it at a target, and draw. A fixed program uses the
legacy task mask and passes the number of triangles in one task:

```cpp
gl::Context context;
context.set_target(width, height, pixels);   // pixels are BGRA8
context.clear_depth();
context.draw(program, 1, { gl::Cull::Back, true, true });
```

An emitting program does not need that argument. The task shader fills the
mesh workgroup queue, and every emitted workgroup runs:

```cpp
context.draw(program, { gl::Cull::Back, true, true });
```

The task count can also come from a buffer. The first word is the count:

```cpp
unsigned dispatch = 4;
context.draw_indirect(program, &dispatch, state);
```

A workgroup stage declares its size and uses a coroutine body. `SHARED(name,
count, type)` gives every invocation of one workgroup the same storage:

```cpp
struct Item { unsigned instance; };

template<typename T>
struct Task {
  TASK_SHADER_GROUP(Task, T, 32);       // 32 local invocations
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

`gl_LocalInvocationIndex` is the invocation number. `gl_LocalSize` is the
declared size. `barrier()` suspends until every invocation arrives. The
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

`set_target` can be called again for another target. It keeps the depth and bin
storage, so per-pass targets do not allocate. `PipelineState` selects culling
and depth test/write per draw. `draw_fullscreen(program, state)` skips binning
and is used for fullscreen post-processing passes.

## How it works

**Linking.** Shader members are recorded with hidden friend probes counted by
`__COUNTER__`. `gl::Link` collects the probe lists of all stages, checks that a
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

**Rasterization.** One 16x16 bin is one job. Inside the job, a triangle is
tested against a tile with its edge functions sampled at the four tile corners.
If one edge is outside at all corners, the tile is rejected. If every edge is
inside at all corners, the tile is rasterized without per-pixel edge tests.
Otherwise the tile is split in half and the test repeats, down to 2x2 quads.
This is the hierarchical traversal used by Larrabee. A triangle is tested in
2x2 quads: one coverage mask drives a single fragment-shader invocation per
quad, and the four colors are spilled to the four covered pixels. Depth is
perspective-correct and strictly greater-wins.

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

**Workgroup execution.** A task or mesh stage can declare a local size N. The
stage then runs N invocation objects. Each invocation is a coroutine. The
scheduler resumes the invocations one at a time on one thread and keeps all N
objects alive. A barrier suspends the current invocation and records its
arrival. When the last invocation arrives, the scheduler marks every waiting
invocation ready and resumes them. Shared memory is one zeroed block per
workgroup, and every invocation binds the same block. The barrier supplies the
ordering. A data race in the shader stays a data race. The model does not run
the invocations on separate threads. It gives the same result as a lockstep
workgroup when the shader uses uniform barrier control flow. Separate
workgroups still run in parallel on the job system. The model does not provide
subgroup operations or atomics. A shader that needs them is outside its scope.

**Indirect task dispatch.** `draw_indirect` reads the task count from a
buffer. The count is clamped to the linked task count. Each task owns a fixed
slice of the emission queue, so a smaller count does not change the per-task
quota. The mesh workgroup count still comes from the task emissions.

The pipeline implements the dataflow of the modern task/mesh stages: dynamic
workgroup creation, a task payload, `gl_WorkGroupID` inside the emitted batch,
independent vertex and primitive output limits, indexed primitives shared
inside a workgroup, local invocations, shared memory, barriers, and indirect
task dispatch.

**Scheduling.** The work-stealing pool spins for a short while before a worker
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
