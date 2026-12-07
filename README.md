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
- **Task, mesh and fragment stages.** A task shader culls groups of triangles, a
  mesh shader can emit a variable number of vertices, and a fragment shader runs
  once per 2x2 quad.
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
./build/examples/flight_helmet/helmet_view
./build/examples/flight_helmet/helmet_bench assets/flight_helmet 60 frame.ppm
```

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

Program program(3, 1);          // vertices, tasks
program.uniform.set("mvp", &mvp);
program.mesh_attribute.set("position", position);
program.mesh_attribute.set("color", color);
```

Create a context, point it at a target, and draw. The last argument is the
number of triangles in one task:

```cpp
gl::Context context;
context.set_target(width, height, pixels);   // pixels are BGRA8
context.clear_depth();
context.draw(program, 1, { gl::Cull::Back, true, true });
```

`set_target` can be called again for another target. It keeps the depth and bin
storage, so per-pass targets do not allocate. `PipelineState` selects culling
and depth test/write per draw. `draw_fullscreen(program, state)` skips binning
and is used for fullscreen post-processing passes.

## How it works

**Linking.** Shader members are recorded with hidden friend probes counted by
`__COUNTER__`. `gl::Link` collects the probe lists of all stages, checks that a
name has one type across stages, and builds name-indexed binding tables.

**Vertex assembly.** A mesh shader runs once per triangle and writes into its
own slab of `gl_MaxVertices` output vertices. `gl_Position` and the mesh
varyings point into that slab, so a mesh invocation never allocates.

**Clipping.** A mesh triangle that crosses the near plane splits into one or two
triangles. The new vertices interpolate position and varyings. The clip plane is
w = 1e-3, not w = 0. A vertex on the plane divides into huge pixel coordinates.
The 1e-3 guard keeps the edge values in range.

**Binning.** After the mesh stage, the renderer projects each primitive, clips
it against the screen, and appends it to per-slice bins for every 16x16 tile it
touches. Binning is parallel over invocation ranges.

**Rasterization.** One 16x16 bin is one job. Inside the job, a triangle is
tested against a tile with its edge functions sampled at the four tile corners.
If one edge is outside at all corners, the tile is rejected. If every edge is
inside at all corners, the tile is rasterized without per-pixel edge tests.
Otherwise the tile is split in half and the test repeats, down to 2x2 quads.
This is the hierarchical traversal used by Larrabee. A triangle is tested in
2x2 quads: one coverage mask drives a single fragment-shader invocation per
quad, and the four colors are spilled to the four covered pixels. Depth is
perspective-correct and strictly greater-wins.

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
