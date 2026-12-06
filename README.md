# triangle

There are many good OpenGL tutorials out there. They have good
explanation on how OpenGL works. However, most of them treat OpenGL as
a black box. It would be better to implement a small part of OpenGL to
see how things fit together.

The biggest challenge of emulating GLSL in C++ is shader linking. Hidden
friend probes counted by `__COUNTER__` record names of all uniform,
attribute, varying variables, so that when linking, we can check if
variables of same name have same type.

Another problem is that shaders will be run many times, and at each run,
attribute and varying variables point to different locations. Uniforms and
fragment varyings are unions of a reference and a pointer. Mesh shaders are
different: they generate vertices, so their inputs and outputs are pointers.
Each mesh invocation owns a slab of `gl_MaxVertices` output vertices,
and `gl_Position`, together with mesh varyings, points into that slab.
The shader writes `gl_VertexCount` to say how many vertices it emitted.

The pipeline is task, mesh, rasterizer, fragment. A task shader runs once
per group of triangles and writes `gl_TaskCount`. A mesh shader runs
once per triangle and can emit any number of vertices and triangles. The
rasterizer splits the screen into horizontal bands and runs one thread per
band, so mesh work and raster work run in parallel.

Let's see a complete example.

the task shader

```c++
template<typename T>
struct Task {
  TASK_SHADER(Task, T);

  void
  main() {
    gl_TaskCount = 1;
  }
};
```

the mesh shader

```c++
template<typename T>
struct Mesh {
  MESH_SHADER(Mesh, T);
  static constexpr ::std::size_t gl_MaxVertices = 3;

  UNIFORM(perspective, mat4);
  ATTRIBUTE_IN(position, vec3);
  ATTRIBUTE_IN(aColor, vec3);
  VARYING_OUT(vColor, vec3);

  void
  main() {
    for (::std::size_t i=0; i<3; ++i) {
      gl_Position[i] = perspective * vec4(position[i], 1.0);
      vColor[i] = aColor[i];
    }
    gl_VertexCount = 3;
  }
};
```

the fragment shader

```c++
template<typename T>
struct Fragment {
  FRAGMENT_SHADER(Fragment, T);

  VARYING(vColor, vec3);

  void
  main() {
    gl_FragColor = vec4(vColor, 1.0);
  }
};
```

link, then create a program of 3 vertices and 1 task

```c++
using Program = ::gl::Link<float, Task, Mesh, Fragment>;
using T = typename Program::Float;
using vec3 = typename Program::vec3;

Program prog(3, 1);
```

specify locations of variables.

```c++
auto p = ::glm::perspective(::glm::pi<T>() * T(0.5), T(width)/T(height), T(0.1), T(100.0));

vec3 position[] = {
  {-0.5, -0.5, -1.0},
  { 0.5, -0.5, -1.0},
  { 0.5,  0.5, -5.0}
};

vec3 color[] = {
  {1.0, 0.0, 0.0},
  {0.0, 1.0, 0.0},
  {0.0, 0.0, 1.0}
};

prog.uniform.set("perspective", &p);
prog.mesh_attribute.set("position", position);
prog.mesh_attribute.set("aColor", color);
```

draw. The second argument is the number of triangles in one task.

```c++
::gl::Context(width, height, buffer).draw(prog, 1);
```
