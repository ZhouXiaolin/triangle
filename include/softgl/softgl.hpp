#pragma once

// softgl — a small, parallel software rasterizer with a GLSL-like C++ shader
// language.
//
// Public headers:
//   math.hpp     vec2/vec3/vec4, mat4 and camera helpers
//   lane.hpp     4-wide scalar/vector math for shader code
//   texture.hpp  Sampler2D and Sampler2DFloat
//   shader.hpp   shader macros and gl::Link programs
//   context.hpp  the rasterizer
//   job_system.hpp  work-stealing thread pool

#include "context.hpp"
#include "job_system.hpp"
#include "lane.hpp"
#include "math.hpp"
#include "shader.hpp"
#include "texture.hpp"
