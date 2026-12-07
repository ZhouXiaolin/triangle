#pragma once

// softgl — a small, parallel software rasterizer with a GLSL-like C++ shader
// language.
//
// Public headers:
//   lane.hpp     4-wide scalar/vector math for shader code
//   texture.hpp  Sampler2D and Sampler2DFloat
//   shader.hpp   shader macros and gl::Link programs
//   context.hpp  the rasterizer
//   job_system.hpp  work-stealing thread pool
//   ibl.hpp      optional image-based lighting helpers

#include "context.hpp"
#include "ibl.hpp"
#include "job_system.hpp"
#include "lane.hpp"
#include "shader.hpp"
#include "texture.hpp"
