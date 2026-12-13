#pragma once

// softgl — a small, parallel software rasterizer with a GLSL-like C++ shader
// language.
//
// Public headers:
//   math.hpp     vec2/vec3/vec4, mat4 and camera helpers
//   lane.hpp     4-wide scalar/vector math for shader code
//   texture.hpp  Texture2D with runtime formats and mip generation
//   texture3d.hpp  Texture3D sampling with an explicit level of detail
//   tracing.hpp  BVH builder, gl::Tracing and shader ray queries
//   shader.hpp   shader macros, gl::RenderProgram, gl::ComputeProgram and
//                gl::DescriptorSet
//   image.hpp    gl::Image2D compute images, imageLoad and imageStore
//   pipeline.hpp fixed raster state, gl::GraphicsPipeline and
//                gl::ComputePipeline
//   command_buffer.hpp  ImageView/DepthView attachments, gl::CommandBuffer
//                recording and gl::Queue synchronous submit
//   job_system.hpp  work-stealing thread pool

#include "job_system.hpp"
#include "lane.hpp"
#include "math.hpp"
#include "pipeline.hpp"
#include "shader.hpp"
#include "image.hpp"
#include "command_buffer.hpp"
#include "texture.hpp"
#include "texture3d.hpp"
#include "tracing.hpp"
