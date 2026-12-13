#pragma once

// Fixed raster state: culling, blending, depth comparison and the mesh-task
// indirect record. A draw call takes the state by value; the rasterizer reads
// it and never stores it.

#include <cstddef>
#include <utility>

namespace gl {
  // Command recording reads pipeline state and the private program as a
  // friend. The class itself arrives with command_buffer.hpp.
  class CommandBuffer;

  enum class Cull {
    None,
    Back,
    Front
  };

  // The depth comparison, the VkCompareOp values. The test compares the
  // fragment window z, in [0, 1], against the stored depth: Less passes
  // while z < stored. The comparison runs only while the depth test is
  // enabled; Always passes the comparison and still follows the depth
  // write state, unlike a disabled test, which skips it entirely.
  enum class DepthCompare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    GreaterEqual,
    NotEqual,
    Always
  };

  enum class BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    SrcAlphaSaturate
  };

  enum class BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max
  };

  struct BlendState {
    bool enable = false;
    BlendFactor src_color = BlendFactor::One;
    BlendFactor dst_color = BlendFactor::Zero;
    BlendOp color_op = BlendOp::Add;
    BlendFactor src_alpha = BlendFactor::One;
    BlendFactor dst_alpha = BlendFactor::Zero;
    BlendOp alpha_op = BlendOp::Add;
  };

  struct PipelineState {
    Cull cull = Cull::Back;
    // The two enable flags are independent, as in Vulkan: a disabled test
    // skips the comparison and passes every fragment, while a disabled
    // write keeps the stored depth untouched. Always is a comparison that
    // passes, not a replacement for the enable flag.
    bool depth_test = true;
    bool depth_write = true;
    DepthCompare depth_compare = DepthCompare::Less;
    BlendState blend;
    bool depth_bias = false;
    float depth_bias_constant_factor = 0.0f;
    float depth_bias_slope_factor = 0.0f;
    float depth_bias_clamp = 0.0f;
  };

  // One mesh-task indirect record. task_count is the number of 1D task
  // workgroups. base_instance reaches the task and mesh shaders as
  // gl_BaseInstance, and the record index reaches them as gl_DrawID.
  struct MeshTasksIndirect {
    unsigned task_count = 0;
    unsigned base_instance = 0;
  };

  // One compute dispatch indirect record, the VkDispatchIndirectCommand
  // layout: one u32 per workgroup dimension. CommandBuffer::dispatch_indirect
  // is the vkCmdDispatchIndirect equivalent: it reads the current values
  // from the caller-owned record at submit, so a compute command earlier in
  // the same recording can write them. The record must stay alive through
  // Queue::submit.
  struct DispatchIndirect {
    unsigned x = 0;
    unsigned y = 0;
    unsigned z = 0;
  };

  // Owns one graphics program and the fixed pipeline state. The program is
  // moved in once and never copied.
  template<typename P>
  class GraphicsPipeline {
  public:
    explicit GraphicsPipeline(P&& program, PipelineState state = {})
      : program_(::std::move(program)), state_(state) {
    }

    PipelineState const& state() const noexcept {
      return state_;
    }

    // Reports whether one task emits geometry.
    bool task_visible(::std::size_t task) const {
      return program_.visible(task);
    }

    // Reports clipped triangles after submit. Fixed-task draws must pass
    // the same triangles_per_task value used when recording the draw.
    ::std::size_t rendered_triangles(::std::size_t triangles_per_task = 1) const {
      return program_.rendered_triangles(triangles_per_task);
    }

  private:
    // mutable: command execution updates the program's binding tables
    // through a const pipeline pointer. The program object itself is
    // never replaced.
    mutable P program_;
    PipelineState state_;

    friend class CommandBuffer;
  };

  // Owns one compute program. The program is moved in once and never copied.
  template<typename P>
  class ComputePipeline {
  public:
    explicit ComputePipeline(P&& program)
      : program_(::std::move(program)) {
    }

  private:
    // mutable: command execution updates the program's binding tables
    // through a const pipeline pointer.
    mutable P program_;

    friend class CommandBuffer;
  };
}