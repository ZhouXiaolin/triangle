#pragma once

#include <cstddef>
#include <utility>

namespace gl {
  class CommandBuffer;

  enum class Cull {
    None,
    Back,
    Front
  };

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
    bool depth_test = true;
    bool depth_write = true;
    DepthCompare depth_compare = DepthCompare::Less;
    BlendState blend;
    bool depth_bias = false;
    float depth_bias_constant_factor = 0.0f;
    float depth_bias_slope_factor = 0.0f;
    float depth_bias_clamp = 0.0f;
  };

  struct MeshTasksIndirect {
    unsigned task_count = 0;
    unsigned base_instance = 0;
  };

  struct DispatchIndirect {
    unsigned x = 0;
    unsigned y = 0;
    unsigned z = 0;
  };

  template<typename P>
  class GraphicsPipeline {
  public:
    explicit GraphicsPipeline(P&& program, PipelineState state = {})
      : program_(::std::move(program)), state_(state) {
    }

    PipelineState const& state() const noexcept {
      return state_;
    }

    bool task_visible(::std::size_t task) const {
      return program_.visible(task);
    }

    ::std::size_t rendered_triangles(::std::size_t triangles_per_task = 1) const {
      return program_.rendered_triangles(triangles_per_task);
    }

  private:
    mutable P program_;
    PipelineState state_;

    friend class CommandBuffer;
  };

  template<typename P>
  class ComputePipeline {
  public:
    explicit ComputePipeline(P&& program)
      : program_(::std::move(program)) {
    }

  private:
    mutable P program_;

    friend class CommandBuffer;
  };
}
