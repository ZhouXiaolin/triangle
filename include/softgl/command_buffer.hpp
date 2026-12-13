#pragma once

// Command recording and synchronous submission.
//
// gl::CommandBuffer records render passes, pipeline binds, descriptor
// binds, push constants, draws and compute dispatches as typed command
// nodes on a stable block arena. Each node embeds its own function
// object; the nodes form an intrusive singly linked list that submit
// walks in recording order and never destroys. Binding commands rebuild
// the program state in order: bind_pipeline clears the program's binding
// tables and points the uniform slots at its uniform table,
// bind_descriptor_set copies the recorded binding addresses into those
// tables, and push_constants writes the recorded value addresses into
// the uniform slots. A draw or dispatch only runs the rasterizer
// against the state the earlier commands built. Push values and
// descriptor binding addresses are snapshotted at recording time. The
// bound pipeline object, the indirect record array, the dispatch record,
// the attachment pixels, the bound buffer pointees and the bound image
// objects are caller owned and must remain alive through Queue::submit.
// The same pipeline must not be submitted
// by concurrent submits: Queue::submit is synchronous and takes no
// locks, so callers serialize access themselves. gl::Queue::submit runs
// the recorded commands synchronously, in order, against
// detail::Rasterizer. The command buffer stays reusable after a submit;
// call reset to discard the recording. Record-time validation rejects a
// bad command before it is linked, and a throwing function object
// constructor never links a node. After any exception raised while
// recording or submitting, reset restores a clean state; a submit that
// throws leaves the recording intact, and submitting again replays
// every command from the start.

#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "detail/rasterizer.hpp"
#include "pipeline.hpp"
#include "shader.hpp"

namespace gl {
  // Attachment pixel formats live in image.hpp, shared with the compute
  // image formats: BGRA8_UNORM stores one unsigned byte per channel,
  // RGBA32_SFLOAT stores four floats per pixel and R32_UINT stores one
  // unsigned int.

  // A non-owning color attachment. The command buffer copies the view by
  // value at recording and never allocates or frees the pixels.
  struct ImageView {
    ::std::size_t width = 0;
    ::std::size_t height = 0;
    ImageFormat format = ImageFormat::BGRA8_UNORM;
    void *pixels = nullptr;

    static ImageView bgra8(::std::size_t width, ::std::size_t height,
                           unsigned char (*pixels)[4]) {
      ImageView view;
      view.width = width;
      view.height = height;
      view.format = ImageFormat::BGRA8_UNORM;
      view.pixels = pixels;
      return view;
    }

    static ImageView rgba32(::std::size_t width, ::std::size_t height,
                            float (*pixels)[4]) {
      ImageView view;
      view.width = width;
      view.height = height;
      view.format = ImageFormat::RGBA32_SFLOAT;
      view.pixels = pixels;
      return view;
    }

    // One caller-owned uint32 per pixel, in row order.
    static ImageView r32uint(::std::size_t width, ::std::size_t height,
                             unsigned *pixels) {
      ImageView view;
      view.width = width;
      view.height = height;
      view.format = ImageFormat::R32_UINT;
      view.pixels = pixels;
      return view;
    }

    bool valid() const {
      return width > 0 && height > 0 && pixels != nullptr;
    }
  };

  // A non-owning depth attachment.
  struct DepthView {
    ::std::size_t width = 0;
    ::std::size_t height = 0;
    float *pixels = nullptr;

    bool valid() const {
      return width > 0 && height > 0 && pixels != nullptr;
    }
  };

  // Load leaves the attachment untouched. Clear writes the clear value.
  enum class LoadOp {
    Load,
    Clear
  };

  struct ClearValue {
    float color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // The standard depth clear value: 1.0 is the far plane, so a Less
    // test passes every fragment until geometry writes a nearer z.
    float depth = 1.0f;
    // The color clear value of an R32_UINT target: one u32 per pixel.
    // color[4] is ignored for that format. r32uint builds the integer
    // clear value; the float helpers keep their meaning.
    unsigned color_u32 = 0;

    static ClearValue r32uint(unsigned value) {
      ClearValue clear;
      clear.color_u32 = value;
      return clear;
    }
  };

  namespace detail {
    // One typed snapshot of a pushed value. The wrapper keeps an array
    // value as a real object inside the command node, so its address
    // never decays and stays valid until the command buffer is reset.
    template<typename V>
    struct PushSnapshot {
      V value;
    };
  }

  class CommandBuffer {
  public:
    // The command buffer owns its command storage. It cannot be copied
    // or moved: recorded commands point into this buffer.
    CommandBuffer() = default;
    CommandBuffer(CommandBuffer const&) = delete;
    CommandBuffer(CommandBuffer&&) = delete;
    CommandBuffer& operator=(CommandBuffer const&) = delete;
    CommandBuffer& operator=(CommandBuffer&&) = delete;
    ~CommandBuffer();

    // Discards every recorded command and the current binding state.
    void reset();

    // Opens a render pass. Recording cannot nest passes, the color
    // attachment must be valid, clearing depth requires a depth
    // attachment, and a valid depth attachment must match the color
    // dimensions.
    void begin_rendering(ImageView color, DepthView depth = {},
                         LoadOp color_load = LoadOp::Load,
                         LoadOp depth_load = LoadOp::Load,
                         ClearValue clear = {});

    // Closes the open render pass.
    void end_rendering();

    // Binds a graphics or compute pipeline. The pipeline object is caller
    // owned and must remain alive through submit. Binding clears the
    // current descriptor set and scopes out earlier push constants.
    template<typename P>
    void bind_pipeline(GraphicsPipeline<P> const& pipeline);

    template<typename P>
    void bind_pipeline(ComputePipeline<P> const& pipeline);

    // Snapshots the binding addresses of one descriptor set. The snapshot
    // keeps the addresses, not the pointee contents, and later descriptor
    // set updates do not change it. The set must match the bound pipeline.
    template<typename P>
    void bind_descriptor_set(DescriptorSet<P> const& set);

    // Copies value into the command node. The name and the exact C++ type
    // are validated against the bound program's uniform block at record
    // time. Later changes to value are not visible.
    template<typename V>
    void push_constants(char const *name, V const& value);

    // Records one draw inside an open render pass. draw() needs an
    // emitting task shader, draw(triangles_per_task) needs a fixed task
    // mask. draw_indirect keeps the caller's record array; it must remain
    // alive through submit. records must be non-null when count is
    // positive; count may be zero.
    void draw();
    void draw(::std::size_t triangles_per_task);
    void draw_fullscreen();
    void draw_indirect(MeshTasksIndirect const *records, ::std::size_t count);

    // Records one compute dispatch outside every render pass, the
    // vkCmdDispatch workgroup counts x, y and z. A zero count is a no-op.
    void dispatch(unsigned x, unsigned y = 1, unsigned z = 1);

    // Records one indirect compute dispatch outside every render pass, the
    // vkCmdDispatchIndirect record. The record is caller owned: submit
    // reads its current values, so a compute command earlier in the same
    // recording can write them. The record must remain alive through submit
    // and must not be null.
    void dispatch_indirect(DispatchIndirect const *record);

  private:
    enum class DrawKind {
      Dynamic,
      Fixed,
      Fullscreen,
      Indirect
    };

    // One node of the intrusive command list. run and destroy are set per
    // node type at enqueue. destroy only destructs the captured values;
    // it never touches a captured pointer.
    struct CommandBase {
      CommandBase* next = nullptr;
      void (*run)(CommandBase*, CommandBuffer&) = nullptr;
      void (*destroy)(CommandBase*) noexcept = nullptr;
    };

    // A command node embeds its function object. The node lives in the
    // block arena, so the captured values keep a stable address until
    // reset.
    template<typename F>
    struct Command : CommandBase {
      F fn;
      explicit Command(F f) : fn(::std::move(f)) {}
    };

    // One raw storage block of the arena. Blocks are aligned to 64 bytes
    // and never move; arena growth only appends new blocks.
    struct Block {
      ::std::byte* storage = nullptr;
      ::std::size_t capacity = 0;
      ::std::size_t used = 0;

      explicit Block(::std::size_t bytes)
        : storage(static_cast<::std::byte*>(
              ::operator new(bytes, ::std::align_val_t(64)))),
          capacity(bytes) {}

      ~Block() { ::operator delete(storage, ::std::align_val_t(64)); }

      Block(Block const&) = delete;
      Block& operator=(Block const&) = delete;
    };

    static constexpr ::std::size_t kBlockBytes = 16 * 1024;

    // Execution function pointers, one per bound program type.
    using DrawExecute = void (*)(CommandBuffer&, void const*, DrawKind,
                                 ::std::size_t, MeshTasksIndirect const*,
                                 ::std::size_t, PipelineState const&);
    using DispatchExecute = void (*)(CommandBuffer&, void const*,
                                     unsigned, unsigned, unsigned);
    using DispatchIndirectExecute = void (*)(CommandBuffer&, void const*,
                                             DispatchIndirect const*);
    using ValidatePushIndex = ::std::size_t (*)(void const*, char const*,
                                                ::std::type_info const&,
                                                ::std::size_t);

    // Recording state.
    void const *pipeline_ = nullptr;
    ::std::type_info const *pipeline_type_ = nullptr;
    bool pipeline_compute_ = false;
    bool pipeline_dynamic_ = false;
    PipelineState pipeline_state_;
    DrawExecute draw_execute_ = nullptr;
    DispatchExecute dispatch_execute_ = nullptr;
    DispatchIndirectExecute dispatch_indirect_execute_ = nullptr;
    ValidatePushIndex validate_push_index_ = nullptr;
    ::std::size_t uniform_count_ = 0;
    ::std::size_t total_fields_ = 0;
    // One flag per reflected field, in binding order: the uniforms first,
    // then the attributes or buffers. pushed_ mirrors the uniform flags
    // of the current push scope.
    ::std::vector<unsigned char> bound_;
    ::std::vector<unsigned char> pushed_;
    bool recording_rendering_ = false;

    // Execution state.
    bool active_ = false;
    detail::Rasterizer rasterizer_;
    // The bound program's uniform slot table. bind_pipeline points it at
    // the program's uniform table; push commands write value addresses
    // into it at execution.
    void **uniform_slots_ = nullptr;
    // One entry per uniform field: the address of the last pushed value,
    // or null. bind_descriptor_set applies these over the descriptor
    // slots. bind_pipeline zeroes them.
    ::std::vector<void*> push_overrides_;

    // Command storage.
    ::std::vector<::std::unique_ptr<Block>> blocks_;
    ::std::size_t block_index_ = 0;
    CommandBase* head_ = nullptr;
    CommandBase* tail_ = nullptr;

    friend class Queue;

    template<typename F>
    static void run_command(CommandBase* base, CommandBuffer& cb);

    template<typename F>
    static void destroy_command(CommandBase* base) noexcept;

    template<typename F>
    void enqueue(F fn);

    void execute();

    static void clear_pixels(ImageView const& color, ClearValue const& clear);

    template<typename P>
    static void execute_draw(CommandBuffer& cb, void const* pipeline,
                             DrawKind kind, ::std::size_t triangles_per_task,
                             MeshTasksIndirect const* indirect,
                             ::std::size_t indirect_count,
                             PipelineState const& state);

    template<typename P>
    static void execute_dispatch(CommandBuffer& cb, void const* pipeline,
                                 unsigned x, unsigned y, unsigned z);

    template<typename P>
    static void execute_dispatch_indirect(CommandBuffer& cb, void const* pipeline,
                                          DispatchIndirect const* record);

    template<typename P>
    static ::std::size_t validate_push_index_graphics(
      void const* pipeline, char const* name, ::std::type_info const& type,
      ::std::size_t bytes);

    template<typename P>
    static ::std::size_t validate_push_index_compute(
      void const* pipeline, char const* name, ::std::type_info const& type,
      ::std::size_t bytes);

    template<typename Binding>
    static void clear_binding(Binding& binding);

    void record_draw(DrawKind kind, ::std::size_t triangles_per_task,
                     MeshTasksIndirect const* indirect,
                     ::std::size_t indirect_count);

    void require_all_bound() const;
    void require_rendering() const;
    void require_no_rendering() const;
    void require_graphics_pipeline() const;
    void require_compute_pipeline() const;
  };

  // Runs the recorded commands synchronously, in order. submit leaves the
  // command buffer reusable: the recording stays intact until reset. The
  // same pipeline must not be submitted by concurrent submits; submit is
  // synchronous and takes no locks.
  class Queue {
  public:
    void submit(CommandBuffer &commands) {
      commands.execute();
    }
  };

  inline CommandBuffer::~CommandBuffer() {
    reset();
  }

  // Links one typed command node at the end of the list. The function
  // object is constructed first; a throwing constructor leaves the chain
  // and the storage cursor untouched.
  template<typename F>
  inline void
  CommandBuffer::enqueue(F fn) {
    using Node = Command<F>;
    static_assert(::std::alignment_of_v<Node> <= 64,
                  "command nodes must fit the 64-byte aligned arena");

    ::std::size_t const size = sizeof(Node);
    ::std::size_t const align = ::std::alignment_of_v<Node>;

    ::std::size_t index = block_index_;
    ::std::size_t offset = 0;
    Block* block = nullptr;
    for (; index < blocks_.size(); ++index) {
      block = blocks_[index].get();
      offset = (block->used + align - 1) / align * align;
      if (offset + size <= block->capacity)
        break;
    }
    if (index == blocks_.size()) {
      // One command larger than a block gets a block of its own.
      ::std::size_t capacity = kBlockBytes;
      if (size > capacity)
        capacity = (size + 63) / 64 * 64;
      blocks_.push_back(::std::make_unique<Block>(capacity));
      block = blocks_.back().get();
      offset = 0;
    }

    auto* node = ::new (static_cast<void*>(block->storage + offset))
      Node(::std::move(fn));
    node->run = &run_command<F>;
    node->destroy = &destroy_command<F>;
    if (tail_ != nullptr)
      tail_->next = node;
    else
      head_ = node;
    tail_ = node;
    block->used = offset + size;
    block_index_ = index;
  }

  template<typename F>
  inline void
  CommandBuffer::run_command(CommandBase* base, CommandBuffer& cb) {
    auto& fn = static_cast<Command<F>*>(base)->fn;
    fn(cb);
  }

  template<typename F>
  inline void
  CommandBuffer::destroy_command(CommandBase* base) noexcept {
    // Only the captured values die here. No captured pointer is touched,
    // so a pipeline the caller already released is safe.
    static_cast<Command<F>*>(base)->~Command<F>();
  }

  inline void
  CommandBuffer::reset() {
    for (CommandBase* node = head_; node != nullptr; ) {
      CommandBase* next = node->next;
      node->destroy(node);
      node = next;
    }
    head_ = nullptr;
    tail_ = nullptr;

    for (::std::unique_ptr<Block> const& owned : blocks_)
      owned->used = 0;
    block_index_ = 0;

    pipeline_ = nullptr;
    pipeline_type_ = nullptr;
    pipeline_compute_ = false;
    pipeline_dynamic_ = false;
    pipeline_state_ = {};
    draw_execute_ = nullptr;
    dispatch_execute_ = nullptr;
    dispatch_indirect_execute_ = nullptr;
    validate_push_index_ = nullptr;
    uniform_count_ = 0;
    total_fields_ = 0;
    bound_.clear();
    pushed_.clear();
    recording_rendering_ = false;

    active_ = false;
    uniform_slots_ = nullptr;
    push_overrides_.clear();
  }

  inline void
  CommandBuffer::begin_rendering(ImageView color, DepthView depth,
                                 LoadOp color_load, LoadOp depth_load,
                                 ClearValue clear) {
    if (recording_rendering_)
      throw ::std::runtime_error("rendering passes cannot nest");

    bool const color_absent =
      color.width == 0 && color.height == 0 && color.pixels == nullptr;
    bool const depth_absent =
      depth.width == 0 && depth.height == 0 && depth.pixels == nullptr;

    if (!color_absent && !color.valid())
      throw ::std::runtime_error("the color attachment is invalid");
    if (!depth_absent && !depth.valid())
      throw ::std::runtime_error("the depth attachment is invalid");
    if (color_absent && depth_absent)
      throw ::std::runtime_error("a render pass needs a color or depth attachment");

    if (color.valid()
        && color.format != ImageFormat::BGRA8_UNORM
        && color.format != ImageFormat::RGBA32_SFLOAT
        && color.format != ImageFormat::R32_UINT)
      throw ::std::runtime_error("unsupported color attachment format");

    if (color_load == LoadOp::Clear && color_absent)
      throw ::std::runtime_error("clearing color requires a color attachment");
    if (depth_load == LoadOp::Clear && depth_absent)
      throw ::std::runtime_error("clearing depth requires a depth attachment");

    if (color.valid() && depth.valid()
        && (depth.width != color.width || depth.height != color.height))
      throw ::std::runtime_error("color and depth dimensions differ");

    enqueue([color, depth, color_load, depth_load, clear](CommandBuffer& cb) {
      unsigned char (*target_color)[4] = nullptr;
      float (*hdr)[4] = nullptr;
      unsigned *uint_target = nullptr;

      if (color.valid()) {
        switch (color.format) {
          case ImageFormat::RGBA32_SFLOAT:
            hdr = static_cast<float (*)[4]>(color.pixels);
            break;
          case ImageFormat::R32_UINT:
            uint_target = static_cast<unsigned *>(color.pixels);
            break;
          case ImageFormat::BGRA8_UNORM:
            target_color = static_cast<unsigned char (*)[4]>(color.pixels);
            break;
        }
      }

      float* depth_pixels = depth.valid() ? depth.pixels : nullptr;

      ::std::size_t const target_width =
        color.valid() ? color.width : depth.width;
      ::std::size_t const target_height =
        color.valid() ? color.height : depth.height;

      cb.rasterizer_.set_target(target_width, target_height,
                                target_color, hdr, uint_target, depth_pixels);

      if (color.valid() && color_load == LoadOp::Clear)
        clear_pixels(color, clear);

      if (depth.valid() && depth_load == LoadOp::Clear)
        cb.rasterizer_.clear_depth(clear.depth);

      cb.active_ = true;
    });

    recording_rendering_ = true;
  }

  inline void
  CommandBuffer::clear_pixels(ImageView const& color, ClearValue const& clear) {
    float const *c = clear.color;
    ::std::size_t const n = color.width * color.height;

    if (color.format == ImageFormat::RGBA32_SFLOAT) {
      float (*pixels)[4] = static_cast<float (*)[4]>(color.pixels);

      parallel_for(n, [pixels,c](::std::size_t i) {
        pixels[i][0] = c[0];
        pixels[i][1] = c[1];
        pixels[i][2] = c[2];
        pixels[i][3] = c[3];
      }, 4096);
    } else if (color.format == ImageFormat::R32_UINT) {
      // One u32 per pixel. color_u32 is the only clear input of the
      // format; there is no float conversion on this path.
      unsigned value = clear.color_u32;
      unsigned *pixels = static_cast<unsigned *>(color.pixels);

      parallel_for(n, [pixels,value](::std::size_t i) {
        pixels[i] = value;
      }, 4096);
    } else {
      // BGRA8 stores the channels in blue, green, red, alpha order.
      unsigned char b = unorm8(c[2]);
      unsigned char g = unorm8(c[1]);
      unsigned char r = unorm8(c[0]);
      unsigned char a = unorm8(c[3]);
      unsigned char (*pixels)[4] =
        static_cast<unsigned char (*)[4]>(color.pixels);

      parallel_for(n, [pixels,r,g,b,a](::std::size_t i) {
        pixels[i][0] = b;
        pixels[i][1] = g;
        pixels[i][2] = r;
        pixels[i][3] = a;
      }, 4096);
    }
  }

  inline void
  CommandBuffer::end_rendering() {
    if (!recording_rendering_)
      throw ::std::runtime_error("end_rendering without an open pass");

    enqueue([](CommandBuffer& cb) {
      cb.active_ = false;
    });

    recording_rendering_ = false;
  }

  template<typename P>
  inline void
  CommandBuffer::bind_pipeline(GraphicsPipeline<P> const& pipeline) {
    static_assert(detail::GraphicsProgram<P>,
                  "GraphicsPipeline requires a graphics program");

    ::std::size_t const uniforms = P::uniform_binding_type::field_count;
    ::std::size_t const tasks = P::task_attribute_binding_type::field_count;
    ::std::size_t const meshes = P::mesh_attribute_binding_type::field_count;

    // Execution: clear every binding table of this program, point the
    // uniform slots at its uniform table, and clear the push overrides.
    // The program member is mutable, so execution may update the binding
    // tables through this const pointer. A const pipeline is allowed.
    GraphicsPipeline<P> const* bound = &pipeline;
    enqueue([bound](CommandBuffer& cb) {
      auto& program = bound->program_;
      clear_binding(program.uniform);
      clear_binding(program.task_attribute);
      clear_binding(program.mesh_attribute);
      cb.uniform_slots_ = program.uniform.data.ptr;
      cb.push_overrides_.assign(P::uniform_binding_type::field_count, nullptr);
    });

    // The recording state is committed only after the command is linked.
    bound_.assign(uniforms + tasks + meshes, 0);
    pushed_.assign(uniforms, 0);
    pipeline_ = &pipeline;
    pipeline_type_ = &typeid(P);
    pipeline_compute_ = false;
    pipeline_dynamic_ = P::dynamic;
    pipeline_state_ = pipeline.state();
    draw_execute_ = &execute_draw<P>;
    dispatch_execute_ = nullptr;
    dispatch_indirect_execute_ = nullptr;
    validate_push_index_ = &validate_push_index_graphics<P>;
    uniform_count_ = uniforms;
    total_fields_ = uniforms + tasks + meshes;
  }

  template<typename P>
  inline void
  CommandBuffer::bind_pipeline(ComputePipeline<P> const& pipeline) {
    static_assert(detail::ComputeProgram<P>,
                  "ComputePipeline requires a compute program");

    ::std::size_t const uniforms = P::uniform_binding_type::field_count;
    ::std::size_t const buffers = P::buffer_binding_type::field_count;
    ::std::size_t const images = P::image_binding_type::field_count;

    ComputePipeline<P> const* bound = &pipeline;
    enqueue([bound](CommandBuffer& cb) {
      auto& program = bound->program_;
      clear_binding(program.uniform);
      clear_binding(program.buffer);
      clear_binding(program.image);
      cb.uniform_slots_ = program.uniform.data.ptr;
      cb.push_overrides_.assign(P::uniform_binding_type::field_count, nullptr);
    });

    bound_.assign(uniforms + buffers + images, 0);
    pushed_.assign(uniforms, 0);
    pipeline_ = &pipeline;
    pipeline_type_ = &typeid(P);
    pipeline_compute_ = true;
    pipeline_dynamic_ = false;
    pipeline_state_ = {};
    draw_execute_ = nullptr;
    dispatch_execute_ = &execute_dispatch<P>;
    dispatch_indirect_execute_ = &execute_dispatch_indirect<P>;
    validate_push_index_ = &validate_push_index_compute<P>;
    uniform_count_ = uniforms;
    total_fields_ = uniforms + buffers + images;
  }

  template<typename P>
  inline void
  CommandBuffer::bind_descriptor_set(DescriptorSet<P> const& set) {
    static_assert(detail::GraphicsProgram<P> || detail::ComputeProgram<P>,
                  "DescriptorSet requires a render or compute program");

    if (!pipeline_)
      throw ::std::runtime_error("bind_descriptor_set requires a pipeline");
    if (typeid(P) != *pipeline_type_)
      throw ::std::runtime_error("the descriptor set does not match the pipeline");

    if constexpr (detail::ComputeProgram<P>) {
      if (!pipeline_compute_)
        throw ::std::runtime_error("a compute descriptor set requires a compute pipeline");
    } else {
      if (pipeline_compute_)
        throw ::std::runtime_error("a render descriptor set requires a graphics pipeline");
    }

    // The lambda holds a copy of the whole descriptor set: the recorded
    // binding addresses only, no reference to the caller's set. The typed
    // pipeline pointer follows from the validated pipeline_ type.
    if constexpr (detail::ComputeProgram<P>) {
      auto const* bound = static_cast<ComputePipeline<P> const*>(pipeline_);
      enqueue([bound, set](CommandBuffer& cb) {
        auto& program = bound->program_;

        for (::std::size_t i = 0; i < P::uniform_binding_type::field_count; ++i)
          program.uniform.data.ptr[i] = set.uniform_.data.ptr[i];
        for (::std::size_t i = 0; i < P::buffer_binding_type::field_count; ++i)
          program.buffer.data.ptr[i] = set.buffer_.data.ptr[i];
        for (::std::size_t i = 0; i < P::image_binding_type::field_count; ++i)
          program.image.data.ptr[i] = set.image_.data.ptr[i];

        // Push overrides win over the descriptor uniform slots.
        for (::std::size_t i = 0; i < P::uniform_binding_type::field_count; ++i)
          if (cb.push_overrides_[i] != nullptr)
            program.uniform.data.ptr[i] = cb.push_overrides_[i];
      });
    } else {
      auto const* bound = static_cast<GraphicsPipeline<P> const*>(pipeline_);
      enqueue([bound, set](CommandBuffer& cb) {
        auto& program = bound->program_;

        for (::std::size_t i = 0; i < P::uniform_binding_type::field_count; ++i)
          program.uniform.data.ptr[i] = set.uniform_.data.ptr[i];
        for (::std::size_t i = 0; i < P::task_attribute_binding_type::field_count; ++i)
          program.task_attribute.data.ptr[i] = set.task_attribute_.data.ptr[i];
        for (::std::size_t i = 0; i < P::mesh_attribute_binding_type::field_count; ++i)
          program.mesh_attribute.data.ptr[i] = set.mesh_attribute_.data.ptr[i];

        for (::std::size_t i = 0; i < P::uniform_binding_type::field_count; ++i)
          if (cb.push_overrides_[i] != nullptr)
            program.uniform.data.ptr[i] = cb.push_overrides_[i];
      });
    }

    // Recording state: a non-null descriptor slot marks its field bound;
    // pushed uniforms stay bound. Committed after the command is linked.
    ::std::size_t offset = 0;
    if constexpr (detail::ComputeProgram<P>) {
      for (::std::size_t i = 0; i < P::uniform_binding_type::field_count; ++i, ++offset)
        bound_[offset] = set.uniform_.data.ptr[i] != nullptr;
      for (::std::size_t i = 0; i < P::buffer_binding_type::field_count; ++i, ++offset)
        bound_[offset] = set.buffer_.data.ptr[i] != nullptr;
      for (::std::size_t i = 0; i < P::image_binding_type::field_count; ++i, ++offset)
        bound_[offset] = set.image_.data.ptr[i] != nullptr;
    } else {
      for (::std::size_t i = 0; i < P::uniform_binding_type::field_count; ++i, ++offset)
        bound_[offset] = set.uniform_.data.ptr[i] != nullptr;
      for (::std::size_t i = 0; i < P::task_attribute_binding_type::field_count; ++i, ++offset)
        bound_[offset] = set.task_attribute_.data.ptr[i] != nullptr;
      for (::std::size_t i = 0; i < P::mesh_attribute_binding_type::field_count; ++i, ++offset)
        bound_[offset] = set.mesh_attribute_.data.ptr[i] != nullptr;
    }
    for (::std::size_t i = 0; i < uniform_count_; ++i)
      if (pushed_[i] != 0)
        bound_[i] = 1;
  }

  template<typename V>
  inline void
  CommandBuffer::push_constants(char const *name, V const& value) {
    if (!pipeline_)
      throw ::std::runtime_error("push_constants requires a bound pipeline");
    if (!name)
      throw ::std::runtime_error("push_constants requires a member name");

    using Value = ::std::remove_cv_t<V>;
    static_assert(::std::is_trivially_copyable_v<Value>,
                  "push constant values must be trivially copyable");
    static_assert(::std::alignment_of_v<Value> <= 64,
                  "push constant alignment exceeds the command storage");

    // Record-time validation: the name, the exact C++ type and the byte
    // size are checked against the bound program's uniform block. The
    // field index is the only reflection result kept; execution never
    // reflects over names again.
    ::std::size_t const index =
      validate_push_index_(pipeline_, name, typeid(Value), sizeof(Value));

    if constexpr (::std::is_array_v<Value>) {
      // A plain capture would decay an array to a pointer. The snapshot
      // wrapper keeps the value as a real object inside the command node,
      // so &stored.value is the address of contiguous copied bytes and
      // stays valid until reset. The wrapper's implicit copy copies the
      // array element by element.
      static_assert(sizeof(detail::PushSnapshot<Value>) == sizeof(Value),
                    "push snapshot must match the value size");
      ::std::array<::std::byte, sizeof(Value)> raw;
      ::std::memcpy(raw.data(), &value, sizeof(Value));
      auto stored = ::std::bit_cast<detail::PushSnapshot<Value>>(raw);
      enqueue([stored, index](CommandBuffer& cb) mutable {
        cb.uniform_slots_[index] = &stored.value;
        cb.push_overrides_[index] = &stored.value;
      });
    } else {
      // Direct init-capture: stored is a non-const member of the node.
      enqueue([stored = Value(value), index](CommandBuffer& cb) mutable {
        cb.uniform_slots_[index] = &stored;
        cb.push_overrides_[index] = &stored;
      });
    }

    bound_[index] = 1;
    pushed_[index] = 1;
  }

  inline void
  CommandBuffer::draw() {
    require_rendering();
    require_graphics_pipeline();

    if (!pipeline_dynamic_)
      throw ::std::runtime_error(
        "draw() needs an emitting task shader; use draw(triangles_per_task)");

    require_all_bound();
    record_draw(DrawKind::Dynamic, 0, nullptr, 0);
  }

  inline void
  CommandBuffer::draw(::std::size_t triangles_per_task) {
    require_rendering();
    require_graphics_pipeline();

    if (pipeline_dynamic_)
      throw ::std::runtime_error(
        "an emitting task shader does not use triangles_per_task");
    if (triangles_per_task == 0)
      throw ::std::runtime_error("triangles_per_task must be positive");

    require_all_bound();
    record_draw(DrawKind::Fixed, triangles_per_task, nullptr, 0);
  }

  inline void
  CommandBuffer::draw_fullscreen() {
    require_rendering();
    require_graphics_pipeline();
    require_all_bound();
    record_draw(DrawKind::Fullscreen, 0, nullptr, 0);
  }

  inline void
  CommandBuffer::draw_indirect(MeshTasksIndirect const *records,
                               ::std::size_t count) {
    require_rendering();
    require_graphics_pipeline();

    if (!pipeline_dynamic_)
      throw ::std::runtime_error("an indirect draw needs an emitting task shader");

    if (records == nullptr && count > 0)
      throw ::std::runtime_error(
        "an indirect draw needs records when count is positive");

    require_all_bound();
    record_draw(DrawKind::Indirect, 0, records, count);
  }

  inline void
  CommandBuffer::dispatch(unsigned x, unsigned y, unsigned z) {
    require_no_rendering();
    require_compute_pipeline();
    require_all_bound();

    DispatchExecute execute = dispatch_execute_;
    void const* pipeline = pipeline_;
    enqueue([execute, pipeline, x, y, z](CommandBuffer& cb) {
      if (cb.active_)
        throw ::std::runtime_error("dispatch inside a rendering pass");
      execute(cb, pipeline, x, y, z);
    });
  }

  inline void
  CommandBuffer::dispatch_indirect(DispatchIndirect const *record) {
    require_no_rendering();
    require_compute_pipeline();

    if (record == nullptr)
      throw ::std::runtime_error(
        "dispatch_indirect requires a record");

    require_all_bound();

    DispatchIndirectExecute execute = dispatch_indirect_execute_;
    void const* pipeline = pipeline_;
    enqueue([execute, pipeline, record](CommandBuffer& cb) {
      if (cb.active_)
        throw ::std::runtime_error("dispatch inside a rendering pass");
      // The record is read here, not at record time: an earlier compute
      // command of the same submission may have written it.
      execute(cb, pipeline, record);
    });
  }

  inline void
  CommandBuffer::record_draw(DrawKind kind, ::std::size_t triangles_per_task,
                             MeshTasksIndirect const* indirect,
                             ::std::size_t indirect_count) {
    DrawExecute execute = draw_execute_;
    void const* pipeline = pipeline_;
    PipelineState state = pipeline_state_;

    enqueue([execute, pipeline, kind, triangles_per_task, indirect,
             indirect_count, state](CommandBuffer& cb) {
      if (!cb.active_)
        throw ::std::runtime_error("draw outside a rendering pass");
      if (!cb.rasterizer_.buffer && !cb.rasterizer_.hdr_buffer
          && !cb.rasterizer_.uint_buffer && !cb.rasterizer_.depth)
        throw ::std::runtime_error("draw requires a color or depth attachment");
      if ((state.depth_test || state.depth_write || state.depth_bias) && !cb.rasterizer_.depth)
        throw ::std::runtime_error("draw requires a depth attachment");
      execute(cb, pipeline, kind, triangles_per_task, indirect,
              indirect_count, state);
    });
  }

  inline void
  CommandBuffer::execute() {
    if (recording_rendering_)
      throw ::std::runtime_error("the command buffer ends inside a rendering pass");

    active_ = false;

    // The command list is never destroyed here. A throw mid-way leaves
    // the recording intact; submitting again replays every command from
    // the start.
    for (CommandBase* node = head_; node != nullptr; node = node->next)
      node->run(node, *this);
  }

  template<typename P>
  inline void
  CommandBuffer::execute_draw(CommandBuffer& cb, void const* pipeline,
                              DrawKind kind, ::std::size_t triangles_per_task,
                              MeshTasksIndirect const* indirect,
                              ::std::size_t indirect_count,
                              PipelineState const& state) {
    static_assert(detail::GraphicsProgram<P>,
                  "CommandBuffer draw requires a graphics program");

    auto const* bound = static_cast<GraphicsPipeline<P> const*>(pipeline);
    // program_ is mutable, so a const pipeline still yields a mutable
    // program reference.
    auto& program = bound->program_;

    switch (kind) {
      case DrawKind::Dynamic:
        if constexpr (P::dynamic)
          cb.rasterizer_.draw(program, state);
        break;

      case DrawKind::Fixed:
        if constexpr (!P::dynamic)
          cb.rasterizer_.draw(program, triangles_per_task, state);
        break;

      case DrawKind::Fullscreen:
        cb.rasterizer_.draw_fullscreen(program, state);
        break;

      case DrawKind::Indirect:
        if constexpr (P::dynamic)
          cb.rasterizer_.draw_indirect(program, indirect, indirect_count, state);
        break;
    }
  }

  template<typename P>
  inline void
  CommandBuffer::execute_dispatch(CommandBuffer& cb, void const* pipeline,
                                  unsigned x, unsigned y, unsigned z) {
    static_assert(detail::ComputeProgram<P>,
                  "CommandBuffer dispatch requires a compute program");

    auto const* bound = static_cast<ComputePipeline<P> const*>(pipeline);
    auto& program = bound->program_;

    cb.rasterizer_.dispatch(program, x, y, z);
  }

  template<typename P>
  inline void
  CommandBuffer::execute_dispatch_indirect(CommandBuffer& cb, void const* pipeline,
                                           DispatchIndirect const* record) {
    static_assert(detail::ComputeProgram<P>,
                  "CommandBuffer dispatch requires a compute program");

    auto const* bound = static_cast<ComputePipeline<P> const*>(pipeline);
    auto& program = bound->program_;

    // vkCmdDispatchIndirect reads the record at execution, not at record
    // time: an earlier compute command may have written it.
    cb.rasterizer_.dispatch(program, record->x, record->y, record->z);
  }

  template<typename P>
  inline ::std::size_t
  CommandBuffer::validate_push_index_graphics(void const* pipeline,
                                              char const* name,
                                              ::std::type_info const& type,
                                              ::std::size_t bytes) {
    auto const* bound = static_cast<GraphicsPipeline<P> const*>(pipeline);
    return bound->program_.uniform.value_index(name, type, bytes);
  }

  template<typename P>
  inline ::std::size_t
  CommandBuffer::validate_push_index_compute(void const* pipeline,
                                             char const* name,
                                             ::std::type_info const& type,
                                             ::std::size_t bytes) {
    auto const* bound = static_cast<ComputePipeline<P> const*>(pipeline);
    return bound->program_.uniform.value_index(name, type, bytes);
  }

  template<typename Binding>
  inline void
  CommandBuffer::clear_binding(Binding& binding) {
    for (::std::size_t i = 0; i < Binding::field_count; ++i)
      binding.data.ptr[i] = nullptr;
  }

  inline void
  CommandBuffer::require_all_bound() const {
    for (::std::size_t i = 0; i < total_fields_; ++i)
      if (bound_[i] == 0) {
        if (i < uniform_count_)
          throw ::std::runtime_error("a uniform field is not bound");
        throw ::std::runtime_error("an attribute or buffer slot is not bound");
      }
  }

  inline void
  CommandBuffer::require_rendering() const {
    if (!recording_rendering_)
      throw ::std::runtime_error("draw requires an open rendering pass");
  }

  inline void
  CommandBuffer::require_no_rendering() const {
    if (recording_rendering_)
      throw ::std::runtime_error("dispatch requires no open rendering pass");
  }

  inline void
  CommandBuffer::require_graphics_pipeline() const {
    if (!pipeline_)
      throw ::std::runtime_error("no pipeline bound");
    if (pipeline_compute_)
      throw ::std::runtime_error("draw requires a graphics pipeline");
  }

  inline void
  CommandBuffer::require_compute_pipeline() const {
    if (!pipeline_)
      throw ::std::runtime_error("no pipeline bound");
    if (!pipeline_compute_)
      throw ::std::runtime_error("dispatch requires a compute pipeline");
  }
}