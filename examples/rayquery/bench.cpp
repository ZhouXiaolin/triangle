// Offline render with ray queried shadows.
//
//   rayquery_bench [frames] [output.ppm]
//
// Before the first frame the bench checks the BVH against a linear scan.

#include "rayquery_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using vec3 = ::gl::vec<3,float>;

struct Rng {
  std::uint32_t state = 0x1307u;

  float
  next() {
    state = state * 1664525u + 1013904223u;
    return float(state >> 8) * (1.0f / 16777216.0f);
  }

  float
  range(float lo, float hi) {
    return lo + (hi - lo) * next();
  }
};

bool
ray_triangle(vec3 const &origin, vec3 const &direction,
             vec3 const &a, vec3 const &b, vec3 const &c, float &t) {
  vec3 e1 = b - a;
  vec3 e2 = c - a;
  vec3 p = cross(direction, e2);
  float det = dot(e1, p);
  if (det == 0.0f)
    return false;

  float inv = 1.0f / det;
  vec3 s = origin - a;
  float u = dot(s, p) * inv;
  if (u < 0.0f || u > 1.0f)
    return false;

  vec3 q = cross(s, e1);
  float v = dot(direction, q) * inv;
  if (v < 0.0f || u + v > 1.0f)
    return false;

  t = dot(e2, q) * inv;
  return t > 0.0f;
}

// Compares the BVH query with a linear scan. t must agree, and the instance
// too unless two triangles tie at the same distance.
bool
check_bvh(::gl::Tracing const &tracing,
          std::vector<rayquery::WorldTriangle> const &triangles) {
  Rng rng;
  int tested = 0;
  int failed = 0;

  for (int i=0; i<1024; ++i) {
    vec3 origin(rng.range(-14.0f, 14.0f), rng.range(-2.0f, 9.0f),
                rng.range(-14.0f, 14.0f));
    vec3 target(rng.range(-6.0f, 6.0f), rng.range(0.0f, 3.0f),
                rng.range(-6.0f, 6.0f));
    vec3 direction = normalize(target - origin);

    ::gl::RayQuery query;
    query.initialize(tracing, ::gl::RayQuery::FlagNone, 0xFFu,
                     origin, 0.0f, direction, 1e30f);
    while (query.proceed())
      query.confirm();

    ::gl::RayQuery opaque;
    opaque.initialize(tracing, ::gl::RayQuery::FlagOpaque, 0xFFu,
                      origin, 0.0f, direction, 1e30f);
    if (opaque.proceed() || opaque.committed() != query.committed()
        || (query.committed() && std::fabs(opaque.t() - query.t()) > 1e-4f)) {
      std::printf("opaque traversal differs at ray %d\n", i);
      return false;
    }
    ::gl::RayQuery any;
    any.initialize(tracing, ::gl::RayQuery::FlagTerminateOnFirstHit, 0xFFu,
                   origin, 0.0f, direction, 1e30f);
    if (any.proceed() || any.committed() != query.committed()) {
      std::printf("any-hit traversal differs at ray %d\n", i);
      return false;
    }

    float first = 1e30f;
    float second = 1e30f;
    std::uint32_t instance = 0;

    for (rayquery::WorldTriangle const &triangle : triangles) {
      float t;
      if (!ray_triangle(origin, direction, triangle.a, triangle.b, triangle.c, t))
        continue;
      if (t < first) {
        second = first;
        first = t;
        instance = triangle.instance;
      } else if (t < second) {
        second = t;
      }
    }

    bool expected = first < 1e30f;
    tested++;

    bool bad = false;
    char const *reason = nullptr;

    if (query.committed() != expected) {
      bad = true;
      reason = "hit/miss";
    } else if (expected) {
      float tolerance = 1e-3f * ::std::max(1.0f, first);
      if (::std::fabs(query.t() - first) > tolerance)
        bad = true, reason = "t";
      else if (second - first > 1e-3f && query.instance() != instance)
        bad = true, reason = "instance";
    }

    if (bad) {
      failed++;
      if (failed <= 5) {
        ::std::printf("failed %s: origin %g %g %g, dir %g %g %g, query %d t %g i %u, "
                      "brute %d t %g i %u (second %g)\n",
                      reason, origin.x, origin.y, origin.z,
                      direction.x, direction.y, direction.z,
                      query.committed(), query.t(), query.instance(),
                      expected, first, instance, second);
      }
    }
  }

  ::std::printf("bvh check: %d rays, %d failed\n", tested, failed);
  return failed == 0;
}

// The ray stays on the upper y face of the box until it hits the edge.
bool
check_parallel_slab() {
  vec3 vertices[] = {{0, 0, 2}, {1, 1, 2}, {0, 1, 2}};
  std::uint32_t indices[] = {0, 1, 2};
  ::gl::TracingBuilder builder;
  auto mesh = builder.add_mesh(vertices, 3, indices, 1);
  builder.add_instance(mesh, ::gl::mat4(1.0f), 0xFFu);
  builder.build();
  auto tracing = builder.tracing();

  for (float y : {0.5f, 1.0f, 1.001f}) {
    ::gl::RayQuery query;
    query.initialize(tracing, ::gl::RayQuery::FlagTerminateOnFirstHit, 0xFFu,
                     vec3(0.25f, y, 0.0f), 0.001f, vec3(0, 0, 1), 10.0f);
    query.proceed();
    if (query.committed() != (y <= 1.0f) || (query.committed() && query.t() != 2.0f))
      return false;
  }
  return true;
}

bool
check_candidate_rejection() {
  vec3 vertices[] = {{0, 0, 1}, {1, 0, 1}, {0, 1, 1},
                     {0, 0, 2}, {1, 0, 2}, {0, 1, 2}};
  std::uint32_t indices[] = {0, 1, 2, 3, 4, 5};
  ::gl::TracingBuilder builder;
  builder.add_instance(builder.add_mesh(vertices, 6, indices, 2), ::gl::mat4(1.0f));
  builder.build();
  auto scene = builder.tracing();
  ::gl::RayQuery query;
  query.initialize(scene, ::gl::RayQuery::FlagNone, 0xFFu,
                   {0.25f, 0.25f, 0}, 0.0f, {0, 0, 1}, 3.0f);
  while (query.proceed())
    if (query.candidate_t() == 2.0f)
      query.confirm();
  return query.committed() && query.t() == 2.0f && query.primitive() == 1;
}

bool
check_box_query() {
  vec3 vertices[] = {{0, 0, 0}, {2, 0, 0}, {0, 2, 0}};
  std::uint32_t indices[] = {0, 1, 2, 0, 1, 2};
  ::gl::TracingBuilder builder;
  auto mesh = builder.add_mesh(vertices, 3, indices, 2);
  builder.add_instance(mesh, ::gl::mat4(1.0f), 1);
  auto transform = ::gl::mat4(1.0f);
  transform.c[0][0] = -2.0f;
  transform.c[1][0] = 1.0f;
  transform.c[3][2] = 3.0f;
  builder.add_instance(mesh, transform, 2);
  builder.build();
  auto scene = builder.tracing();

  auto check = [&](vec3 lo, vec3 hi, unsigned mask, unsigned expected, unsigned instance) {
    ::gl::BoxQuery query;
    query.initialize(scene, mask, lo, hi);
    unsigned seen = 0;
    while (query.proceed()) {
      unsigned primitive = query.primitive();
      if (primitive >= 2 || query.instance() != instance || (seen & (1u << primitive)))
        return false;
      seen |= 1u << primitive;
    }
    return seen == expected;
  };
  return check({0.4f, 0.4f, -1}, {0.6f, 0.6f, 1}, 1, 3, 0) &&
         check({1.5f, 1.5f, -1}, {2, 2, 1}, 1, 0, 0) &&
         check({1, 1, 0}, {1, 1, 0}, 1, 3, 0) &&
         check({1, 1, 0}, {1, 1, 0}, 2, 0, 0) &&
         check({-1, 1, 3}, {-1, 1, 3}, 2, 3, 1) &&
         check({-1, 1, 3}, {-1, 1, 3}, 1, 0, 1);
}

void
write_ppm(char const *path, std::vector<unsigned char> const &buffer,
          int width, int height) {
  FILE *file = ::std::fopen(path, "wb");
  if (!file)
    return;

  ::std::fprintf(file, "P6\n%d %d\n255\n", width, height);
  for (int y=0; y<height; ++y) {
    for (int x=0; x<width; ++x) {
      unsigned char const *p = &buffer[(std::size_t(y) * width + x) * 4];
      unsigned char rgb[3] = { p[2], p[1], p[0] };
      ::std::fwrite(rgb, 1, 3, file);
    }
  }
  ::std::fclose(file);
}

} // namespace

int
main(int argc, char **argv) {
  int frames = argc > 1 ? ::std::atoi(argv[1]) : 1;
  if (frames <= 0)
    frames = 1;
  char const *out = argc > 2 ? argv[2] : "frame_rayquery.ppm";

  rayquery::Renderer renderer;
  renderer.set_auto_rotate(false);

  rayquery::Renderer::Info info = renderer.info();
  ::std::printf("instances: %zu, triangles: %zu\n", info.instances, info.triangles);
  if (!check_parallel_slab()) {
    ::std::puts("parallel slab check failed");
    return 1;
  }
  if (!check_bvh(renderer.tracing(), renderer.triangles()))
    return 1;
  if (!check_box_query()) {
    ::std::puts("box query check failed");
    return 1;
  }
  if (!check_candidate_rejection()) {
    ::std::puts("ray candidate rejection check failed");
    return 1;
  }

  std::vector<unsigned char> buffer(
    std::size_t(renderer.width()) * renderer.height() * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  double average = 0.0;
  for (int frame=0; frame<frames; ++frame) {
    renderer.render(pixels, 0.0f);
    average += renderer.stats().frame_ms;
  }

  write_ppm(out, buffer, renderer.width(), renderer.height());
  ::std::printf("render: %.2f ms per frame, wrote %s\n", average / frames, out);
  return 0;
}
