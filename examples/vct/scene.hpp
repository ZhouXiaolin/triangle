#pragma once

// Scene loading shared by the VCT and DDGI examples.
//
// The reference scene keeps its models in object files and applies a transform
// and a material to each one. This loader splits an object file at its `o` and
// `g` lines, bakes the transform into world space, and appends the triangles to
// one mesh per material.

#include "../cornell_box/obj.hpp"
#include "materials.hpp"

#include <softgl/math.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace vct {

// One corner of a triangle: an index into the vertex and normal arrays.
struct Corner {
  unsigned vertex = 0;
  unsigned normal = 0;
};

// An object file split by object or group. Faces keep global indices.
struct ObjParts {
  std::vector<::gl::vec3> position;
  std::vector<::gl::vec3> normal;
  std::vector<std::vector<Corner>> parts;
};

// An object, its transform and its material.
struct Placement {
  char const *file = "";
  int part = -1; // -1 selects the only part of a single object file.
  unsigned material = WALL;
  ::gl::vec3 position = ::gl::vec3(0.0f);
  ::gl::vec3 rotation = ::gl::vec3(0.0f);
  ::gl::vec3 scale = ::gl::vec3(1.0f);
};

// Shared by the VCT and DDGI examples. The boxes in cornell.obj are omitted.
inline Placement const REFERENCE_PLACEMENTS[] = {
  { "cornell.obj", 0, RED_WALL,   { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
  { "cornell.obj", 1, WALL,       { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
  { "cornell.obj", 2, WALL,       { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
  { "cornell.obj", 3, BLUE_WALL,  { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
  { "cornell.obj", 4, WALL,       { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
  { "susanne.obj", -1, GLASS_BUNNY, { 0.07f, -0.49f, 0.36f }, { 0.0f, 0.30f, 0.0f }, { 0.23f, 0.23f, 0.23f } },
  { "dragon.obj", -1, DRAGON,     { -0.28f, -0.52f, 0.0f }, { 0.0f, 2.1f, 0.0f }, { 1.3f, 1.3f, 1.3f } },
  { "bunny.obj", -1, BUNNY,       { 0.44f, -0.52f, 0.0f }, { 0.0f, 0.4f, 0.0f }, { 0.31f, 0.31f, 0.31f } },
  { "quad.obj", -1, LIGHT,        { 0.0f, 0.975f, 0.0f }, { -1.57079632679f, 1.57079632679f, 0.0f }, { 0.14f, 0.34f, 1.0f } }
};

namespace scene {

inline int
parse_index(char const *&p) {
  bool negative = false;

  if (*p == '-') {
    negative = true;
    ++p;
  }

  int v = 0;

  while (*p >= '0' && *p <= '9') {
    v = v * 10 + (*p - '0');
    ++p;
  }

  return negative ? -v : v;
}

inline void
skip_spaces(char const *&p) {
  while (*p == ' ' || *p == '\t')
    ++p;
}

inline float
parse_float(char const *&p) {
  char *end = nullptr;
  float v = ::std::strtof(p, &end);
  p = end;
  return v;
}

// Reads an object file. A new part starts at each `o` or `g` line that follows
// geometry, so a file with one object has exactly one part.
inline bool
load_parts(std::string const &path, ObjParts &out) {
  std::ifstream in(path);
  if (!in)
    return false;

  out.position.clear();
  out.normal.clear();
  out.parts.clear();

  std::string line;

  while (::std::getline(in, line)) {
    if (line.size() < 2)
      continue;

    char const *p = line.c_str();

    if (p[0] == 'v' && p[1] == ' ') {
      p += 2;
      ::gl::vec3 v;
      v.x = parse_float(p); v.y = parse_float(p); v.z = parse_float(p);
      out.position.push_back(v);
    } else if (p[0] == 'v' && p[1] == 'n') {
      p += 2;
      ::gl::vec3 n;
      n.x = parse_float(p); n.y = parse_float(p); n.z = parse_float(p);
      out.normal.push_back(n);
    } else if ((p[0] == 'o' || p[0] == 'g') && p[1] == ' ') {
      if (out.parts.empty() || !out.parts.back().empty())
        out.parts.emplace_back();
    } else if (p[0] == 'f' && p[1] == ' ') {
      if (out.parts.empty())
        out.parts.emplace_back();

      p += 2;
      Corner triangle[64];
      unsigned count = 0;

      while (*p) {
        skip_spaces(p);

        if (*p == '\0')
          break;

        Corner c;
        int vertex = parse_index(p);
        int normal = 0;

        if (*p == '/') {
          ++p;
          if (*p != '/')
            parse_index(p);
          if (*p == '/') {
            ++p;
            normal = parse_index(p);
          }
        }

        // A negative index counts back from the vertices already read.
        if (vertex > 0)
          c.vertex = unsigned(vertex - 1);
        else if (vertex < 0 && ::std::size_t(-vertex) <= out.position.size())
          c.vertex = unsigned(out.position.size() + ::std::size_t(vertex));
        else
          return false;

        if (normal > 0)
          c.normal = unsigned(normal - 1);
        else if (normal < 0 && ::std::size_t(-normal) <= out.normal.size())
          c.normal = unsigned(out.normal.size() + ::std::size_t(normal));
        else
          c.normal = 0;

        if (count == 64)
          return false;

        triangle[count++] = c;
      }

      if (count < 3)
        continue;

      // Fan triangulation. A corner without a normal uses slot zero.
      for (unsigned k = 1; k + 1 < count; ++k) {
        out.parts.back().push_back(triangle[0]);
        out.parts.back().push_back(triangle[k]);
        out.parts.back().push_back(triangle[k + 1]);
      }
    }
  }

  return !out.parts.empty();
}

inline ::gl::mat4
translation(::gl::vec3 p) {
  ::gl::mat4 m(1.0f);
  m[3][0] = p.x;
  m[3][1] = p.y;
  m[3][2] = p.z;
  return m;
}

inline ::gl::mat4
rotation_matrix(::gl::vec3 r) {
  // Matches glm::quat(glm::vec3): X, then Y, then Z.
  ::gl::mat4 m(1.0f);
  m = ::gl::rotate(m, r.z, ::gl::vec3(0.0f, 0.0f, 1.0f));
  m = ::gl::rotate(m, r.y, ::gl::vec3(0.0f, 1.0f, 0.0f));
  m = ::gl::rotate(m, r.x, ::gl::vec3(1.0f, 0.0f, 0.0f));
  return m;
}

inline ::gl::mat4
scaling(::gl::vec3 s) {
  ::gl::mat4 m(1.0f);
  m[0][0] = s.x;
  m[1][1] = s.y;
  m[2][2] = s.z;
  return m;
}

} // namespace scene

// Appends every placement to the mesh of its material. The meshes must be
// empty or already hold triangles of other placements of the same material.
inline bool
load_scene(std::string const &dir, Placement const *placements,
           std::size_t count, cbox::Mesh (&meshes)[MATERIAL_COUNT]) {
  ::std::map<std::string, ObjParts> files;

  for (std::size_t i = 0; i < count; ++i) {
    Placement const &placement = placements[i];
    std::string path = dir;

    if (!path.empty() && path.back() != '/')
      path += '/';

    path += placement.file;

    auto it = files.find(path);
    if (it == files.end())
      it = files.emplace(path, ObjParts()).first;

    if (it->second.parts.empty() && !scene::load_parts(path, it->second)) {
      std::fprintf(stderr, "vct: failed to load %s\n", path.c_str());
      return false;
    }

    ObjParts const &parts = it->second;
    std::size_t part = placement.part < 0 ? 0 : std::size_t(placement.part);

    if (part >= parts.parts.size())
      return false;

    ::gl::mat4 const model = scene::translation(placement.position)
                           * scene::rotation_matrix(placement.rotation)
                           * scene::scaling(placement.scale);
    ::gl::mat4 const rotation = scene::rotation_matrix(placement.rotation);

    cbox::Mesh &mesh = meshes[placement.material];
    std::vector<Corner> const &corners = parts.parts[part];

    for (std::size_t k = 0; k + 2 < corners.size(); k += 3) {
      ::gl::vec3 position[3];
      ::gl::vec3 normal[3];

      for (int c = 0; c < 3; ++c) {
        Corner const &corner = corners[k + std::size_t(c)];

        if (corner.vertex >= parts.position.size())
          return false;

        ::gl::vec3 const &p = parts.position[corner.vertex];
        ::gl::vec4 h = model * ::gl::vec4(p, 1.0f);
        position[c] = ::gl::vec3(h.x, h.y, h.z);

        if (corner.normal < parts.normal.size()) {
          ::gl::vec3 const &n = parts.normal[corner.normal];
          ::gl::vec4 r = rotation * ::gl::vec4(n, 0.0f);
          normal[c] = ::gl::normalize(::gl::vec3(r.x, r.y, r.z));
        } else {
          normal[c] = ::gl::vec3(0.0f);
        }
      }

      if (::gl::dot(normal[0], normal[0]) < 1e-12f) {
        ::gl::vec3 face = ::gl::normalize(::gl::cross(position[1] - position[0],
                                                      position[2] - position[0]));
        normal[0] = normal[1] = normal[2] = face;
      }

      unsigned base = unsigned(mesh.position.size());

      for (int c = 0; c < 3; ++c) {
        mesh.position.push_back(position[c]);
        mesh.normal.push_back(normal[c]);
        mesh.index.push_back(base + unsigned(c));
      }
    }
  }

  return true;
}

} // namespace vct
