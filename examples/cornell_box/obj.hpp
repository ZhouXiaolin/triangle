#pragma once

// Minimal OBJ loader for the Cornell box. It turns a file into a triangle
// soup: three corners per triangle, each with a position and a normal.
// Corners without a normal take the face normal.

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <softgl/math.hpp>

namespace cbox {

struct Mesh {
  std::vector<::gl::vec3> position;
  std::vector<::gl::vec3> normal;
  std::vector<unsigned> index;

  std::size_t triangles() const { return index.size() / 3; }
};

inline std::vector<std::string>
split_corner(std::string const &corner) {
  std::vector<std::string> parts;
  std::size_t begin = 0;

  for (;;) {
    std::size_t end = corner.find('/', begin);
    if (end == std::string::npos)
      end = corner.size();
    parts.push_back(corner.substr(begin, end - begin));
    if (end == corner.size())
      break;
    begin = end + 1;
  }

  return parts;
}

// Loads an OBJ file. Returns false when the file or a face is malformed.
inline bool
load_obj(std::string const &path, Mesh &mesh) {
  std::ifstream in(path);
  if (!in)
    return false;

  std::vector<::gl::vec3> positions;
  std::vector<::gl::vec3> normals;
  std::vector<std::string> faces;

  std::string line;
  while (std::getline(in, line)) {
    if (line.empty())
      continue;
    if (line[0] == 'v' && line.size() > 2 && line[1] == ' ') {
      ::gl::vec3 p;
      if (std::sscanf(line.c_str(), "v %f %f %f", &p.x, &p.y, &p.z) == 3)
        positions.push_back(p);
    } else if (line[0] == 'v' && line.size() > 2 && line[1] == 'n') {
      ::gl::vec3 n;
      if (std::sscanf(line.c_str(), "vn %f %f %f", &n.x, &n.y, &n.z) == 3)
        normals.push_back(n);
    } else if (line[0] == 'f' && line.size() > 2 && line[1] == ' ') {
      faces.push_back(line.size() > 2 ? line.substr(2) : std::string());
    }
  }

  mesh.position.clear();
  mesh.normal.clear();
  mesh.index.clear();

  for (std::string const &face_line : faces) {
    std::vector<int> v;
    std::vector<int> n;

    std::size_t begin = 0;
    for (;;) {
      std::size_t end = face_line.find(' ', begin);
      if (end == std::string::npos)
        end = face_line.size();

      if (end > begin) {
        std::vector<std::string> parts = split_corner(face_line.substr(begin, end - begin));
        int vi = parts.size() > 0 ? std::atoi(parts[0].c_str()) : 0;
        int ni = parts.size() > 2 ? std::atoi(parts[2].c_str()) : 0;
        if (vi <= 0)
          return false;
        v.push_back(vi - 1);
        n.push_back(ni > 0 ? ni - 1 : -1);
      }

      if (end == face_line.size())
        break;
      begin = end + 1;
    }

    if (v.size() < 3)
      continue;

    // Fan triangulation. The box quads are convex, so a fan is exact.
    for (std::size_t k = 1; k + 1 < v.size(); ++k) {
      std::size_t const corners[3] = { std::size_t(v[0]), std::size_t(v[k]),
                                       std::size_t(v[k + 1]) };
      int const normal_slots[3] = { n[0], n[k], n[k + 1] };

      for (std::size_t c = 0; c < 3; ++c)
        if (corners[c] >= positions.size())
          return false;

      ::gl::vec3 const p0 = positions[corners[0]];
      ::gl::vec3 const p1 = positions[corners[1]];
      ::gl::vec3 const p2 = positions[corners[2]];

      ::gl::vec3 face = ::gl::cross(p1 - p0, p2 - p0);
      float area = ::gl::length(face);
      face = area > 1e-20f ? face / area : ::gl::vec3(0.0f, 1.0f, 0.0f);

      for (std::size_t c = 0; c < 3; ++c) {
        mesh.position.push_back(positions[corners[c]]);
        int index = normal_slots[c];
        mesh.normal.push_back(index >= 0 && index < int(normals.size())
                               ? normals[std::size_t(index)] : face);
      }

      unsigned base = unsigned(mesh.index.size());
      mesh.index.push_back(base);
      mesh.index.push_back(base + 1);
      mesh.index.push_back(base + 2);
    }
  }

  return !mesh.index.empty();
}

} // namespace cbox
