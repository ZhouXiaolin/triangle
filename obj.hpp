#pragma once
#include <array>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <glm/glm.hpp>

namespace obj {
  struct Mesh {
    std::vector<::glm::vec<3,float>> position;
    std::vector<::glm::vec<2,float>> texcoord;
    std::vector<::glm::vec<3,float>> normal;
  };

  inline
  std::string
  dirname(std::string const& path) {
    auto slash = path.find_last_of('/');
    return slash == std::string::npos ? "" : path.substr(0, slash + 1);
  }

  inline
  std::string
  texture_path(std::string const& path) {
    std::ifstream in(path);
    std::string line, mtl;

    auto read = [](std::istream& stream, std::string& text) {
      if (!std::getline(stream, text))
        return false;
      if (!text.empty() && text.back() == '\r')
        text.pop_back();
      return true;
    };

    while (read(in, line))
      if (line.starts_with("mtllib ")) {
        mtl = line.substr(7);
        break;
      }

    auto dir = dirname(path);
    std::ifstream material(dir + mtl);

    while (read(material, line))
      if (auto p = line.find("map_Kd "); p != std::string::npos) {
        auto name = line.substr(p + 7);
        return dir + name.substr(name.find_first_not_of(" \t\r"));
      }

    return {};
  }

  inline
  Mesh
  load(std::string const& path) {
    std::ifstream in(path);
    if (!in)
      throw std::runtime_error("cannot open " + path);

    Mesh mesh;
    std::vector<::glm::vec<3,float>> positions;
    std::vector<::glm::vec<2,float>> texcoords;
    std::vector<::glm::vec<3,float>> normals;
    std::vector<std::array<int,3>> corners;

    for (std::string line; std::getline(in, line);) {
      std::istringstream is(line);
      std::string token;
      is >> token;

      if (token == "v") {
        float x, y, z;
        is >> x >> y >> z;
        positions.push_back({x, y, z});
      } else if (token == "vt") {
        float u, v;
        is >> u >> v;
        texcoords.push_back({u, v});
      } else if (token == "vn") {
        float x, y, z;
        is >> x >> y >> z;
        normals.push_back({x, y, z});
      } else if (token == "f") {
        corners.clear();

        for (std::string field; is >> field;) {
          std::array<int,3> raw = {0, 0, 0};

          for (int i=0; i<3; ++i) {
            auto slash = field.find('/');
            auto value = field.substr(0, slash);
            if (!value.empty())
              raw[i] = std::stoi(value);
            if (slash == std::string::npos)
              break;
            field.erase(0, slash + 1);
          }

          auto fix = [](int i, size_t n) { return i < 0 ? int(n) + i : i - 1; };
          corners.push_back({
            fix(raw[0], positions.size()),
            fix(raw[1], texcoords.size()),
            fix(raw[2], normals.size())
          });
        }

        for (size_t i=1; i+1<corners.size(); ++i)
          for (auto const& c : {corners[0], corners[i], corners[i+1]}) {
            mesh.position.push_back(positions[c[0]]);
            mesh.texcoord.push_back(c[1] >= 0 ? texcoords[c[1]] : ::glm::vec<2,float>(0.0f));
            mesh.normal.push_back(c[2] >= 0 ? normals[c[2]] : ::glm::vec<3,float>(0.0f, 0.0f, 1.0f));
          }
      }
    }

    return mesh;
  }
}
