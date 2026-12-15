cmake_minimum_required(VERSION 3.20)

project(softgl VERSION 0.1.0 LANGUAGES C CXX)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SOFTGL_BUILD_EXAMPLES "Build the example programs" ON)
option(SOFTGL_FAST_MATH "Enable fast floating-point math" ON)
option(SOFTGL_NATIVE "Optimize for the host CPU" OFF)
option(SOFTGL_LANE8 "Use 8-wide AVX2 float lanes on x86" OFF)

include(CTest)

# ---------------------------------------------------------------------------
# softgl: header-only runtime
# ---------------------------------------------------------------------------

add_library(softgl INTERFACE)
add_library(softgl::softgl ALIAS softgl)

target_include_directories(softgl INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb>)

target_compile_features(softgl INTERFACE cxx_std_23)

find_package(Threads REQUIRED)
target_link_libraries(softgl INTERFACE Threads::Threads)

if (MSVC)
  target_compile_options(softgl INTERFACE /Zc:__cplusplus)
  if (SOFTGL_FAST_MATH)
    target_compile_options(softgl INTERFACE /fp:fast)
  endif()
  if (SOFTGL_NATIVE)
    # AVX2 is an x86 option. ARM64 has NEON as its baseline SIMD ISA and
    # selects that backend directly in lane.hpp.
    if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" AND
        NOT CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(ARM|ARM64)$")
      target_compile_options(softgl INTERFACE /arch:AVX2)
    endif()
  endif()
else()
  # Anonymous structs are part of the shader declaration macros.
  target_compile_options(softgl INTERFACE -fms-extensions)
  if (SOFTGL_FAST_MATH)
    target_compile_options(softgl INTERFACE -ffast-math)
  endif()
  if (SOFTGL_NATIVE)
    target_compile_options(softgl INTERFACE -march=native)
  endif()
endif()

if (SOFTGL_LANE8 AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" AND
    NOT CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(ARM|ARM64)$")
  target_compile_definitions(softgl INTERFACE SOFTGL_LANE8)
  if (NOT SOFTGL_NATIVE)
    if (MSVC)
      target_compile_options(softgl INTERFACE /arch:AVX2)
    else()
      target_compile_options(softgl INTERFACE -mavx2)
    endif()
  endif()
endif()

# ---------------------------------------------------------------------------
# dependencies
# ---------------------------------------------------------------------------

if (SOFTGL_BUILD_EXAMPLES)
  set(MINIFB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(MINIFB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(MINIFB_BUILD_VERSION_INFO OFF CACHE BOOL "" FORCE)
  set(MINIFB_USE_OPENGL_API OFF CACHE BOOL "" FORCE)
  add_subdirectory(minifb)

  add_subdirectory(examples)
endif()
