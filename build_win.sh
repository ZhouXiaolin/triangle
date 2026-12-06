#!/usr/bin/env bash
set -e
cd /F/triangle
mkdir -p build_win && cd build_win
MINIFB=../minifb
CFLAGS="-O3 -march=native -ffast-math -fms-extensions -I$MINIFB/include -I$MINIFB/src"
CXXFLAGS="-O3 -march=native -ffast-math -std=c++23 -fms-extensions -I../glm -I$MINIFB/include -I$MINIFB/src"

for src in MiniFB_common MiniFB_internal MiniFB_cpu_x86 MiniFB_stretch MiniFB_stretch_sse2 MiniFB_timer MiniFB_utf8; do
  clang -c $CFLAGS "$MINIFB/src/$src.c" -o "$src.o"
done
clang -c $CFLAGS "$MINIFB/src/windows/WinMiniFB.c" -o WinMiniFB.o
clang++ -c $CFLAGS "$MINIFB/src/MiniFB_cpp.cpp" -o MiniFB_cpp.o
clang++ -c $CXXFLAGS ../demo.cpp -o demo.o
clang++ -c $CXXFLAGS ../draw.cpp -o draw.o
clang++ -c $CXXFLAGS ../tools/bench_main.cpp -o bench_main.o
clang++ -c $CXXFLAGS ../tools/pbr_view.cpp -o pbr_view.o
clang++ -o triangle_test.exe demo.o MiniFB_common.o MiniFB_internal.o MiniFB_cpu_x86.o MiniFB_stretch.o MiniFB_stretch_sse2.o MiniFB_timer.o MiniFB_utf8.o WinMiniFB.o MiniFB_cpp.o -luser32 -lgdi32 -lshell32 -lwinmm
clang++ -o pbr_bench.exe draw.o bench_main.o -luser32 -lgdi32 -lshell32 -lwinmm
clang++ -o pbr_view.exe draw.o pbr_view.o MiniFB_common.o MiniFB_internal.o MiniFB_cpu_x86.o MiniFB_stretch.o MiniFB_stretch_sse2.o MiniFB_timer.o MiniFB_utf8.o WinMiniFB.o MiniFB_cpp.o -luser32 -lgdi32 -lshell32 -lwinmm
