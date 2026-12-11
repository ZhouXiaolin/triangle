add_library(vct_renderer STATIC vct_renderer.cpp)
target_include_directories(vct_renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vct_renderer PUBLIC softgl)

add_executable(vct_view view.cpp)
target_link_libraries(vct_view PRIVATE vct_renderer minifb::minifb)

add_executable(vct_bench bench.cpp)
target_link_libraries(vct_bench PRIVATE vct_renderer)

# Numerical checks include the renderer source directly, so this target links
# only softgl and needs no assets or GPU.
add_executable(vct_check check.cpp)
target_link_libraries(vct_check PRIVATE softgl)

if (BUILD_TESTING)
  add_test(NAME vct_check COMMAND vct_check)
endif()
