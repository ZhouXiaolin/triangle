add_library(meshlet_renderer STATIC meshlet_renderer.cpp)
target_include_directories(meshlet_renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(meshlet_renderer PUBLIC softgl)

add_executable(meshlet_view view.cpp)
target_link_libraries(meshlet_view PRIVATE meshlet_renderer minifb::minifb)

add_executable(meshlet_bench bench.cpp)
target_link_libraries(meshlet_bench PRIVATE meshlet_renderer)
