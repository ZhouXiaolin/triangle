add_library(cornell_renderer STATIC cornell_renderer.cpp)
target_include_directories(cornell_renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cornell_renderer PUBLIC softgl)

add_executable(cornell_view view.cpp)
target_link_libraries(cornell_view PRIVATE cornell_renderer minifb::minifb)

add_executable(cornell_bench bench.cpp)
target_link_libraries(cornell_bench PRIVATE cornell_renderer)
