add_library(rayquery_renderer STATIC rayquery_renderer.cpp)
target_include_directories(rayquery_renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(rayquery_renderer PUBLIC softgl)

add_executable(rayquery_view view.cpp)
target_link_libraries(rayquery_view PRIVATE rayquery_renderer minifb::minifb)

add_executable(rayquery_bench bench.cpp)
target_link_libraries(rayquery_bench PRIVATE rayquery_renderer)
