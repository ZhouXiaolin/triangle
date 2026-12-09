add_library(ddgi_renderer STATIC ddgi_renderer.cpp)
target_include_directories(ddgi_renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ddgi_renderer PUBLIC softgl)

add_executable(ddgi_view view.cpp)
target_link_libraries(ddgi_view PRIVATE ddgi_renderer minifb::minifb)

add_executable(ddgi_bench bench.cpp)
target_link_libraries(ddgi_bench PRIVATE ddgi_renderer)

add_executable(ddgi_check check.cpp)
target_link_libraries(ddgi_check PRIVATE ddgi_renderer)
