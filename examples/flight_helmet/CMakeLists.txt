add_library(helmet_renderer STATIC helmet_renderer.cpp)
target_include_directories(helmet_renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(helmet_renderer PUBLIC softgl)

add_executable(helmet_view view.cpp)
target_link_libraries(helmet_view PRIVATE helmet_renderer minifb::minifb)

add_executable(helmet_bench bench.cpp)
target_link_libraries(helmet_bench PRIVATE helmet_renderer)
