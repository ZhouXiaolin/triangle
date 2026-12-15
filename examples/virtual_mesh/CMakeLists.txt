add_library(virtual_mesh_renderer STATIC virtual_mesh_renderer.cpp)
target_include_directories(virtual_mesh_renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(virtual_mesh_renderer PUBLIC softgl)

add_executable(virtual_mesh_view view.cpp)
target_link_libraries(virtual_mesh_view PRIVATE virtual_mesh_renderer minifb::minifb)
target_compile_definitions(virtual_mesh_view PRIVATE
  VGM_DERIVED_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

add_executable(virtual_mesh_bench bench.cpp)
target_link_libraries(virtual_mesh_bench PRIVATE virtual_mesh_renderer)

add_executable(virtual_mesh_check check.cpp)
target_link_libraries(virtual_mesh_check PRIVATE softgl)

add_executable(virtual_mesh_asset_check vgm_asset_check.cpp)
target_link_libraries(virtual_mesh_asset_check PRIVATE softgl)

add_executable(vmz8_decode_check vmz8_decode_check.cpp)
target_link_libraries(vmz8_decode_check PRIVATE softgl)

if (BUILD_TESTING)
  add_test(NAME virtual_mesh_check COMMAND virtual_mesh_check)
  add_test(NAME virtual_mesh_asset_check_self_check COMMAND virtual_mesh_asset_check --self-check)
endif()