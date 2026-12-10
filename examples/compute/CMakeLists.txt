add_executable(compute compute.cpp)
target_link_libraries(compute PRIVATE softgl)

add_executable(command_buffer_check command_buffer_check.cpp)
target_link_libraries(command_buffer_check PRIVATE softgl)

if (BUILD_TESTING)
  add_test(NAME command_buffer_check COMMAND command_buffer_check)
endif()
