add_executable(compute compute.cpp)
target_link_libraries(compute PRIVATE softgl)

add_executable(command_buffer_check command_buffer_check.cpp)
target_link_libraries(command_buffer_check PRIVATE softgl)

add_executable(job_system_check job_system_check.cpp)
target_link_libraries(job_system_check PRIVATE softgl)

if (BUILD_TESTING)
  add_test(NAME command_buffer_check COMMAND command_buffer_check)
  # Bounded waits inside the binary; this timeout is the outer backstop.
  add_test(NAME job_system_check COMMAND job_system_check)
  set_tests_properties(job_system_check PROPERTIES TIMEOUT 600)
endif()
