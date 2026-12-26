add_subdirectory(IR)
add_subdirectory(Profile)
add_subdirectory(Analysis)
add_subdirectory(RouteModel)
add_subdirectory(Transforms)

if(TRITON_BUILD_UT)
  # The parent adds the Ascend unit-test targets after the model libraries.
  function(ascend_add_grid_dot_tests)
    target_sources(SimdSimtCostModel PRIVATE
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../unittests/GridStrideDotTest.cpp")
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL ascend_add_grid_dot_tests)
endif()
