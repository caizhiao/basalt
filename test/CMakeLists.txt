cmake_minimum_required(VERSION 3.24)

include(GoogleTest)

set(BASALT_TEST_INCLUDE_DIRS
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/basalt/utils)

if(BASALT_BUILD_TESTS)
  add_executable(test_spline_opt src/test_spline_opt.cpp)
  target_link_libraries(test_spline_opt GTest::gtest GTest::gtest_main basalt)

  add_executable(test_vio src/test_vio.cpp)
  target_link_libraries(test_vio GTest::gtest GTest::gtest_main basalt)

  add_executable(test_nfr src/test_nfr.cpp)
  target_link_libraries(test_nfr GTest::gtest GTest::gtest_main basalt)

  add_executable(test_qr src/test_qr.cpp)
  target_link_libraries(test_qr GTest::gtest GTest::gtest_main basalt)

  add_executable(test_linearization src/test_linearization.cpp)
  target_link_libraries(test_linearization GTest::gtest GTest::gtest_main basalt)

  add_executable(test_patch src/test_patch.cpp)
  target_link_libraries(test_patch GTest::gtest GTest::gtest_main basalt)

  foreach(_target test_spline_opt test_vio test_nfr test_qr test_linearization test_patch)
    target_include_directories(${_target} PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
    gtest_add_tests(TARGET ${_target} AUTO)
  endforeach()
endif()

if(BASALT_BUILD_TESTS OR BASALT_BUILD_X3_TESTS)
  add_executable(test_apriltag_size_manifest
    src/test_apriltag_size_manifest.cpp)
  target_link_libraries(test_apriltag_size_manifest
    GTest::gtest GTest::gtest_main basalt apriltag)
  target_include_directories(test_apriltag_size_manifest
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_apriltag_size_manifest AUTO)

  add_executable(test_mapper_apriltag_diagnostics
    src/test_mapper_apriltag_diagnostics.cpp)
  target_link_libraries(test_mapper_apriltag_diagnostics
    GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_mapper_apriltag_diagnostics
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_mapper_apriltag_diagnostics AUTO)

  add_executable(test_mapper_trajectory src/test_mapper_trajectory.cpp)
  target_link_libraries(test_mapper_trajectory
    GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_mapper_trajectory
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_mapper_trajectory AUTO)

  add_executable(test_time_utils src/test_time_utils.cpp)
  target_link_libraries(test_time_utils GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_time_utils
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_time_utils AUTO)

  add_executable(test_mapper_robustness src/test_mapper_robustness.cpp)
  target_link_libraries(test_mapper_robustness
    GTest::gtest GTest::gtest_main basalt apriltag)
  target_include_directories(test_mapper_robustness
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_mapper_robustness AUTO)

  add_executable(test_map_alignment src/test_map_alignment.cpp)
  target_link_libraries(test_map_alignment
    GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_map_alignment
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_map_alignment AUTO)

  add_executable(test_map_alignment_metrics
    src/test_map_alignment_metrics.cpp
    ${CMAKE_SOURCE_DIR}/src/map_alignment_metrics.cpp)
  target_link_libraries(test_map_alignment_metrics
    GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_map_alignment_metrics
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src)
  gtest_add_tests(TARGET test_map_alignment_metrics AUTO)

  add_executable(test_map_alignment_video
    src/test_map_alignment_video.cpp
    ${CMAKE_SOURCE_DIR}/src/map_alignment_video.cpp)
  target_link_libraries(test_map_alignment_video
    GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_map_alignment_video
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src)
  gtest_add_tests(TARGET test_map_alignment_video AUTO)

  add_executable(test_feature_mask src/test_feature_mask.cpp)
  target_link_libraries(test_feature_mask
    GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_feature_mask
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_feature_mask AUTO)

  add_executable(test_marg_data_io
    src/test_marg_data_io.cpp)
  target_link_libraries(test_marg_data_io
    GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_marg_data_io
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_marg_data_io AUTO)

  add_executable(test_trajectory_smoothness src/test_trajectory_smoothness.cpp)
  target_link_libraries(test_trajectory_smoothness
    GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_trajectory_smoothness
    PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_trajectory_smoothness AUTO)
endif()

if(BASALT_BUILD_X3_TESTS)
  add_executable(test_x3_offset_remap src/test_x3_offset_remap.cpp)
  target_link_libraries(test_x3_offset_remap GTest::gtest GTest::gtest_main basalt)
  target_include_directories(test_x3_offset_remap PRIVATE ${BASALT_TEST_INCLUDE_DIRS})
  gtest_add_tests(TARGET test_x3_offset_remap AUTO)
endif()
