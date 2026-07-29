cmake_minimum_required(VERSION 3.24)

project(basalt)

# Configure CCache if available
if (NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
  find_program(CCACHE_PROGRAM ccache)
  if(CCACHE_PROGRAM)
    message(STATUS "Found ccache: ${CCACHE_PROGRAM}")
    set(CMAKE_C_COMPILER_LAUNCHER   ${CCACHE_PROGRAM})
    set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
  else()
    message(STATUS "Didn't find ccache")
  endif()
else()
  message(STATUS "Compiler launcher already set. Not configuring ccache.")
  message(STATUS "CMAKE_C_COMPILER_LAUNCHER: ${CMAKE_C_COMPILER_LAUNCHER}")
  message(STATUS "CMAKE_CXX_COMPILER_LAUNCHER: ${CMAKE_CXX_COMPILER_LAUNCHER}")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(BASALT_X3_ONLY "Build only the X3 JPEG export and VIO workflow" ON)
option(BASALT_BUILD_SHARED_LIB "Build basalt core library as shared" ON)
option(BASALT_FULLY_STATIC_BINARIES "Link executables fully static" OFF)
option(BASALT_BUILD_GUI "Build GUI-capable executables with Pangolin" ON)
option(BASALT_BUILD_MAPPER "Build basalt_mapper executable" ON)
option(BASALT_BUILD_TOOLS "Build non-core Basalt tools" OFF)
option(BASALT_BUILD_TESTS "Build the full test suite" OFF)
option(BASALT_BUILD_X3_TESTS "Build X3-specific tests" ON)
option(BASALT_BUILD_REALSENSE "Build RealSense T265 tools when realsense2 is available" OFF)

set(CXX_MARCH "x86-64" CACHE STRING "CPU architecture passed to -march")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND
   NOT CXX_MARCH STREQUAL "x86-64")
  message(FATAL_ERROR
    "x86 builds require CXX_MARCH=x86-64 so Basalt and Eigen-based static "
    "dependencies such as OpenGV use the same SIMD ABI (got ${CXX_MARCH}).")
endif()

if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  set(BASALT_MARCH_FLAGS "-march=${CXX_MARCH}")
else()
  message(STATUS "Running on Apple ${CMAKE_SYSTEM_PROCESSOR}. Disabled -march flag.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Function for fully static linking (for non-GUI targets)
function(basalt_add_static_link_options target)
  if(BASALT_FULLY_STATIC_BINARIES AND UNIX AND NOT APPLE)
    target_link_options(${target} PRIVATE
      "$<$<CONFIG:Release>:-static>"
      "$<$<CONFIG:Release>:-static-libstdc++>"
      "$<$<CONFIG:Release>:-static-libgcc>"
    )
  endif()
endfunction()

# Function for GUI targets that need system libs (EGL, OpenGL, X11) dynamically
function(basalt_add_gui_link_options target)
  if(BASALT_FULLY_STATIC_BINARIES AND UNIX AND NOT APPLE)
    target_link_options(${target} PRIVATE
      "$<$<CONFIG:Release>:-static-libstdc++>"
      "$<$<CONFIG:Release>:-static-libgcc>"
    )
  endif()
endfunction()

function(basalt_add_macos_runtime_paths target)
  if(APPLE)
    set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH "@executable_path/../lib")
    set_property(TARGET ${target} PROPERTY INSTALL_RPATH "@executable_path/../lib")
  endif()
endfunction()

set(CMAKE_REQUIRED_FLAGS "-Wno-error")

# save flags passed by user
set(BASALT_PASSED_CXX_FLAGS "${CMAKE_CXX_FLAGS}")

set(CMAKE_CXX_FLAGS_DEBUG  "-O0 -g -DEIGEN_INITIALIZE_MATRICES_BY_NAN")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -g -DEIGEN_INITIALIZE_MATRICES_BY_NAN")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_CIDEBUG  "-O0 -DEIGEN_INITIALIZE_MATRICES_BY_NAN")
set(CMAKE_CXX_FLAGS_CIRELWITHDEBINFO "-O3 -DEIGEN_INITIALIZE_MATRICES_BY_NAN")

set(BASALT_CXX_FLAGS "-Wall -Wextra -Werror -Wno-error=unused-parameter -ftemplate-backtrace-limit=0")

if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-exceptions -fcolor-diagnostics -Wno-error=deprecated-declarations")
  set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-error=unused-variable -Wno-error=unused-but-set-variable")
  set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-error=missing-template-arg-list-after-template-kw")
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"
     AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 20)
    set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -frelaxed-template-template-args")
  endif()

  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 10)
    set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-misleading-indentation -Wno-error=deprecated-copy")
  endif()

  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
    set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-error=unused-but-set-variable")
  endif()

  if(NOT TBB_USE_GLIBCXX_VERSION AND UNIX AND NOT APPLE)
    if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
      string(REPLACE "." "0" TBB_USE_GLIBCXX_VERSION ${CMAKE_CXX_COMPILER_VERSION})
    endif()
    add_definitions(-DTBB_USE_GLIBCXX_VERSION=${TBB_USE_GLIBCXX_VERSION})
  endif()
else()
  set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-error=maybe-uninitialized -Wno-error=implicit-fallthrough -Wno-error=deprecated-declarations")

  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10.0)
    set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-error=uninitialized")
  endif()

  if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 9.0)
    set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-error=deprecated-copy")
  endif()
  if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 10.0)
    set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -Wno-parentheses")
  endif()
endif()

if(APPLE)
  set(CMAKE_FIND_FRAMEWORK LAST)

  if(CMAKE_SYSTEM_VERSION VERSION_LESS 19.0.0)
    include_directories("/usr/local/opt/llvm/include/c++/v1")
    link_directories("/usr/local/opt/llvm/lib")
    add_compile_options("-nostdinc++")
    list(REMOVE_ITEM CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES "/usr/local/opt/llvm/include/c++/v1")
  endif()

  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(STATUS "Detected macOS with non-Apple clang")
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    message(STATUS "Detected macOS with Apple clang")
    if(CMAKE_SYSTEM_VERSION VERSION_LESS 18.0.0)
      message(WARNING "Detected Darwin version ${CMAKE_SYSTEM_VERSION}, which is earlier than macos 10.14 Mojave.")
    endif()
  else()
    message(WARNING "Detected macOS with unsupported compiler ${CMAKE_CXX_COMPILER_ID}")
  endif()
elseif(UNIX)
  set(STD_CXX_FS stdc++fs)

  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(STATUS "Detected Linux with clang.")
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(STATUS "Detected Linux with gcc.")
  else()
    message(WARNING "Detected Linux with unsupported compiler ${CMAKE_CXX_COMPILER_ID}")
  endif()
else()
  message(WARNING "Only Linux and macOS are currently supported")
endif()

set(BASALT_CXX_FLAGS "${BASALT_CXX_FLAGS} -DEIGEN_DONT_PARALLELIZE")

option(BASALT_INSTANTIATIONS_DOUBLE "Instantiate templates for Scalar=double." OFF)
option(BASALT_INSTANTIATIONS_FLOAT "Instantiate templates for Scalar=float." ON)

if(BASALT_BUILD_MAPPER AND NOT BASALT_INSTANTIATIONS_DOUBLE)
  message(STATUS "Enabling BASALT_INSTANTIATIONS_DOUBLE because BASALT_BUILD_MAPPER is ON")
  set(BASALT_INSTANTIATIONS_DOUBLE ON CACHE BOOL
      "Instantiate templates for Scalar=double." FORCE)
endif()

if(BASALT_INSTANTIATIONS_DOUBLE)
  list(APPEND BASALT_COMPILE_DEFINITIONS BASALT_INSTANTIATIONS_DOUBLE)
endif()
if(BASALT_INSTANTIATIONS_FLOAT)
  list(APPEND BASALT_COMPILE_DEFINITIONS BASALT_INSTANTIATIONS_FLOAT)
endif()
if(BASALT_X3_ONLY)
  list(APPEND BASALT_COMPILE_DEFINITIONS BASALT_X3_ONLY)
endif()

set(CMAKE_CXX_FLAGS "${BASALT_CXX_FLAGS} ${BASALT_MARCH_FLAGS} ${BASALT_PASSED_CXX_FLAGS}")

find_package(Eigen3 CONFIG REQUIRED)
find_package(TBB CONFIG REQUIRED)
file(GLOB BASALT_INSTA_METADATA_ARCHIVES
  "${CMAKE_CURRENT_SOURCE_DIR}/../Insta资料/Latest Metadata SDK/*Linux*.tar.gz"
  "${CMAKE_CURRENT_SOURCE_DIR}/../Metadata SDK/Latest Metadata SDK/*Linux*.tar.gz")
set(INSTA_METADATA_SDK_ROOT "" CACHE PATH "Path to extracted Insta360 Metadata SDK root")
if(NOT INSTA_METADATA_SDK_ROOT)
  list(LENGTH BASALT_INSTA_METADATA_ARCHIVES BASALT_INSTA_METADATA_ARCHIVE_COUNT)
  if(BASALT_INSTA_METADATA_ARCHIVE_COUNT GREATER 0)
    list(GET BASALT_INSTA_METADATA_ARCHIVES 0 BASALT_INSTA_METADATA_ARCHIVE)
    set(BASALT_INSTA_METADATA_EXTRACT_DIR "${CMAKE_BINARY_DIR}/insta_metadata_sdk")
    file(MAKE_DIRECTORY "${BASALT_INSTA_METADATA_EXTRACT_DIR}")
    file(ARCHIVE_EXTRACT INPUT "${BASALT_INSTA_METADATA_ARCHIVE}" DESTINATION "${BASALT_INSTA_METADATA_EXTRACT_DIR}")
    file(GLOB BASALT_INSTA_METADATA_SDK_DIRS "${BASALT_INSTA_METADATA_EXTRACT_DIR}/*Linux*")
    list(GET BASALT_INSTA_METADATA_SDK_DIRS 0 INSTA_METADATA_SDK_ROOT)
  endif()
endif()
if(NOT EXISTS "${INSTA_METADATA_SDK_ROOT}/include/metaData.h")
  message(FATAL_ERROR "Insta360 Metadata SDK not found. Set INSTA_METADATA_SDK_ROOT or keep the Linux SDK archive under ../Insta资料/Latest Metadata SDK")
endif()
add_library(InstaMetadataSDK SHARED IMPORTED)
set_target_properties(InstaMetadataSDK PROPERTIES
  IMPORTED_LOCATION "${INSTA_METADATA_SDK_ROOT}/lib/libInsMetaDataSDK.so"
  INTERFACE_INCLUDE_DIRECTORIES "${INSTA_METADATA_SDK_ROOT}/include")

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc calib3d features2d imgcodecs videoio)
if(NOT BASALT_X3_ONLY)
  file(GLOB BASALT_VCPKG_BOOST_CONFIG "${CMAKE_BINARY_DIR}/vcpkg_installed/*/share/boost/BoostConfig.cmake")
  if(BASALT_VCPKG_BOOST_CONFIG)
    list(GET BASALT_VCPKG_BOOST_CONFIG 0 BASALT_VCPKG_BOOST_CONFIG)
    get_filename_component(BASALT_VCPKG_BOOST_DIR "${BASALT_VCPKG_BOOST_CONFIG}" DIRECTORY)
    set(Boost_DIR "${BASALT_VCPKG_BOOST_DIR}" CACHE PATH "Boost config directory" FORCE)
  endif()
  find_package(Boost CONFIG REQUIRED COMPONENTS date_time filesystem format program_options regex thread)
  find_package(lz4 CONFIG REQUIRED)
endif()
find_package(fmt CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
find_package(magic_enum CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(opengv CONFIG REQUIRED)
get_filename_component(BASALT_OPENGV_INSTALL_PREFIX
  "${opengv_DIR}/../../.." ABSOLUTE)
set(BASALT_OPENGV_BUILD_INFO
  "${BASALT_OPENGV_INSTALL_PREFIX}/share/basalt/opengv-build-info.txt")
if(EXISTS "${BASALT_OPENGV_BUILD_INFO}")
  file(STRINGS "${BASALT_OPENGV_BUILD_INFO}" BASALT_OPENGV_CPU_TARGET_LINE
    REGEX "^cpu_target=")
  string(REGEX REPLACE "^cpu_target=" "" BASALT_OPENGV_CPU_TARGET
    "${BASALT_OPENGV_CPU_TARGET_LINE}")
  if(BASALT_OPENGV_CPU_TARGET AND
     NOT BASALT_OPENGV_CPU_TARGET STREQUAL CXX_MARCH)
    message(FATAL_ERROR
      "OpenGV was built for ${BASALT_OPENGV_CPU_TARGET}, but Basalt is "
      "configured for ${CXX_MARCH}. Rebuild both with the same CPU target.")
  endif()
endif()
if(NOT BASALT_X3_ONLY)
  find_package(rosbag CONFIG REQUIRED)
endif()
if(BASALT_BUILD_GUI)
  find_package(Pangolin CONFIG REQUIRED)
endif()
find_package(basalt-headers CONFIG REQUIRED)
if(BASALT_BUILD_TESTS OR BASALT_BUILD_X3_TESTS)
  find_package(GTest CONFIG REQUIRED)
endif()

get_target_property(BASALT_EIGEN_INCLUDE_DIRS Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
if(NOT BASALT_EIGEN_INCLUDE_DIRS)
  message(FATAL_ERROR "Eigen3::Eigen does not publish include directories")
endif()

set(_basalt_eigen_include_dirs "")
set(_basalt_eigen_include_dirs_changed OFF)
foreach(_dir IN LISTS BASALT_EIGEN_INCLUDE_DIRS)
  if(_dir MATCHES "^/include/eigen3?(/unsupported)?$")
    string(REGEX REPLACE "^/include" "/usr/local/include" _fixed_dir "${_dir}")
    if(EXISTS "${_fixed_dir}")
      list(APPEND _basalt_eigen_include_dirs "${_fixed_dir}")
      set(_basalt_eigen_include_dirs_changed ON)
    else()
      list(APPEND _basalt_eigen_include_dirs "${_dir}")
    endif()
  elseif(_dir STREQUAL "/include" AND EXISTS "/usr/local/include/eigen3")
    list(APPEND _basalt_eigen_include_dirs "/usr/local/include/eigen3")
    set(_basalt_eigen_include_dirs_changed ON)
  else()
    list(APPEND _basalt_eigen_include_dirs "${_dir}")
  endif()
endforeach()
if(_basalt_eigen_include_dirs_changed)
  list(REMOVE_DUPLICATES _basalt_eigen_include_dirs)
  set(BASALT_EIGEN_INCLUDE_DIRS "${_basalt_eigen_include_dirs}")
  set_target_properties(Eigen3::Eigen PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${BASALT_EIGEN_INCLUDE_DIRS}")
endif()

function(basalt_normalize_eigen_includes target_name)
  if(NOT TARGET ${target_name})
    return()
  endif()

  get_target_property(_include_dirs ${target_name} INTERFACE_INCLUDE_DIRECTORIES)
  if(NOT _include_dirs)
    return()
  endif()

  set(_filtered_include_dirs "")
  set(_saw_eigen_include_dir OFF)
  set(_changed_include_dirs OFF)
  foreach(_dir IN LISTS _include_dirs)
    if(_dir STREQUAL "/include")
      if(EXISTS "/usr/local/include")
        list(APPEND _filtered_include_dirs "/usr/local/include")
      endif()
      set(_changed_include_dirs ON)
    elseif(_dir MATCHES "^/include/eigen3?(/unsupported)?$")
      set(_saw_eigen_include_dir ON)
      set(_changed_include_dirs ON)
    elseif(_dir MATCHES ".*/eigen3?(/unsupported)?$")
      set(_saw_eigen_include_dir ON)
      set(_changed_include_dirs ON)
    else()
      list(APPEND _filtered_include_dirs "${_dir}")
    endif()
  endforeach()

  if(_saw_eigen_include_dir)
    list(APPEND _filtered_include_dirs ${BASALT_EIGEN_INCLUDE_DIRS})
  endif()

  if(_changed_include_dirs)
    list(REMOVE_DUPLICATES _filtered_include_dirs)
    set_target_properties(${target_name} PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${_filtered_include_dirs}")
  endif()
endfunction()

if(BASALT_BUILD_GUI)
  set(BASALT_PANGO_TARGETS ${Pangolin_LIBRARIES})
else()
  set(BASALT_PANGO_TARGETS)
endif()

foreach(_target
    Eigen3::Eigen
    Sophus::Sophus
    cereal::cereal
    magic_enum::magic_enum
    opengv
    basalt::basalt-headers
    ${BASALT_PANGO_TARGETS})
  basalt_normalize_eigen_includes(${_target})
endforeach()

add_library(basalt::opencv INTERFACE IMPORTED)
set_property(TARGET basalt::opencv PROPERTY INTERFACE_INCLUDE_DIRECTORIES ${OpenCV_INCLUDE_DIRS})
set_property(TARGET basalt::opencv PROPERTY INTERFACE_LINK_LIBRARIES ${OpenCV_LIBS})

# Build bundled apriltag library for calibration and optional VIO initialization.
add_subdirectory(thirdparty/apriltag EXCLUDE_FROM_ALL)

add_library(basalt::cli11 INTERFACE IMPORTED)
set_property(TARGET basalt::cli11 PROPERTY INTERFACE_LINK_LIBRARIES CLI11::CLI11)

add_library(basalt::magic_enum INTERFACE IMPORTED)
set_property(TARGET basalt::magic_enum PROPERTY INTERFACE_LINK_LIBRARIES magic_enum::magic_enum)

add_library(basalt::mcap INTERFACE IMPORTED)
set_property(TARGET basalt::mcap PROPERTY INTERFACE_INCLUDE_DIRECTORIES
  ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/mcap/include)

enable_testing()

# main library
if(BASALT_BUILD_SHARED_LIB)
  add_library(basalt SHARED)
else()
  add_library(basalt STATIC)
endif()

# Install basalt library
install(TARGETS basalt
  EXPORT BasaltTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
  ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
  RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}/bin)

# List all header and source files with target_sources.
# This ensures, e.g., that QtCreator >= 6.0 properly recognize these headers to belong to the project.
# To support cmake < 3.13, use absolute paths (see: https://crascit.com/2016/01/31/enhanced-source-file-handling-with-target_sources/)
target_sources(basalt
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/calibration/aprilgrid.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/calibration/calibration_helper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/calibration/cam_calib.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/calibration/cam_imu_calib.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/calibration/vignette.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/device/rs_t265.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hash_bow/hash_bow.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/dataset_io.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/dataset_io_euroc.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/dataset_io_kitti.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/dataset_io_x3.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/dataset_io_rosbag.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/dataset_io_uzh.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/x3_offset_remap.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/marg_data_io.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/io/mapper_map_io.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/linearization/block_diagonal.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/linearization/imu_block.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/linearization/landmark_block.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/linearization/landmark_block_abs_dynamic.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/linearization/linearization_abs_qr.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/linearization/linearization_abs_sc.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/linearization/linearization_base.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/linearization/linearization_rel_sc.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optical_flow/frame_to_frame_optical_flow.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optical_flow/multiscale_frame_to_frame_optical_flow.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optical_flow/optical_flow.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optical_flow/patch.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optical_flow/patch_optical_flow.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optical_flow/patterns.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optimization/accumulator.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optimization/linearize.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optimization/poses_linearize.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optimization/poses_optimize.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optimization/spline_linearize.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/optimization/spline_optimize.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/ba_utils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/cast_utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/common_types.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/filesystem.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/format.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/imu_types.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/keypoints.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/mapper_trajectory.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/mapper_apriltag_diagnostics.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/map_alignment.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/nfr.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/sim_utils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/system_utils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/test_utils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/time_sync.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/time_utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/trajectory_smoothness.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/tracks.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/union_find.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/vio_config.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/utils/vis_utils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/ba_base.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/landmark_database.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/marg_helper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/nfr_mapper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/sc_ba_base.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/sqrt_ba_base.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/sqrt_keypoint_vio.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/sqrt_keypoint_vo.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/vi_estimator/vio_estimator.h
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/calibration/aprilgrid.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/calibration/calibraiton_helper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/calibration/vignette.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/io/dataset_io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/io/dataset_io_x3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/io/marg_data_io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/io/mapper_map_io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/io/x3_offset_remap.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/linearization/landmark_block.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/linearization/linearization_abs_qr.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/linearization/linearization_abs_sc.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/linearization/linearization_base.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/linearization/linearization_rel_sc.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/optical_flow/optical_flow.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/keypoints.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/feature_mask.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/mapper_trajectory.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/mapper_apriltag_diagnostics.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/map_alignment.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/map_alignment_projective.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/apriltag_cache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/apriltag_size_manifest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/system_utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/time_sync.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/time_utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/trajectory_smoothness.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/vio_config.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/ba_base.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/landmark_database.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/marg_helper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/nfr_mapper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/sc_ba_base.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/sqrt_ba_base.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/sqrt_keypoint_vio.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/sqrt_keypoint_vo.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/vio_estimator.cpp
)

if(BASALT_X3_ONLY)
  set(_basalt_x3_header_only_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/src/calibration/aprilgrid.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/calibration/calibraiton_helper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/calibration/vignette.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/sqrt_keypoint_vo.cpp)
  if(NOT BASALT_BUILD_MAPPER)
    list(APPEND _basalt_x3_header_only_sources
      ${CMAKE_CURRENT_SOURCE_DIR}/src/vi_estimator/nfr_mapper.cpp)
  endif()
  set_source_files_properties(
    ${_basalt_x3_header_only_sources}
    PROPERTIES HEADER_FILE_ONLY ON)
endif()

target_link_libraries(basalt
  PUBLIC ${STD_CXX_FS} Eigen3::Eigen basalt::opencv basalt::basalt-headers TBB::tbb
  PRIVATE basalt::magic_enum basalt::mcap opengv nlohmann_json::nlohmann_json fmt::fmt InstaMetadataSDK)
target_link_libraries(basalt PRIVATE apriltag)
if(NOT BASALT_X3_ONLY)
  target_link_libraries(basalt PRIVATE rosbag)
endif()
target_include_directories(basalt PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(NOT BASALT_X3_ONLY)
  target_include_directories(basalt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ros/include)
endif()
target_compile_definitions(basalt PUBLIC ${BASALT_COMPILE_DEFINITIONS})
#target_compile_definitions(basalt PUBLIC BASALT_DISABLE_ASSERTS)


set(BASALT_INSTALL_TARGETS basalt basalt_vio basalt_x3_export basalt_mcap_x3_extract)

if(BASALT_BUILD_TOOLS AND NOT BASALT_X3_ONLY)
  add_executable(basalt_calibrate src/calibrate.cpp src/calibration/cam_calib.cpp)
  target_link_libraries(basalt_calibrate basalt ${BASALT_PANGO_TARGETS} basalt::cli11)
  basalt_add_gui_link_options(basalt_calibrate)
  basalt_add_macos_runtime_paths(basalt_calibrate)
  list(APPEND BASALT_INSTALL_TARGETS basalt_calibrate)

  add_executable(basalt_calibrate_imu src/calibrate_imu.cpp src/calibration/cam_imu_calib.cpp)
  target_link_libraries(basalt_calibrate_imu basalt ${BASALT_PANGO_TARGETS} basalt::cli11)
  basalt_add_gui_link_options(basalt_calibrate_imu)
  basalt_add_macos_runtime_paths(basalt_calibrate_imu)
  list(APPEND BASALT_INSTALL_TARGETS basalt_calibrate_imu)

  add_executable(basalt_vio_sim src/vio_sim.cpp)
  target_link_libraries(basalt_vio_sim basalt ${BASALT_PANGO_TARGETS} basalt::cli11)
  basalt_add_gui_link_options(basalt_vio_sim)
  basalt_add_macos_runtime_paths(basalt_vio_sim)
  list(APPEND BASALT_INSTALL_TARGETS basalt_vio_sim)

  add_executable(basalt_mapper_sim src/mapper_sim.cpp)
  target_link_libraries(basalt_mapper_sim basalt ${BASALT_PANGO_TARGETS} basalt::cli11)
  basalt_add_gui_link_options(basalt_mapper_sim)
  basalt_add_macos_runtime_paths(basalt_mapper_sim)
  list(APPEND BASALT_INSTALL_TARGETS basalt_mapper_sim)

  if(BASALT_INSTANTIATIONS_DOUBLE)
    add_executable(basalt_mapper_sim_naive src/mapper_sim_naive.cpp)
    target_link_libraries(basalt_mapper_sim_naive basalt ${BASALT_PANGO_TARGETS} basalt::cli11)
    basalt_add_gui_link_options(basalt_mapper_sim_naive)
    basalt_add_macos_runtime_paths(basalt_mapper_sim_naive)
    list(APPEND BASALT_INSTALL_TARGETS basalt_mapper_sim_naive)
  endif()


  add_executable(basalt_opt_flow src/opt_flow.cpp)
  target_link_libraries(basalt_opt_flow basalt ${BASALT_PANGO_TARGETS} basalt::cli11)
  basalt_add_gui_link_options(basalt_opt_flow)
  basalt_add_macos_runtime_paths(basalt_opt_flow)
  list(APPEND BASALT_INSTALL_TARGETS basalt_opt_flow)
endif()

if(BASALT_BUILD_MAPPER)
  add_executable(basalt_mapper src/mapper.cpp)
  target_link_libraries(basalt_mapper basalt apriltag ${BASALT_PANGO_TARGETS} basalt::cli11)
  basalt_add_gui_link_options(basalt_mapper)
  basalt_add_macos_runtime_paths(basalt_mapper)
  list(APPEND BASALT_INSTALL_TARGETS basalt_mapper)

  add_executable(basalt_map_align
    src/map_align.cpp
    src/map_alignment_metrics.cpp)
  target_link_libraries(basalt_map_align basalt basalt::cli11 nlohmann_json::nlohmann_json)
  basalt_add_static_link_options(basalt_map_align)
  basalt_add_macos_runtime_paths(basalt_map_align)
  list(APPEND BASALT_INSTALL_TARGETS basalt_map_align)

  if(BASALT_BUILD_GUI)
    add_executable(basalt_map_alignment_gui
      src/map_alignment_gui.cpp
      src/map_alignment_video.cpp)
    target_link_libraries(basalt_map_alignment_gui
      PRIVATE basalt basalt::mcap basalt::opencv basalt::cli11
      nlohmann_json::nlohmann_json fmt::fmt ${BASALT_PANGO_TARGETS})
    basalt_add_gui_link_options(basalt_map_alignment_gui)
    basalt_add_macos_runtime_paths(basalt_map_alignment_gui)
    list(APPEND BASALT_INSTALL_TARGETS basalt_map_alignment_gui)
  endif()
endif()

if(BASALT_BUILD_GUI)
  add_executable(basalt_vio_trajectory_gui
    src/map_alignment_gui.cpp
    src/map_alignment_video.cpp)
  target_compile_definitions(basalt_vio_trajectory_gui
    PRIVATE BASALT_VIO_TRAJECTORY_GUI_ONLY=1)
  target_link_libraries(basalt_vio_trajectory_gui
    PRIVATE basalt basalt::mcap basalt::opencv basalt::cli11
    nlohmann_json::nlohmann_json fmt::fmt ${BASALT_PANGO_TARGETS})
  basalt_add_gui_link_options(basalt_vio_trajectory_gui)
  basalt_add_macos_runtime_paths(basalt_vio_trajectory_gui)
  list(APPEND BASALT_INSTALL_TARGETS basalt_vio_trajectory_gui)
endif()

add_executable(basalt_vio src/vio.cpp)
target_link_libraries(basalt_vio basalt apriltag ${BASALT_PANGO_TARGETS} basalt::cli11 fmt::fmt spdlog::spdlog)
basalt_add_gui_link_options(basalt_vio)
basalt_add_macos_runtime_paths(basalt_vio)

add_executable(basalt_x3_export src/x3_export.cpp)
target_link_libraries(basalt_x3_export basalt basalt::cli11 InstaMetadataSDK)
basalt_add_static_link_options(basalt_x3_export)
basalt_add_macos_runtime_paths(basalt_x3_export)

add_executable(basalt_mcap_x3_extract src/mcap_x3_extract.cpp)
target_link_libraries(basalt_mcap_x3_extract
  PRIVATE ${STD_CXX_FS} basalt::mcap basalt::opencv basalt::cli11)
basalt_add_static_link_options(basalt_mcap_x3_extract)
basalt_add_macos_runtime_paths(basalt_mcap_x3_extract)

add_executable(basalt_feature_mask src/feature_mask_pangolin.cpp)
target_link_libraries(basalt_feature_mask
  PRIVATE ${STD_CXX_FS} basalt ${BASALT_PANGO_TARGETS} basalt::cli11)
basalt_add_static_link_options(basalt_feature_mask)
basalt_add_macos_runtime_paths(basalt_feature_mask)
list(APPEND BASALT_INSTALL_TARGETS basalt_feature_mask)

add_executable(basalt_apriltag_cache src/apriltag_cache.cpp)
target_link_libraries(basalt_apriltag_cache basalt apriltag basalt::cli11)
basalt_add_static_link_options(basalt_apriltag_cache)
basalt_add_macos_runtime_paths(basalt_apriltag_cache)
list(APPEND BASALT_INSTALL_TARGETS basalt_apriltag_cache)

if(BASALT_BUILD_TOOLS AND NOT BASALT_X3_ONLY)
  add_executable(basalt_time_alignment src/time_alignment.cpp)
  target_link_libraries(basalt_time_alignment basalt ${BASALT_PANGO_TARGETS} basalt::cli11)
  basalt_add_gui_link_options(basalt_time_alignment)
  basalt_add_macos_runtime_paths(basalt_time_alignment)
  list(APPEND BASALT_INSTALL_TARGETS basalt_time_alignment)

  add_executable(basalt_kitti_eval src/kitti_eval.cpp)
  target_link_libraries(basalt_kitti_eval basalt::basalt-headers basalt::cli11)
  basalt_add_static_link_options(basalt_kitti_eval)
  basalt_add_macos_runtime_paths(basalt_kitti_eval)
  list(APPEND BASALT_INSTALL_TARGETS basalt_kitti_eval)
endif()

if(BASALT_BUILD_REALSENSE AND NOT BASALT_X3_ONLY)
  find_package(realsense2 QUIET)
  if(realsense2_FOUND)
    add_executable(basalt_rs_t265_record src/rs_t265_record.cpp src/device/rs_t265.cpp)
    target_link_libraries(basalt_rs_t265_record basalt realsense2::realsense2 ${BASALT_PANGO_TARGETS} basalt::cli11)
    basalt_add_gui_link_options(basalt_rs_t265_record)
    basalt_add_macos_runtime_paths(basalt_rs_t265_record)
    list(APPEND BASALT_INSTALL_TARGETS basalt_rs_t265_record)

    add_executable(basalt_rs_t265_vio src/rs_t265_vio.cpp src/device/rs_t265.cpp)
    target_link_libraries(basalt_rs_t265_vio basalt realsense2::realsense2 ${BASALT_PANGO_TARGETS} basalt::cli11)
    basalt_add_gui_link_options(basalt_rs_t265_vio)
    basalt_add_macos_runtime_paths(basalt_rs_t265_vio)
    list(APPEND BASALT_INSTALL_TARGETS basalt_rs_t265_vio)

    if(UNIX AND NOT APPLE)
      find_library(UDEV_LIB udev REQUIRED)
      target_link_libraries(basalt_rs_t265_record "${UDEV_LIB}")
      target_link_libraries(basalt_rs_t265_vio "${UDEV_LIB}")
      target_link_options(basalt_rs_t265_record PRIVATE "LINKER:--allow-multiple-definition")
      target_link_options(basalt_rs_t265_vio PRIVATE "LINKER:--allow-multiple-definition")
    elseif(APPLE)
      find_library(SECURITY_FRAMEWORK Security REQUIRED)
      target_link_libraries(basalt_rs_t265_record "${SECURITY_FRAMEWORK}")
      target_link_libraries(basalt_rs_t265_vio "${SECURITY_FRAMEWORK}")
      target_link_options(basalt_rs_t265_record PRIVATE "LINKER:-ld_classic")
      target_link_options(basalt_rs_t265_vio PRIVATE "LINKER:-ld_classic")
      target_link_options(basalt_rs_t265_record PRIVATE "LINKER:-multiply_defined,suppress")
      target_link_options(basalt_rs_t265_vio PRIVATE "LINKER:-multiply_defined,suppress")
    endif()
  endif()
endif()

install(TARGETS ${BASALT_INSTALL_TARGETS}
  EXPORT BasaltTargets
  RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}/bin
  LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
  ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)

file(GLOB SCRIPTS_TO_INSTALL "${CMAKE_CURRENT_SOURCE_DIR}/scripts/basalt_*.py")
install(PROGRAMS ${SCRIPTS_TO_INSTALL} DESTINATION ${CMAKE_INSTALL_PREFIX}/bin)

file(GLOB CONFIG_FILES "${CMAKE_CURRENT_SOURCE_DIR}/data/*.json")
install(FILES ${CONFIG_FILES}
  DESTINATION ${CMAKE_INSTALL_PREFIX}/etc/basalt)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/data/udev"
  DESTINATION ${CMAKE_INSTALL_PREFIX}/etc/basalt)

# Minimal relocatable runtime used by scripts/package_linux_x3_pipeline.sh.
# System and /usr/local dependencies are intentionally provided by the Docker
# image; only Basalt and the Insta360 metadata runtime are installed here.
if(BASALT_BUILD_MAPPER)
  set(BASALT_X3_PIPELINE_RUNTIME_TARGETS
    basalt
    basalt_x3_export
    basalt_apriltag_cache
    basalt_vio
    basalt_mapper
    basalt_map_align)
  if(BASALT_BUILD_GUI)
    list(APPEND BASALT_X3_PIPELINE_RUNTIME_TARGETS basalt_map_alignment_gui)
  endif()

  if(UNIX AND NOT APPLE)
    set_property(TARGET basalt PROPERTY INSTALL_RPATH "$ORIGIN")
    foreach(_target IN LISTS BASALT_X3_PIPELINE_RUNTIME_TARGETS)
      if(NOT _target STREQUAL "basalt")
        set_property(TARGET ${_target} PROPERTY INSTALL_RPATH "$ORIGIN/../lib")
      endif()
    endforeach()
  endif()

  install(TARGETS ${BASALT_X3_PIPELINE_RUNTIME_TARGETS}
    RUNTIME DESTINATION bin COMPONENT basalt_x3_pipeline_runtime
    LIBRARY DESTINATION lib COMPONENT basalt_x3_pipeline_runtime
    ARCHIVE DESTINATION lib
    COMPONENT basalt_x3_pipeline_runtime)
  install(FILES "${INSTA_METADATA_SDK_ROOT}/lib/libInsMetaDataSDK.so"
    DESTINATION lib
    COMPONENT basalt_x3_pipeline_runtime)
  install(PROGRAMS
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_x3_mcap_dual_pipeline.py"
    DESTINATION scripts
    COMPONENT basalt_x3_pipeline_runtime)
  install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/data/x3_dual_no_overlap_vio_config.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/data/feature_mask_left_back.png"
    "${CMAKE_CURRENT_SOURCE_DIR}/data/feature_mask_left_front.png"
    "${CMAKE_CURRENT_SOURCE_DIR}/data/feature_mask_right_back.png"
    "${CMAKE_CURRENT_SOURCE_DIR}/data/feature_mask_right_front.png"
    DESTINATION data
    COMPONENT basalt_x3_pipeline_runtime)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
    DESTINATION .
    COMPONENT basalt_x3_pipeline_runtime)
endif()


if(BASALT_BUILD_TESTS OR BASALT_BUILD_X3_TESTS)
  add_subdirectory(test)
endif()
