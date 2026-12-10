cmake_minimum_required(VERSION 3.5)
project(ranger LANGUAGES C CXX)
include (GNUInstallDirs)

## ======================================================================================##
## Check for C++14
## ======================================================================================##
set (CMAKE_CXX_STANDARD 14)
set (CMAKE_CXX_STANDARD_REQUIRED TRUE)

## ======================================================================================##
## Compiler flags
## ======================================================================================##
include (CheckCXXCompilerFlag)
check_cxx_compiler_flag ("-Wall" COMPILER_SUPPORTS_WALL)
if (COMPILER_SUPPORTS_WALL)
  set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
endif ()

## ======================================================================================##
## Threads
## ======================================================================================##
set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)

## ======================================================================================##
## Subdirectories and source files
## ======================================================================================##
include_directories(src src/utility src/Forest src/Tree)
file(GLOB_RECURSE SOURCES src/*.cpp)

## ======================================================================================##
## Debug and release targets
## ======================================================================================##
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
ADD_CUSTOM_TARGET(debug
  COMMAND ${CMAKE_COMMAND} -DCMAKE_BUILD_TYPE=Debug ${CMAKE_SOURCE_DIR}
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target all
  COMMENT "Switch CMAKE_BUILD_TYPE to Debug"
  )
ADD_CUSTOM_TARGET(release
  COMMAND ${CMAKE_COMMAND} -DCMAKE_BUILD_TYPE=Release ${CMAKE_SOURCE_DIR}
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target all
  COMMENT "Switch CMAKE_BUILD_TYPE to Release"
  )

## ======================================================================================##
## Library
## ======================================================================================##
file(GLOB_RECURSE SOURCES src/utility/*.cpp src/Forest/*.cpp src/Tree/*.cpp)
if (MSVC)
  list(APPEND SOURCES src/getopt/getopt.c)
endif ()
option(BUILD_SHARED_LIBS "shared/static lib" OFF)
add_library(ranger ${SOURCES})
target_include_directories(ranger PUBLIC src/utility src/Forest src/Tree src)
if (MSVC)
  target_include_directories(ranger PRIVATE src/getopt)
endif ()
target_link_libraries(ranger Threads::Threads)

# Node-level backends are opt-in at runtime. The scalar build needs no CUDA.
option(RANGER_NODE_LEVEL_CUDA "Build the node-level V2 CUDA backend" OFF)
target_sources(ranger PRIVATE node_level/CpuSplit.cpp node_level/PrepareBatch.cpp
  node_level/RangerBatch.cpp node_level/Run.cpp)
target_include_directories(ranger PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/node_level")
target_compile_definitions(ranger PUBLIC RANGER_NODE_LEVEL)
if(RANGER_NODE_LEVEL_CUDA)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES to an architecture supported by your GPU and nvcc")
  endif()
  if(POLICY CMP0104)
    cmake_policy(SET CMP0104 NEW)
  endif()
  enable_language(CUDA)
  target_sources(ranger PRIVATE node_level/CudaWorkspace.cu node_level/SplitKernel.cu)
  target_compile_definitions(ranger PUBLIC RANGER_NODE_LEVEL_CUDA)
  target_compile_options(ranger PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  set_target_properties(ranger PROPERTIES CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED ON)
  if(CMAKE_VERSION VERSION_LESS 3.18)
    if(NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^[0-9]+$")
      message(FATAL_ERROR "CMake older than 3.18 requires one numeric CUDA architecture")
    endif()
    set(arch "${CMAKE_CUDA_ARCHITECTURES}")
    target_compile_options(ranger PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${arch},code=sm_${arch}>)
  else()
    set_property(TARGET ranger PROPERTY CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
endif()

install(TARGETS ranger RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
                       LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                       ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
file(GLOB_RECURSE HEADERS src/*.h)
list(APPEND HEADERS node_level/Run.h node_level/SplitBackend.h)
install (FILES ${HEADERS} DESTINATION include/ranger)

## ======================================================================================##
## Executable
## ======================================================================================##
add_executable(ranger-cli src/main.cpp)
set_target_properties(ranger-cli PROPERTIES OUTPUT_NAME ranger)
target_link_libraries(ranger-cli ranger)
install(TARGETS ranger-cli DESTINATION ${CMAKE_INSTALL_BINDIR})

## ======================================================================================##
## Test
## ======================================================================================##
enable_testing()
add_test(NAME help COMMAND ranger-cli --help)
add_executable(ranger-split-test node_level/SplitTest.cpp)
target_link_libraries(ranger-split-test PRIVATE ranger)
add_test(NAME packed_split_cpu COMMAND ranger-split-test)

if(RANGER_NODE_LEVEL_CUDA)
  add_executable(ranger-split-workload node_level/Workload.cpp)
  target_link_libraries(ranger-split-workload PRIVATE ranger)
endif()
