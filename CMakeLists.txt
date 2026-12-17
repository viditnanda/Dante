cmake_minimum_required(VERSION 3.20)
project(dante VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(DANTE_BUILD_TESTS "Build the standalone C++ tests" ON)
option(DANTE_PYTHON "Build the Python extension" OFF)

find_package(Threads REQUIRED)
add_library(dante_core STATIC
  cpp/src/config.cpp
  cpp/src/faces.cpp
  cpp/src/network.cpp
  cpp/src/planner.cpp
  cpp/src/executor.cpp
  cpp/src/program.cpp
  cpp/src/weak.cpp
  cpp/src/chen.cpp
  cpp/src/fourcycle.cpp
  cpp/src/evaluate.cpp)
target_link_libraries(dante_core PUBLIC Threads::Threads)
target_include_directories(dante_core PUBLIC cpp/include)
if(MSVC)
  target_compile_options(dante_core PRIVATE /W4)
else()
  target_compile_options(dante_core PRIVATE -Wall -Wextra)
endif()

if(DANTE_BUILD_TESTS AND NOT SKBUILD)
  enable_testing()
  add_executable(test_core cpp/tests/test_core.cpp)
  target_link_libraries(test_core PRIVATE dante_core)
  add_test(NAME core COMMAND test_core)
endif()

if(DANTE_PYTHON OR SKBUILD)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core NB_STATIC cpp/python/bindings.cpp)
  target_link_libraries(_core PRIVATE dante_core)
  install(TARGETS _core LIBRARY DESTINATION dante)
endif()
