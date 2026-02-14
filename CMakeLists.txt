cmake_minimum_required(VERSION 3.18)
project(HybridRayTracer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -ftree-vectorize -funroll-loops")

# Profiling flags (optional)
option(ENABLE_PROFILING "Enable gprof profiling" OFF)
if(ENABLE_PROFILING)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pg")
endif()

# Coverage flags (optional)
option(ENABLE_COVERAGE "Enable gcov coverage" OFF)
if(ENABLE_COVERAGE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage")
endif()

# OpenMP support (REQUIRED for Phase 2)
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found - enabling parallel CPU backend")
    add_definitions(-DHAS_OPENMP)
else()
    message(FATAL_ERROR "OpenMP is REQUIRED for Phase 2 parallelization")
endif()

# CUDA support (optional - Phase 3)
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "CUDA found - enabling GPU backend")
    add_definitions(-DHAS_CUDA)
else()
    message(WARNING "CUDA not found - GPU backend disabled")
endif()

# MPI support (optional - Phase 4)
find_package(MPI)
if(MPI_CXX_FOUND)
    message(STATUS "MPI found - enabling distributed rendering")
    add_definitions(-DHAS_MPI)
else()
    message(WARNING "MPI not found - distributed rendering disabled")
endif()

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/src)

# ── Renderer Library (shared between renderer and benchmark) ──────────
set(RENDERER_LIB_SOURCES
    src/renderer/path_tracer_cpu.cpp
    src/scene/cornell_box.cpp
    src/io/ppm_writer.cpp
)

set(RENDERER_HEADERS
    src/math/vec3.h
    src/math/ray.h
    src/math/random.h
    src/scene/sphere.h
    src/scene/plane.h
    src/scene/camera.h
    src/scene/scene.h
    src/renderer/path_tracer.h
    src/io/ppm_writer.h
    src/core/timer.h
)

# Create shared library for renderer core
add_library(renderer_lib STATIC ${RENDERER_LIB_SOURCES} ${RENDERER_HEADERS})
target_link_libraries(renderer_lib PUBLIC OpenMP::OpenMP_CXX)

# ── Main Renderer Executable ─────────────────────────────────────────
add_executable(renderer src/main.cpp)
target_link_libraries(renderer PRIVATE renderer_lib)

# ── Benchmark Executable ─────────────────────────────────────────────
add_executable(benchmark src/benchmark.cpp)
target_link_libraries(benchmark PRIVATE renderer_lib)

# Link MPI if available
if(MPI_CXX_FOUND)
    target_include_directories(renderer PRIVATE ${MPI_CXX_INCLUDE_DIRS})
    target_link_libraries(renderer PRIVATE ${MPI_CXX_LIBRARIES})
endif()

# Math library for Linux
if(UNIX)
    target_link_libraries(renderer_lib PUBLIC m)
endif()

# Installation
install(TARGETS renderer benchmark DESTINATION bin)

# Print configuration summary
message(STATUS "")
message(STATUS "=== Hybrid Ray Tracer Configuration ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CXX flags (Release): ${CMAKE_CXX_FLAGS_RELEASE}")
message(STATUS "OpenMP: ${OpenMP_CXX_FOUND}")
message(STATUS "CUDA: ${CMAKE_CUDA_COMPILER}")
message(STATUS "MPI: ${MPI_CXX_FOUND}")
message(STATUS "Profiling: ${ENABLE_PROFILING}")
message(STATUS "Coverage: ${ENABLE_COVERAGE}")
message(STATUS "Targets: renderer, benchmark")
message(STATUS "========================================")
