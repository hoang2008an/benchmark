cmake_minimum_required(VERSION 3.10)
project(matrix_benchmark)

set(-DCMAKE_EXPORT_COMPILE_COMMANDS 1)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Benchmark range configuration
set(BENCHMARK_MIN_SIZE 64 CACHE STRING "Minimum matrix size for benchmarks")
set(BENCHMARK_MAX_SIZE 2048 CACHE STRING "Maximum matrix size for benchmarks")
set(BENCHMARK_MULTIPLIER 2 CACHE STRING "Range multiplier for benchmarks")

# Add compile definitions for benchmark ranges
add_compile_definitions(
    BENCHMARK_MIN_SIZE=${BENCHMARK_MIN_SIZE}
    BENCHMARK_MAX_SIZE=${BENCHMARK_MAX_SIZE}
    BENCHMARK_MULTIPLIER=${BENCHMARK_MULTIPLIER}
)

# Enable AVX2
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}  -mavx2 -mfma -Wall -O3 -march=native")    # For AVX2 + FMA
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp -mno-avx512f -mavx2 -mfma -O3")
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native     -mavx2 -mfma -mtune=native -flto -ffast-math -funroll-loops     -ftree-vectorize -finline-functions")

# Find Python
find_package(Python3 COMPONENTS Interpreter Development NumPy REQUIRED)
# Add pybind11 from local installation
set(PYBIND11_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pybind11)
add_subdirectory(${PYBIND11_ROOT})

# Find pre-built benchmark
set(BENCHMARK_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/benchmark)
set(BENCHMARK_INCLUDE_DIR ${BENCHMARK_ROOT}/include)
set(BENCHMARK_LIBRARY ${BENCHMARK_ROOT}/build/src/libbenchmark.a)

# Add benchmark include directory
include_directories(${BENCHMARK_INCLUDE_DIR})

# Add the benchmark executables
add_executable(benchmark_mycode benchmark.cpp)
target_link_libraries(benchmark_mycode ${BENCHMARK_LIBRARY} pthread)

add_executable(benchmark_numpy benchmark_numpy.cpp)
target_link_libraries(benchmark_numpy
    ${BENCHMARK_LIBRARY}
    pybind11::embed
    pthread
)

add_executable(benchmark_full matmul1.cpp include/matmul1.h benchmark_full.cpp
    include/matmul2.h
    matmul2.cpp
    )
target_link_libraries(benchmark_full
    ${BENCHMARK_LIBRARY}
    pybind11::embed
    pthread
)


add_executable(check_matmul matmul2.cpp include/matmul2.h matmul1.cpp include/matmul1.h check_matmul.cpp)
target_link_libraries(check_matmul pybind11::embed pthread)