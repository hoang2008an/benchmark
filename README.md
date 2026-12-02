# Matrix Multiplication Benchmark Suite

This project benchmarks matrix multiplication performance using both custom C++ implementations and NumPy (Python). It leverages [Google Benchmark](https://github.com/google/benchmark) and [pybind11](https://github.com/pybind/pybind11) for high-performance and cross-language benchmarking.

## Contents

- `benchmark.cpp`: C++ matrix multiplication benchmark using AVX2 and OpenMP.
- `benchmark_numpy.cpp`: C++ benchmark calling NumPy's `matmul` via pybind11.
- `benchmark_full.cpp`: Combined C++ and NumPy benchmark suite.
- `benchmark_numpy.py`: Pure Python benchmark using NumPy and google-benchmark.
- `benchmark.sh`: Automated script to build and run benchmark_full with configurable parameters.
- `setup.sh`: Script to set up dependencies (Google Benchmark, pybind11, Python packages).
- `requirements.txt`: Python dependencies.
- `third_party/`: Contains downloaded dependencies.

## Setup

Run the setup script to install all dependencies:

```bash
cd benchmark
bash setup.sh
```

This will:

- Download and build Google Benchmark and pybind11 in `third_party/`.
- Install Python packages from `requirements.txt`.

## Building C++ Benchmarks

### Basic Build

Use CMake to build the C++ benchmarks:

```bash
cd benchmark
mkdir -p build
cd build
cmake ..
make
```

### Dynamic Range Configuration

You can configure benchmark matrix size ranges at build time using CMake variables:

```bash
cd benchmark
mkdir -p build
cd build

# Configure with custom range
cmake .. \
  -DBENCHMARK_MIN_SIZE=128 \
  -DBENCHMARK_MAX_SIZE=4096 \
  -DBENCHMARK_MULTIPLIER=4

make
```

**CMake Variables:**

- `BENCHMARK_MIN_SIZE`: Minimum matrix size (default: 64)
- `BENCHMARK_MAX_SIZE`: Maximum matrix size (default: 2048)
- `BENCHMARK_MULTIPLIER`: Range multiplier (default: 2)

This will generate:

- `benchmark_mycode` (custom C++ implementation)
- `benchmark_numpy` (NumPy via pybind11)
- `benchmark_full` (combined benchmark suite)

## Running Benchmarks

### Using benchmark.sh (Recommended)

The easiest way to run benchmarks is using the provided script:

```bash
cd benchmark

# Run with default settings (64-2048, multiplier=2)
./benchmark.sh

# Run with custom range
./benchmark.sh 128 4096 4

# Run with custom range and benchmark options
./benchmark.sh 256 1024 2 --benchmark_min_time=1s --benchmark_format=json
```

**Script Usage:**

```bash
./benchmark.sh [MIN_SIZE] [MAX_SIZE] [MULTIPLIER] [BENCHMARK_OPTIONS]
```

The script will automatically:

1. Configure CMake with the specified range
2. Build benchmark_full
3. List available tests
4. Run the benchmark with optional parameters

### Manual C++ Benchmarks

Alternatively, run the executables manually from the `build` directory:

```bash
./benchmark_mycode
./benchmark_numpy
./benchmark_full
```

Results will show GFLOPS and timing for various matrix sizes.

### Python Benchmark

Run the Python benchmark:

```bash
python3 benchmark_numpy.py
```

This will benchmark NumPy's matrix multiplication and report performance metrics.

## Example Usage

```bash
# Quick test with small matrices
./benchmark.sh 64 256 2 --benchmark_min_time=0.1s

# Comprehensive benchmark
./benchmark.sh 128 2048 2 --benchmark_min_time=2s

# Large matrix performance test
./benchmark.sh 512 4096 4 --benchmark_format=json > results.json
```

## Notes

- AVX2 and OpenMP optimizations are enabled in C++ for maximum performance.
- Ensure your CPU supports AVX2 instructions.
- For fair comparison, you may set `OMP_NUM_THREADS=1` in your environment.
- The benchmark range is now configurable at build time for flexible testing.
- Use benchmark.sh for automated builds with different configurations.

## References

- [Google Benchmark](https://github.com/google/benchmark)
- [pybind11](https://github.com/pybind/pybind11)
- [NumPy](https://numpy.org/)
