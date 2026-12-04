#include <benchmark/benchmark.h>
#include <fstream>
#include <iostream>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <sstream>
#include <string>

namespace py = pybind11;

// Utility functions
void init_rand(float *mat, const int M, const int N) {
  for (int i = 0; i < M * N; i++) {
    mat[i] = rand() / (float)RAND_MAX;
  }
}

static void BM_NumpyMatMul(benchmark::State &state) {
  int SIZE = state.range(0);
  static py::scoped_interpreter guard{};
  static py::module np = py::module::import("numpy");
  static py::object matmul = np.attr("matmul");

  float *A = new float[SIZE * SIZE];
  float *B = new float[SIZE * SIZE];

  init_rand(A, SIZE, SIZE);
  init_rand(B, SIZE, SIZE);

  py::array_t<float> A_np({SIZE, SIZE}, A);
  py::array_t<float> B_np({SIZE, SIZE}, B);

  for (auto _ : state) {
    py::object C_np = matmul(A_np, B_np);
    benchmark::ClobberMemory();
  }

  double flops = 2.0 * SIZE * SIZE * SIZE;
  state.counters["GFLOPS"] = benchmark::Counter(
      flops / 1e9,
      benchmark::Counter::kIsIterationInvariant | benchmark::Counter::kIsRate);

  state.SetComplexityN(SIZE);

  delete[] A;
  delete[] B;
}

BENCHMARK(BM_NumpyMatMul)
    ->RangeMultiplier(BENCHMARK_MULTIPLIER)
    ->Range(BENCHMARK_MIN_SIZE, BENCHMARK_MAX_SIZE)
    ->Unit(benchmark::kMillisecond)
    ->Complexity();

int main(int argc, char **argv) {
#ifdef _WIN32
  _putenv_s("OPENBLAS_NUM_THREADS", "1");
  _putenv_s("OMP_NUM_THREADS", "1");
  _putenv_s("MKL_NUM_THREADS", "1");
  _putenv_s("NUMEXPR_NUM_THREADS", "1");
#else
  setenv("OPENBLAS_NUM_THREADS", "1", 1);
  setenv("OMP_NUM_THREADS", "1", 1);
  setenv("MKL_NUM_THREADS", "1", 1);
  setenv("NUMEXPR_NUM_THREADS", "1", 1);
#endif

  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
  return 0;
}