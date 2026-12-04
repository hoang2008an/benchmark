#include <assert.h>
#include <benchmark/benchmark.h>
#include <cstring>
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <stdio.h>
#include <stdlib.h>
namespace py = pybind11;

// Utility functions
void init_rand(float *mat, const int M, const int N) {
  for (int i = 0; i < M * N; i++) {
    mat[i] = rand() / (float)RAND_MAX;
  }
}

void init_const(float *mat, const float value, const int M, const int N) {
  for (int i = 0; i < M * N; i++) {
    mat[i] = value;
  }
}

void matmul(const float *A, float *B, float *C, int N) {
  std::memset(C, 0, sizeof(float) * N * N);
  // float* D=new float[N*N];
  // for(int i=0;i<N;i++){
  //     for(int j=0;j<N;j++){
  //         D[j*N+i]=B[i*N+j];
  //     }
  // }
  // for (int i = 0; i < N; ++i) {
  //   for (int j = 0; j < i; ++j) {
  //     std::swap(B[i * N + j], B[j * N + i]);
  //   }
  // }
  // int L_i = 4;
  // int L_j = 16;
  // #pragma omp parallel for
  //   for (int il = 0; il < N; il += L_i) {
  //     for (int jl = 0; jl < N; jl += L_j) {
  //       for (int i = il; i < il + L_i; ++i) {
  //         for (int j = jl; j < jl + L_j; ++j) {
  //           for (int k = 0; k < N; ++k) {
  //             C[i * N + j] += A[i * N + k] * B[j * N + k];
  //           }
  //         }
  //       }
  //     }
  //   }
  // int s = std::min(128, N);
  // int l1 = s, l2 = s, l3 = N;

  // #pragma omp parallel for
  // for (int il = 0; il < N; il += l1)
  //   for (int kl = 0; kl < N; kl += l2)
  //     for (int jl = 0; jl < N; jl += l3)
  //       for (int i = il; i < il + l1; i++)
  //         for (int k = kl; k < kl + l2; k++)
  //           for (int j = jl; j < jl + l3; j++)
  //             C[i * N + j] += A[i * N + k] * B[k * N + j];
  int s1 = 0, s2 = 0, s3 = 0;
  for (int i = 0; i < N; i++) {
    for (int k = 0; k < N; k++) {
      for (int j = 0; j < N; j++) {
        // C[i * N + j] += A[i * N + k] * B[k * N + j];
        C[s1] += A[s2] * B[s3];
        s1 += 1;
        s3 += 1;
      }
      s1 -= N;
      s2 += 1;
    }
    s1 += N;
    s3 -= (N * N);
  }
  // delete[] D;
}

static void BM_MatrixMultiplication(benchmark::State &state) {
  const int SIZE = state.range(0);

  // Allocate matrices
  float *A = new float[SIZE * SIZE];
  float *B = new float[SIZE * SIZE];
  float *C = new float[SIZE * SIZE];

  // Initialize matrices
  init_rand(A, SIZE, SIZE);
  init_rand(B, SIZE, SIZE);
  init_const(C, 0.0f, SIZE, SIZE);

  // Benchmark loop
  for (auto _ : state) {
    matmul(A, B, C, SIZE);
  }

  // 2 * N^3 FLOPs per multiply; report in GFLOPS (Giga-FLOPS/sec)
  double flops_per_iter = 2.0 * SIZE * SIZE * SIZE;
  state.counters["GFLOPS"] = benchmark::Counter(
      flops_per_iter / 1e9,
      benchmark::Counter::kIsIterationInvariant | benchmark::Counter::kIsRate);

  state.SetComplexityN(SIZE);

  // Cleanup
  delete[] A;
  delete[] B;
  delete[] C;
}

static void BM_NumpyMatMul(benchmark::State &state) {
  int SIZE = state.range(0);

  static py::scoped_interpreter guard{};
  static bool once = [] {
    py::exec(R"(
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
)");
    return true;
  }();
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

BENCHMARK(BM_MatrixMultiplication)
    ->RangeMultiplier(BENCHMARK_MULTIPLIER)
    ->Range(BENCHMARK_MIN_SIZE, BENCHMARK_MAX_SIZE)
    ->Unit(benchmark::kMillisecond)
    ->Complexity();

BENCHMARK(BM_NumpyMatMul)
    ->RangeMultiplier(BENCHMARK_MULTIPLIER)
    ->Range(BENCHMARK_MIN_SIZE, BENCHMARK_MAX_SIZE)
    ->Unit(benchmark::kMillisecond)
    ->Complexity();

int main(int argc, char **argv) {
  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
  return 0;
}
