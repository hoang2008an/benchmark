#include <benchmark/benchmark.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#include <omp.h>
#include <cstring>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

// Utility functions
void init_rand(float* mat, const int M, const int N) {
    for (int i = 0; i < M * N; i++) {
        mat[i] = rand() / (float)RAND_MAX;
    }
}

void init_const(float* mat, const float value, const int M, const int N) {
    for (int i = 0; i < M * N; i++) {
        mat[i] = value;
    }
}

void matmul(const float *A, float *B, float *C, int N)
{
    std::memset(C, 0, sizeof(float) * N * N);
    for(int i=0;i<N;++i)for(int j=0;j<i;++j){
        float t=B[j*N+i];
        B[j*N+i]=B[i*N+j];
        B[i*N+j]=t;
    }
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            for (int k = 0; k < N; ++k)
            {
                C[i * N + j] += A[i * N + k] * B[j * N + k];
            }
        }
    }
}

static void BM_MatrixMultiplication(benchmark::State& state) {
    const int SIZE = state.range(0);

    // Allocate matrices
    float* A = new float[SIZE * SIZE];
    float* B = new float[SIZE * SIZE];
    float* C = new float[SIZE * SIZE];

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
        benchmark::Counter::kIsIterationInvariant | benchmark::Counter::kIsRate
    );

    state.SetComplexityN(SIZE);

    // Cleanup
    delete[] A;
    delete[] B;
    delete[] C;
}

static void BM_NumpyMatMul(benchmark::State &state)
{
    int SIZE = state.range(0);

    static py::scoped_interpreter guard{};
    static py::module np = py::module::import("numpy");
    static py::object matmul = np.attr("matmul");
    
    float* A = new float[SIZE * SIZE];
    float* B = new float[SIZE * SIZE];

    init_rand(A, SIZE, SIZE);
    init_rand(B, SIZE, SIZE);

    py::array_t<float> A_np({SIZE, SIZE}, A);
    py::array_t<float> B_np({SIZE, SIZE}, B);

    for (auto _ : state)
    {
        py::object C_np = matmul(A_np, B_np);
        benchmark::ClobberMemory();
    }

    double flops = 2.0 * SIZE * SIZE * SIZE;
    state.counters["GFLOPS"] = benchmark::Counter(
        flops / 1e9,
        benchmark::Counter::kIsIterationInvariant | benchmark::Counter::kIsRate
    );

    state.SetComplexityN(SIZE);

    delete[] A;
    delete[] B;
}

BENCHMARK(BM_MatrixMultiplication)
    ->RangeMultiplier(BENCHMARK_MULTIPLIER)->Range(BENCHMARK_MIN_SIZE, BENCHMARK_MAX_SIZE)
    ->Unit(benchmark::kMillisecond)
    ->Complexity();

BENCHMARK(BM_NumpyMatMul)
    ->RangeMultiplier(BENCHMARK_MULTIPLIER)->Range(BENCHMARK_MIN_SIZE, BENCHMARK_MAX_SIZE)
    ->Unit(benchmark::kMillisecond)
    ->Complexity();

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    return 0;
}
    