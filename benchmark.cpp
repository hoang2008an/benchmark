#include <benchmark/benchmark.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#include <omp.h>
#include <cstring>

void matmul(const float *A, const float *B, float *C, int N)
{
    std::memset(C, 0, sizeof(float) * N * N);

    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)                                          
        {
            for (int k = 0; k < N; ++k)
            {
                C[i * N + j] += A[i * N + k] * B[k * N + j];
            }
        }
    }
}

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

static void BM_MatrixMultiplication(benchmark::State& state) {
    const int N = state.range(0);
    const int M = N;
    const int K = N;

    // Allocate matrices
    float* A = new float[M * K];
    float* B = new float[K * N];
    float* C = new float[M * N];

    // Initialize matrices
    init_rand(A, M, K);
    init_rand(B, K, N);
    init_const(C, 0.0f, M, N);

    // Benchmark loop
    for (auto _ : state) {
        matmul(A, B, C, N);
    }

    // 2 * N^3 FLOPs per multiply; report in GFLOPS (Giga-FLOPS/sec)
    double flops_per_iter = 2.0 * N * N * N;
    state.counters["GFLOPS"] = benchmark::Counter(
        flops_per_iter / 1e9,
        benchmark::Counter::kIsIterationInvariant | benchmark::Counter::kIsRate
    );

    state.SetComplexityN(N);

    // Cleanup
    delete[] A;
    delete[] B;
    delete[] C;
}

BENCHMARK(BM_MatrixMultiplication)
    ->RangeMultiplier(BENCHMARK_MULTIPLIER)->Range(BENCHMARK_MIN_SIZE, BENCHMARK_MAX_SIZE)
    ->Unit(benchmark::kMillisecond)
    ->Complexity();

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    return 0;
}
    