// Đo peak FLOPS single-core (FP32 + FP64) bằng AVX2/FMA, Linux/WSL.
// g++ -O2 -mavx2 -mfma peak_flops_linux.cpp -o peak_flops && ./peak_flops
#include <chrono>
#include <cstdio>
#include <immintrin.h>
#include <sched.h>
#include <unistd.h>

#define N_ACC 12 // >= latency(FMA) * số port FMA (4-5 cycle * 2) để che latency

#define FMA_ALL(T, fma, a, b)                                                  \
  x0 = fma(x0, a, b);                                                          \
  x1 = fma(x1, a, b);                                                          \
  x2 = fma(x2, a, b);                                                          \
  x3 = fma(x3, a, b);                                                          \
  x4 = fma(x4, a, b);                                                          \
  x5 = fma(x5, a, b);                                                          \
  x6 = fma(x6, a, b);                                                          \
  x7 = fma(x7, a, b);                                                          \
  x8 = fma(x8, a, b);                                                          \
  x9 = fma(x9, a, b);                                                          \
  x10 = fma(x10, a, b);                                                        \
  x11 = fma(x11, a, b);

static float kernel_f32(long long iters) {
  const __m256 a = _mm256_set1_ps(0.9999999f), b = _mm256_set1_ps(1e-7f);
  __m256 x0 = _mm256_set1_ps(1.f), x1 = _mm256_set1_ps(2.f),
         x2 = _mm256_set1_ps(3.f), x3 = _mm256_set1_ps(4.f),
         x4 = _mm256_set1_ps(5.f), x5 = _mm256_set1_ps(6.f),
         x6 = _mm256_set1_ps(7.f), x7 = _mm256_set1_ps(8.f),
         x8 = _mm256_set1_ps(9.f), x9 = _mm256_set1_ps(10.f),
         x10 = _mm256_set1_ps(11.f), x11 = _mm256_set1_ps(12.f);
  for (long long i = 0; i < iters; ++i) {
    FMA_ALL(__m256, _mm256_fmadd_ps, a, b)
  }
  __m256 s = _mm256_add_ps(
      _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3)),
      _mm256_add_ps(_mm256_add_ps(x4, x5), _mm256_add_ps(x6, x7)));
  s = _mm256_add_ps(
      s, _mm256_add_ps(_mm256_add_ps(x8, x9), _mm256_add_ps(x10, x11)));
  float out[8];
  _mm256_storeu_ps(out, s);
  return out[0] + out[7];
}

static double kernel_f64(long long iters) {
  const __m256d a = _mm256_set1_pd(0.9999999), b = _mm256_set1_pd(1e-7);
  __m256d x0 = _mm256_set1_pd(1), x1 = _mm256_set1_pd(2),
          x2 = _mm256_set1_pd(3), x3 = _mm256_set1_pd(4),
          x4 = _mm256_set1_pd(5), x5 = _mm256_set1_pd(6),
          x6 = _mm256_set1_pd(7), x7 = _mm256_set1_pd(8),
          x8 = _mm256_set1_pd(9), x9 = _mm256_set1_pd(10),
          x10 = _mm256_set1_pd(11), x11 = _mm256_set1_pd(12);
  for (long long i = 0; i < iters; ++i) {
    FMA_ALL(__m256d, _mm256_fmadd_pd, a, b)
  }
  __m256d s = _mm256_add_pd(
      _mm256_add_pd(_mm256_add_pd(x0, x1), _mm256_add_pd(x2, x3)),
      _mm256_add_pd(_mm256_add_pd(x4, x5), _mm256_add_pd(x6, x7)));
  s = _mm256_add_pd(
      s, _mm256_add_pd(_mm256_add_pd(x8, x9), _mm256_add_pd(x10, x11)));
  double out[4];
  _mm256_storeu_pd(out, s);
  return out[0] + out[3];
}

template <class F>
static double bench(F kernel, double flops_per_iter, const char *name) {
  using clk = std::chrono::steady_clock;
  long long iters = 1000000;
  volatile double sink = 0;

  // Hiệu chỉnh: tăng iters tới khi 1 lần chạy ~1s
  for (;;) {
    auto t0 = clk::now();
    sink = kernel(iters);
    double dt = std::chrono::duration<double>(clk::now() - t0).count();
    if (dt > 0.5) {
      iters = (long long)(iters * (1.0 / dt));
      break;
    }
    iters *= 4;
  }
  double best = 0;
  for (int r = 0; r < 5; ++r) {
    auto t0 = clk::now();
    sink = kernel(iters);
    double dt = std::chrono::duration<double>(clk::now() - t0).count();
    double gflops = flops_per_iter * iters / dt / 1e9;
    if (gflops > best)
      best = gflops;
  }
  printf("%-6s peak: %8.2f GFLOPS  (sink=%g)\n", name, best, (double)sink);
  return best;
}

int main() {
  // Ghim vào core đang chạy
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(sched_getcpu(), &set);
  sched_setaffinity(0, sizeof(set), &set);

  printf("Single-core AVX2/FMA benchmark (%d chuoi FMA doc lap)\n", N_ACC);
  double f32 = bench(kernel_f32, N_ACC * 8 * 2.0, "FP32");
  double f64 = bench(kernel_f64, N_ACC * 4 * 2.0, "FP64");

  // Với 2 port FMA/cycle: GFLOPS FP32 = freq_GHz * 2 * 16 -> freq hiệu dụng:
  printf("Tan so hieu dung uoc tinh (gia su 2 FMA/cycle): ~%.2f GHz\n",
         f32 / 32.0);
  (void)f64;
  return 0;
}