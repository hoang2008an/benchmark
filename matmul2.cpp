#include <bits/stdc++.h>
#include <immintrin.h>
void packA(const float *A, float *packed_A, int kc, int i1, int mc, int K,
           int k1) {
  // pack and block A
  for (int j = i1; j < i1 + mc; j += 6) {
    int mr = std::min(6, i1 + mc - j);
    for (int p = k1; p < k1 + kc; p++) {
      for (int i = 0; i < mr; i++) {
        *packed_A++ = A[(j + i) * K + p];
      }
      for (int i = mr; i < 6; i++) {
        *packed_A++ = 0;
      }
    }
  }
}
void packB(const float *B, float *packed_B, int kc, int j1, int nc, int N,
           int k1) {
  // pack and block B
  for (int j = j1; j < j1 + nc; j += 16) {
    int nr = std::min(16, j1 + nc - j);
    for (int p = k1; p < k1 + kc; p++) {
      for (int i = 0; i < nr; i++) {
        *packed_B++ = B[(j + i) + p * N];
      }
      for (int i = nr; i < 16; i++) {
        *packed_B++ = 0;
      }
    }
  }
}
// void packA(float *packed_A, const float *A, int i1, int mc, int k1, int kc) {
//   for (int p = 0; p < kc; p++)
// }
// input: 6*k_c float lien tiep tren packed_A, kc*16 float lien tiep tren
// packed_b tinh ra 96 so
void kernel_6x16(float *packed_A, float *packed_B, float *C, int kc, int c_i,
                 int c_j, int M, int N) {
  float D[96] = {};
  for (int i = 0; i < kc; i++) {
    for (int j = 0; j < 6; j++) {
      for (int k = 0; k < 16; k++) {
        D[16 * j + k] = *packed_A * (*packed_B++) + D[16 * j + k];
      }
      packed_B -= 16;
      packed_A += 1;
    }
    packed_B += 16;
  }
  for (int i = 0; i < 6 && c_i + i < M; ++i) {
    for (int j = 0; j < 16 && c_j + j < N; ++j) {
      C[(c_i + i) * N + (c_j + j)] += D[i * 16 + j];
    }
  }
}

void fast_kernel_6x16(float *packed_A, float *packed_B, float *C, int kc,
                      int c_i, int c_j, int M, int N) {
  __m256 D00 = _mm256_setzero_ps();
  __m256 D01 = _mm256_setzero_ps();
  __m256 D10 = _mm256_setzero_ps();
  __m256 D11 = _mm256_setzero_ps();
  __m256 D20 = _mm256_setzero_ps();
  __m256 D21 = _mm256_setzero_ps();
  __m256 D30 = _mm256_setzero_ps();
  __m256 D31 = _mm256_setzero_ps();
  __m256 D40 = _mm256_setzero_ps();
  __m256 D41 = _mm256_setzero_ps();
  __m256 D50 = _mm256_setzero_ps();
  __m256 D51 = _mm256_setzero_ps();
  __m256 B0 = _mm256_setzero_ps();
  __m256 B1 = _mm256_setzero_ps();
  __m256 A0 = _mm256_setzero_ps();
  for (int i = 0; i < kc; i++) {
    B0 = _mm256_loadu_ps(packed_B);
    B1 = _mm256_loadu_ps(packed_B + 8);

    A0 = _mm256_broadcast_ss(packed_A++);
    D00 = _mm256_fmadd_ps(A0, B0, D00);
    D01 = _mm256_fmadd_ps(A0, B1, D01);
    A0 = _mm256_broadcast_ss(packed_A++);
    D10 = _mm256_fmadd_ps(A0, B0, D10);
    D11 = _mm256_fmadd_ps(A0, B1, D11);
    A0 = _mm256_broadcast_ss(packed_A++);
    D20 = _mm256_fmadd_ps(A0, B0, D20);
    D21 = _mm256_fmadd_ps(A0, B1, D21);
    A0 = _mm256_broadcast_ss(packed_A++);
    D30 = _mm256_fmadd_ps(A0, B0, D30);
    D31 = _mm256_fmadd_ps(A0, B1, D31);
    A0 = _mm256_broadcast_ss(packed_A++);
    D40 = _mm256_fmadd_ps(A0, B0, D40);
    D41 = _mm256_fmadd_ps(A0, B1, D41);
    A0 = _mm256_broadcast_ss(packed_A++);
    D50 = _mm256_fmadd_ps(A0, B0, D50);
    D51 = _mm256_fmadd_ps(A0, B1, D51);
    packed_B += 16;
  }
  float D[96];
  _mm256_storeu_ps(D, D00);
  _mm256_storeu_ps(D + 8, D01);
  _mm256_storeu_ps(D + 16, D10);
  _mm256_storeu_ps(D + 24, D11);
  _mm256_storeu_ps(D + 32, D20);
  _mm256_storeu_ps(D + 40, D21);
  _mm256_storeu_ps(D + 48, D30);
  _mm256_storeu_ps(D + 56, D31);
  _mm256_storeu_ps(D + 64, D40);
  _mm256_storeu_ps(D + 72, D41);
  _mm256_storeu_ps(D + 80, D50);
  _mm256_storeu_ps(D + 88, D51);
  for (int i = 0; i < 6 && c_i + i < M; ++i) {
    for (int j = 0; j < 16 && c_j + j < N; ++j) {
      C[(c_i + i) * N + (c_j + j)] += D[i * 16 + j];
    }
  }
}

void matmul21(const float *A, const float *B, float *C, int M, int K, int N) {
  const int MC = 720;
  const int KC = 256;
  const int NC = 128;

  // A M*K B K*N C M*N
  int max_mr = ((MC + 5) / 6) * 6;
  int max_nr = ((NC + 15) / 16) * 16;
  float *packed_A = new float[max_mr * KC];
  float *packed_B = new float[max_nr * KC];
  for (int k1 = 0; k1 < K; k1 += KC) {
    int kc = std::min(KC, K - k1);
    for (int i1 = 0; i1 < M; i1 += MC) {
      int mc = std::min(MC, M - i1);
      packA(A, packed_A, kc, i1, mc, K, k1);
      for (int j1 = 0; j1 < N; j1 += NC) {
        int nc = std::min(NC, N - j1);
        packB(B, packed_B, kc, j1, nc, N, k1);
        for (int i = 0; i < mc; i += 6) {
          for (int j = 0; j < nc; j += 16) {
            fast_kernel_6x16(packed_A + i * kc, packed_B + j * kc, C, kc,
                             i1 + i, j1 + j, M, N);
          }
        }
      }
    }
  }
  delete[] packed_A;
  delete[] packed_B;
}