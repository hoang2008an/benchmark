#include <bits/stdc++.h>
void matmul11(const float *A, float *B, float *C, int N) {
  int s = std::min(128, N);
  int l1 = s, l2 = s, l3 = N;
  for (int il = 0; il < N; il += l1)
    for (int kl = 0; kl < N; kl += l2)
      for (int jl = 0; jl < N; jl += l3)
        for (int i = il; i < il + l1; i++)
          for (int k = kl; k < kl + l2; k++)
            for (int j = jl; j < jl + l3; j++)
              C[i * N + j] += A[i * N + k] * B[k * N + j];
}
void matmul12(const float *A, float *B, float *C, int N) {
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
}
void matmul13(const float *A, float *B, float *C, int N) {
  int s = std::min(128, N);
  int l1 = s, l2 = s, l3 = N;

  int il_N = 0;
  for (int il = 0; il < N; il += l1) {
    int i_end = std::min(il + l1, N);
    int kl_N = 0;
    int s2_kl = il_N;
    int next_il_N = il_N;
    for (int kl = 0; kl < N; kl += l2) {
      int k_end = std::min(kl + l2, N);
      int k_len = k_end - kl;
      int s1_jl = il_N;
      int s3_jl = kl_N;
      int next_kl_N = kl_N;
      for (int jl = 0; jl < N; jl += l3) {
        int j_end = std::min(jl + l3, N);
        int j_len = j_end - jl;
        int s1 = s1_jl;
        int s2 = s2_kl;
        int s3 = s3_jl;
        int s3_k_end = s3_jl;
        for (int i = il; i < i_end; i++) {
          for (int k = kl; k < k_end; k++) {
            for (int j = jl; j < j_end; j++) {
              C[s1] += A[s2] * B[s3];
              s1 += 1;
              s3 += 1;
            }
            s1 -= j_len;
            s2 += 1;
            s3 += N - j_len;
          }
          s3_k_end = s3;
          s1 += N;
          s2 += N - k_len;
          s3 = s3_jl;
        }
        if (jl == 0) {
          next_il_N = s1;
          next_kl_N = s3_k_end;
        }
        s1_jl += j_len;
        s3_jl += j_len;
      }
      s2_kl += k_len;
      kl_N = next_kl_N;
    }
    il_N = next_il_N;
  }
}

void matmul14(const float *A, float *B, float *C, int N) {

  for (int i = 0; i < N; i++) {
    for (int k = 0; k < N; k++) {
      for (int j = 0; j < N; j++) {
        C[i * N + j] += A[i * N + k] * B[k * N + j];
      }
    }
  }
}