#include "include/matmul1.h"
#include "include/matmul2.h"
#include <pybind11/embed.h>
#include <pybind11/numpy.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace py = pybind11;

// C = A(MxK) * B(KxN), row-major, float32. C da duoc to NaN truoc khi goi.

int main(int argc, char **argv) {
  int M = argc > 1 ? std::atoi(argv[1]) : 512;
  int K = argc > 2 ? std::atoi(argv[2]) : 512;
  int N = argc > 3 ? std::atoi(argv[3]) : 512;

  py::scoped_interpreter guard{};
  using arr = py::array_t<float, py::array::c_style | py::array::forcecast>;

  // Sinh du lieu + tao C (NaN) bang numpy, khong can vong for
  py::dict g;
  g["M"] = M;
  g["K"] = K;
  g["N"] = N;
  py::exec(R"(
import numpy as np
rng = np.random.default_rng(0)
A = rng.standard_normal((M, K)).astype(np.float32)
B = rng.standard_normal((K, N)).astype(np.float32)
C = np.zeros((M, N), dtype=np.float32)
)",
           g);

  arr A = g["A"].cast<arr>(), B = g["B"].cast<arr>(), C = g["C"].cast<arr>();

  auto t0 = std::chrono::steady_clock::now();

  matmul21(A.data(), B.mutable_data(), C.mutable_data(), M, K, N);
  double dt =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();

  // So sanh: chuan = numpy float64; sai so chuan hoa theo |A|@|B|
  g["tol"] = 1.1920929e-07 * (K > 16 ? K : 16);
  py::exec(R"(
ref   = A.astype(np.float64) @ B.astype(np.float64)
scale = np.abs(A.astype(np.float64)) @ np.abs(B.astype(np.float64))
err   = float(np.max(np.abs(C.astype(np.float64) - ref) / np.maximum(scale, 1e-300)))
base  = float(np.max(np.abs((A @ B).astype(np.float64) - ref) / np.maximum(scale, 1e-300)))
ok    = bool(err <= tol)   # NaN (chua ghi C) -> False
)",
           g);

  double err = g["err"].cast<double>(), base = g["base"].cast<double>(),
         tol = g["tol"].cast<double>();
  bool ok = g["ok"].cast<bool>();

  std::printf("M=%d K=%d N=%d\n", M, K, N);
  std::printf("err=%.3e  (numpy float32: %.3e, tol: %.3e)\n", err, base, tol);
  std::printf("time=%.3f ms  %.2f GFLOPS\n", dt * 1e3,
              2.0 * M * K * N / dt / 1e9);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}