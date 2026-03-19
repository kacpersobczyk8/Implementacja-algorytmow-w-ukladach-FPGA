#include <sycl/sycl.hpp>
#include <sycl/ext/intel/fpga_extensions.hpp>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>

#include "pipe_wrapper.hpp"
#include "gemm8x8/exposed_funcs.hpp"
#include "gemv8x8/exposed_funcs.hpp"

using APipe = pipe_wrapper<class APipe_class, sycl::float4, 256>;
using BPipe = pipe_wrapper<class BPipe_class, sycl::float4, 256>;
using CPipe = pipe_wrapper<class CPipe_class, sycl::float4, 256>;
using YPipe = pipe_wrapper<class YPipe_class, float,       256>;

static void cpu_ref_8x8(const float *A, const float *B, const float *x, float *y) {
  float C[64];
  for (int i = 0; i < 8; i++) {
    for (int j = 0; j < 8; j++) {
      float acc = 0.0f;
      for (int k = 0; k < 8; k++) acc += A[i * 8 + k] * B[k * 8 + j];
      C[i * 8 + j] = acc;
    }
  }
  for (int i = 0; i < 8; i++) {
    float acc = 0.0f;
    for (int j = 0; j < 8; j++) acc += C[i * 8 + j] * x[j];
    y[i] = acc;
  }
}

int main(int argc, char **argv) {
  int N = 8; 
  if (argc >= 2) N = std::atoi(argv[1]);

  if (!(N == 4 || N == 6 || N == 8)) {
    std::printf("Użycie: %s [4|6|8]\n", argv[0]);
    return 1;
  }

  sycl::queue q(sycl::ext::intel::fpga_emulator_selector_v);

  float A[64] = {}, B[64] = {}, x[8] = {};
  float y_hw[8] = {}, y_cpu[8] = {};

  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int idx = i * 8 + j;
      A[idx] = float(((idx % 7) + 1));
      B[idx] = float((((idx + 3) % 5) + 1));
    }
  }
  for (int i = 0; i < N; i++) x[i] = float(i + 1);

  float *dA = sycl::malloc_shared<float>(64, q);
  float *dB = sycl::malloc_shared<float>(64, q);
  float *dx = sycl::malloc_shared<float>(8,  q);
  float *dy = sycl::malloc_shared<float>(8,  q);

  if (!dA || !dB || !dx || !dy) {
    std::printf("USM allocation failed\n");
    return 1;
  }

  for (int i = 0; i < 64; i++) { dA[i] = A[i]; dB[i] = B[i]; }
  for (int i = 0; i < 8;  i++) { dx[i] = x[i]; dy[i] = 0.0f; }

  gemm8x8::aload<APipe>(q, dA);
  gemm8x8::bload<BPipe>(q, dB);
  gemm8x8::gemm_to_pipe<CPipe, APipe, BPipe>(q);

  gemv8x8::gemv_from_pipe<YPipe, CPipe>(q, dx);
  gemv8x8::ystore<YPipe>(q, dy);

  q.wait();

  for (int i = 0; i < 8; i++) y_hw[i] = dy[i];

  cpu_ref_8x8(A, B, x, y_cpu);

  float max_err = 0.0f;
  std::printf("Rozmiar: %dx%d (padding do 8x8)\n", N, N);
  for (int i = 0; i < N; i++) {
    max_err = std::max(max_err, std::fabs(y_hw[i] - y_cpu[i]));
    std::printf("y[%d] = %f (hw) vs %f (cpu)\n", i, y_hw[i], y_cpu[i]);
  }
  std::printf("max_err = %f\n", max_err);

  sycl::free(dA, q); sycl::free(dB, q); sycl::free(dx, q); sycl::free(dy, q);

  return (max_err < 1e-3f) ? 0 : 1;
}

