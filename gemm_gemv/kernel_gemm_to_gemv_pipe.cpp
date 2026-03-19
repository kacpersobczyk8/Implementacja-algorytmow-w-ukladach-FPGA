#include <random>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#else
#include <CL/sycl.hpp>
#endif
#include <sycl/ext/intel/fpga_extensions.hpp>

#include "HalideBuffer.h"

#include "pipe_channels.hpp"
#include "api_pipeout.hpp"
#include "gemv_from_pipe.hpp"

static void cpu_ref_y(const float *A, const float *B, const float *x,
                      std::vector<float> &y, int M, int N, int K) {
  std::vector<float> P(M * N, 0.0f);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      for (int kk = 0; kk < K; kk++)
        P[i*N + j] += A[i*K + kk] * B[kk*N + j];

  y.assign(M, 0.0f);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      y[i] += P[i*N + j] * x[j];
}

int main(int argc, char** argv) {
  auto exception_handler = [](sycl::exception_list exceptions) {
    for (auto &e : exceptions) {
      try { std::rethrow_exception(e); }
      catch (sycl::exception const &ex) {
        std::printf("Async SYCL exception: %s\n", ex.what());
      }
    }
  };

  sycl::queue q(sycl::ext::intel::fpga_emulator_selector_v,
               exception_handler,
               sycl::property::queue::in_order{});

  int S = 16;
  if (argc >= 2) S = std::atoi(argv[1]);
  if (!(S == 4 || S == 8 || S == 16)) {
    std::printf("Usage: %s [4|8|16]\n", argv[0]);
    return 1;
  }

  const int M = S;
  const int N = S;
  const int K = S;

  float *A_usm = sycl::malloc_shared<float>(M*K, q);
  float *B_usm = sycl::malloc_shared<float>(K*N, q);
  float *C_usm = sycl::malloc_shared<float>(M*N, q);

  float *x_dev = sycl::malloc_shared<float>(N, q);
  float *y_dev = sycl::malloc_shared<float>(M, q);

  std::mt19937 gen(0);
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);
  for (int i = 0; i < M*K; i++) A_usm[i] = dis(gen);
  for (int i = 0; i < K*N; i++) B_usm[i] = dis(gen);
  for (int i = 0; i < M*N; i++) C_usm[i] = 0.0f;
  for (int i = 0; i < N; i++) x_dev[i] = dis(gen);

  std::vector<float> y_ref;
  cpu_ref_y(A_usm, B_usm, x_dev, y_ref, M, N, K);

  Halide::Runtime::Buffer<float> A_buf(A_usm, K, M);
  Halide::Runtime::Buffer<float> B_buf(B_usm, N, K);
  Halide::Runtime::Buffer<float> C_buf(C_usm, N, M);

  const int req4  = (N + 15) / 16;
  const int rows16 = (M + 15) / 16;
  Halide::Runtime::Buffer<float> deser(std::vector<int>{4,4,4,4,req4,rows16});

  auto e_gemm = t2sp::blas::row_major::ssssmatmul_pipeout::ssssmatmul_pipeout(
      q,
      A_buf.raw_buffer(), false, false, false, false, false,
      B_buf.raw_buffer(), false, false, false, false, false,
      C_buf.raw_buffer(), false, false, false,
      false, 1.0f, 0.0f,
      deser.raw_buffer());

  auto e_gemv = gemv_from_matmul_pipe(q, x_dev, y_dev, M, N);
  e_gemv.wait();

  float max_err = 0.0f;
  for (int i = 0; i < M; i++) {
    max_err = std::max(max_err, std::fabs(y_ref[i] - y_dev[i]));
  }

  if (max_err < 1e-2f) {
    std::puts("Pass.");
  } else {
    std::printf("Fail. max_err=%f\n", max_err);
    for (int i = 0; i < M; i++)
      std::printf("i=%d ref=%f got=%f\n", i, y_ref[i], y_dev[i]);
  }

  sycl::free(A_usm, q);
  sycl::free(B_usm, q);
  sycl::free(C_usm, q);
  sycl::free(x_dev, q);
  sycl::free(y_dev, q);
  return 0;
}

