#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/fpga_extensions.hpp>
#include "pipe_wrapper.hpp"

namespace gemm8x8 {

template <typename APipe>
inline void aload(sycl::queue &q, const float *A) {
  q.submit([&](sycl::handler &h) {
    h.single_task<class gemm8x8_aload>([=]() [[intel::kernel_args_restrict]] {
      for (int i = 0; i < 8; i++) {
        sycl::float4 p0, p1;
        p0[0] = A[i * 8 + 0]; p0[1] = A[i * 8 + 1]; p0[2] = A[i * 8 + 2]; p0[3] = A[i * 8 + 3];
        p1[0] = A[i * 8 + 4]; p1[1] = A[i * 8 + 5]; p1[2] = A[i * 8 + 6]; p1[3] = A[i * 8 + 7];
        APipe::template write<>(p0);
        APipe::template write<>(p1);
      }
    });
  });
}

template <typename BPipe>
inline void bload(sycl::queue &q, const float *B) {
  q.submit([&](sycl::handler &h) {
    h.single_task<class gemm8x8_bload>([=]() [[intel::kernel_args_restrict]] {
      for (int i = 0; i < 8; i++) {
        sycl::float4 p0, p1;
        p0[0] = B[i * 8 + 0]; p0[1] = B[i * 8 + 1]; p0[2] = B[i * 8 + 2]; p0[3] = B[i * 8 + 3];
        p1[0] = B[i * 8 + 4]; p1[1] = B[i * 8 + 5]; p1[2] = B[i * 8 + 6]; p1[3] = B[i * 8 + 7];
        BPipe::template write<>(p0);
        BPipe::template write<>(p1);
      }
    });
  });
}

template <typename CPipe, typename APipe, typename BPipe>
inline void gemm_to_pipe(sycl::queue &q) {
  q.submit([&](sycl::handler &h) {
    h.single_task<class gemm8x8_gemm_to_pipe>([=]() {
      float A[8][8];
      float B[8][8];

      for (int i = 0; i < 8; i++) {
        sycl::float4 p0 = APipe::template read<>();
        sycl::float4 p1 = APipe::template read<>();
        A[i][0] = p0[0]; A[i][1] = p0[1]; A[i][2] = p0[2]; A[i][3] = p0[3];
        A[i][4] = p1[0]; A[i][5] = p1[1]; A[i][6] = p1[2]; A[i][7] = p1[3];
      }

      for (int i = 0; i < 8; i++) {
        sycl::float4 p0 = BPipe::template read<>();
        sycl::float4 p1 = BPipe::template read<>();
        B[i][0] = p0[0]; B[i][1] = p0[1]; B[i][2] = p0[2]; B[i][3] = p0[3];
        B[i][4] = p1[0]; B[i][5] = p1[1]; B[i][6] = p1[2]; B[i][7] = p1[3];
      }

      for (int i = 0; i < 8; i++) {
        float c_row[8] = {0,0,0,0,0,0,0,0};

        for (int k = 0; k < 8; k++) {
          float a = A[i][k];
          #pragma unroll
          for (int j = 0; j < 8; j++) {
            c_row[j] += a * B[k][j];
          }
        }

        sycl::float4 out0, out1;
        out0[0] = c_row[0]; out0[1] = c_row[1]; out0[2] = c_row[2]; out0[3] = c_row[3];
        out1[0] = c_row[4]; out1[1] = c_row[5]; out1[2] = c_row[6]; out1[3] = c_row[7];

        CPipe::template write<>(out0);
        CPipe::template write<>(out1);
      }
    });
  });
}

}

