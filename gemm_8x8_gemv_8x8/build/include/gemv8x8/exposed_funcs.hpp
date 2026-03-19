#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/fpga_extensions.hpp>
#include "pipe_wrapper.hpp"

namespace gemv8x8 {

template <typename YPipe, typename CPipe>
inline void gemv_from_pipe(sycl::queue &q, const float *x) {
  q.submit([&](sycl::handler &h) {
    h.single_task<class gemv8x8_gemv_from_pipe>([=]() [[intel::kernel_args_restrict]] {
      float xv[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) xv[i] = x[i];

      for (int i = 0; i < 8; i++) {
        sycl::float4 c0 = CPipe::template read<>();
        sycl::float4 c1 = CPipe::template read<>();

        float acc = 0.0f;
        acc += c0[0]*xv[0] + c0[1]*xv[1] + c0[2]*xv[2] + c0[3]*xv[3];
        acc += c1[0]*xv[4] + c1[1]*xv[5] + c1[2]*xv[6] + c1[3]*xv[7];

        YPipe::template write<>(acc);
      }
    });
  });
}

template <typename YPipe>
inline void ystore(sycl::queue &q, float *y) {
  q.submit([&](sycl::handler &h) {
    h.single_task<class gemv8x8_ystore>([=]() [[intel::kernel_args_restrict]] {
      for (int i = 0; i < 8; i++) {
        y[i] = YPipe::template read<>();
      }
    });
  });
}

}

