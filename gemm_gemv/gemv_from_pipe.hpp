#pragma once

#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#else
#include <CL/sycl.hpp>
#endif

#include "pipe_channels.hpp"

inline sycl::event gemv_from_matmul_pipe(
    sycl::queue &q,
    const float *x_dev,  
    float *y_dev,        
    int M, int N)
{
  const int tiles_i = (M + 15) / 16;
  const int tiles_j = (N + 15) / 16;

  return q.single_task([=]() {
    for (int r = 0; r < M; r++) y_dev[r] = 0.0f;

    for (int ti = 0; ti < tiles_i; ti++) {
      for (int tj = 0; tj < tiles_j; tj++) {
        for (int r_in = 0; r_in < 16; r_in++) {

          const int row = ti * 16 + r_in;

          for (int jj = 0; jj < 4; jj++) {
            sycl::float4 p = Ppipe::read();

            if (row >= M) continue;

            const int col0 = tj * 16 + jj * 4;

            float acc = 0.0f;
            if (col0 + 0 < N) acc += p.x() * x_dev[col0 + 0];
            if (col0 + 1 < N) acc += p.y() * x_dev[col0 + 1];
            if (col0 + 2 < N) acc += p.z() * x_dev[col0 + 2];
            if (col0 + 3 < N) acc += p.w() * x_dev[col0 + 3];

            y_dev[row] += acc;
          }
        }
      }
    }
  });
}

