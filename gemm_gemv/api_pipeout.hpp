#pragma once
#include <sycl/sycl.hpp>
#include "HalideRuntime.h"

namespace t2sp::blas::row_major::ssssmatmul_pipeout {
extern sycl::event ssssmatmul_pipeout(
    sycl::queue &q_device,
    struct halide_buffer_t *A_buffer, bool TransposeA, bool ConjugateA, bool SymmetricA, bool HermitianA, bool UpA,
    struct halide_buffer_t *B_buffer, bool TransposeB, bool ConjugateB, bool SymmetricB, bool HermitianB, bool UpB,
    struct halide_buffer_t *C_buffer,                  bool SymmetricC, bool HermitianC, bool UpC,
    bool HalfSpaceOut, float alpha, float beta,
    struct halide_buffer_t *deserializer_buffer);
}
