#pragma once
#include "pipe_wrapper.hpp"
#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#else
#include <CL/sycl.hpp>
#endif

using Ppipe = pipe_wrapper<class Ppipe_class, sycl::float4, 256>;
