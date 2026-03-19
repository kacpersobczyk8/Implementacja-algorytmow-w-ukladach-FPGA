#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#else
#include <CL/sycl.hpp>
#endif
#include <sycl/ext/intel/fpga_extensions.hpp>

#include "halide_runtime_etc.hpp"
#include "pipe_wrapper.hpp"
#include "complex_helper.hpp"
#include "constexpr_math.hpp"
#include "tuple.hpp"
#include "unrolled_loop.hpp"
#include "utils.hpp"
#include "pipe_channels.hpp"

using namespace sycl;
namespace t2sp::blas::row_major::ssssmatmul_pipeout {
typedef union bool4_t {
    bool __attribute__ ((aligned(4))) s[4] {};
    struct {bool s0,  s1,  s2,  s3;};
    bool &operator[](int i) { return s[i]; }
    const bool &operator[](int i) const { return s[i]; }
} bool4;
typedef struct {
	bool f0;
	bool f1;
	bool f2;
	bool f3;
} cgs;
using aLoader_channel = pipe_wrapper<class aLoader_channel_pipe, float4, 256>;
using SA_channel_array_t = fpga_tools::NTuple<float4, 4>;
using SA_channel = pipe_wrapper<class SA_channel_pipe, SA_channel_array_t, 256>;
using bLoader_channel = pipe_wrapper<class bLoader_channel_pipe, float4, 256>;
using SB_channel_array_t = fpga_tools::NTuple<float4, 4>;
using SB_channel = pipe_wrapper<class SB_channel_pipe, SB_channel_array_t, 256>;
using SignalGenerator_channel = pipe_wrapper<class SignalGenerator_channel_pipe, cgs, 256>;
using Product_channel = pipe_wrapper<class Product_channel_pipe, float4, 256>;
using cLoader_channel = pipe_wrapper<class cLoader_channel_pipe, float4, 256>;
using Out_channel = pipe_wrapper<class Out_channel_pipe, float4, 256>;
sycl::event ssssmatmul_pipeout(sycl::queue &q_device, struct halide_buffer_t *A_buffer, bool TransposeA, bool ConjugateA, bool SymmetricA, bool HermitianA, bool UpA, struct halide_buffer_t *B_buffer, bool TransposeB, bool ConjugateB, bool SymmetricB, bool HermitianB, bool UpB, struct halide_buffer_t *C_buffer, bool SymmetricC, bool HermitianC, bool UpC, bool HalfSpaceOut, float alpha, float beta, struct halide_buffer_t *deserializer_buffer) {
  std::vector<sycl::event> oneapi_kernel_events{};
  std::vector<size_t> kernels_used_to_measure_time{};
  auto exception_handler = [](sycl::exception_list exceptions) {
    for (std::exception_ptr const &e : exceptions) {
      try {
        std::rethrow_exception(e);
      } catch (sycl::exception const &e) {
        std::cout << "Caught asynchronous SYCL exception:\n"
                  << e.what() << std::endl;
      }
    }
  };
  log("creating device queues");
  sycl::queue q_host(sycl::cpu_selector_v, exception_handler, sycl::property::queue::enable_profiling());
  log("Host: ", q_host.get_device().get_info<sycl::info::device::name>());
  log("Device: ", q_device.get_device().get_info<sycl::info::device::name>());
  sycl::device dev = q_device.get_device();
  sycl::context ctx = q_device.get_context();
  sycl::queue q_mem(ctx, dev, exception_handler, sycl::property_list{sycl::property::queue::in_order{}});
  sycl::queue q_kernel(ctx, dev, exception_handler, sycl::property_list{sycl::property::queue::in_order{}});



  void * const _ucon = nullptr;
  void * A = _halide_buffer_get_host(A_buffer);
  uint32_t A_type = _halide_buffer_get_type(A_buffer);
  int32_t A_dimensions = _halide_buffer_get_dimensions(A_buffer);
  int32_t A_min_0 = _halide_buffer_get_min(A_buffer, 0);
  int32_t A_extent_0 = _halide_buffer_get_extent(A_buffer, 0);
  int32_t A_stride_0 = _halide_buffer_get_stride(A_buffer, 0);
  int32_t A_min_1 = _halide_buffer_get_min(A_buffer, 1);
  int32_t A_extent_1 = _halide_buffer_get_extent(A_buffer, 1);
  int32_t A_stride_1 = _halide_buffer_get_stride(A_buffer, 1);
  void * B = _halide_buffer_get_host(B_buffer);
  uint32_t B_type = _halide_buffer_get_type(B_buffer);
  int32_t B_dimensions = _halide_buffer_get_dimensions(B_buffer);
  int32_t B_min_0 = _halide_buffer_get_min(B_buffer, 0);
  int32_t B_extent_0 = _halide_buffer_get_extent(B_buffer, 0);
  int32_t B_stride_0 = _halide_buffer_get_stride(B_buffer, 0);
  int32_t B_min_1 = _halide_buffer_get_min(B_buffer, 1);
  int32_t B_extent_1 = _halide_buffer_get_extent(B_buffer, 1);
  int32_t B_stride_1 = _halide_buffer_get_stride(B_buffer, 1);
  void * C = _halide_buffer_get_host(C_buffer);
  uint32_t C_type = _halide_buffer_get_type(C_buffer);
  int32_t C_dimensions = _halide_buffer_get_dimensions(C_buffer);
  int32_t C_min_0 = _halide_buffer_get_min(C_buffer, 0);
  int32_t C_extent_0 = _halide_buffer_get_extent(C_buffer, 0);
  int32_t C_stride_0 = _halide_buffer_get_stride(C_buffer, 0);
  int32_t C_min_1 = _halide_buffer_get_min(C_buffer, 1);
  int32_t C_extent_1 = _halide_buffer_get_extent(C_buffer, 1);
  int32_t C_stride_1 = _halide_buffer_get_stride(C_buffer, 1);
  void * deserializer = _halide_buffer_get_host(deserializer_buffer);
  uint32_t deserializer_type = _halide_buffer_get_type(deserializer_buffer);
  int32_t deserializer_dimensions = _halide_buffer_get_dimensions(deserializer_buffer);
  int32_t deserializer_min_0 = _halide_buffer_get_min(deserializer_buffer, 0);
  int32_t deserializer_extent_0 = _halide_buffer_get_extent(deserializer_buffer, 0);
  int32_t deserializer_stride_0 = _halide_buffer_get_stride(deserializer_buffer, 0);
  int32_t deserializer_min_1 = _halide_buffer_get_min(deserializer_buffer, 1);
  int32_t deserializer_extent_1 = _halide_buffer_get_extent(deserializer_buffer, 1);
  int32_t deserializer_stride_1 = _halide_buffer_get_stride(deserializer_buffer, 1);
  int32_t deserializer_min_2 = _halide_buffer_get_min(deserializer_buffer, 2);
  int32_t deserializer_extent_2 = _halide_buffer_get_extent(deserializer_buffer, 2);
  int32_t deserializer_stride_2 = _halide_buffer_get_stride(deserializer_buffer, 2);
  int32_t deserializer_min_3 = _halide_buffer_get_min(deserializer_buffer, 3);
  int32_t deserializer_extent_3 = _halide_buffer_get_extent(deserializer_buffer, 3);
  int32_t deserializer_stride_3 = _halide_buffer_get_stride(deserializer_buffer, 3);
  int32_t deserializer_min_4 = _halide_buffer_get_min(deserializer_buffer, 4);
  int32_t deserializer_extent_4 = _halide_buffer_get_extent(deserializer_buffer, 4);
  int32_t deserializer_stride_4 = _halide_buffer_get_stride(deserializer_buffer, 4);
  int32_t deserializer_min_5 = _halide_buffer_get_min(deserializer_buffer, 5);
  int32_t deserializer_extent_5 = _halide_buffer_get_extent(deserializer_buffer, 5);
  int32_t deserializer_stride_5 = _halide_buffer_get_stride(deserializer_buffer, 5);
  int32_t deserializer_extent_4_required = ((HalfSpaceOut ? (C_extent_1 + -1) / 16 : 0)) + (C_extent_0 + 15) / 16;
  if (_halide_buffer_is_bounds_query(A_buffer)) {
    struct halide_dimension_t s0[2] = {
      {A_min_0, A_extent_0, 1, 0},
      {A_min_1, A_extent_1, A_extent_0, 0},
    };
  }
  if (_halide_buffer_is_bounds_query(B_buffer)) {
    struct halide_dimension_t s1[2] = {
      {B_min_0, B_extent_0, 1, 0},
      {B_min_1, B_extent_1, B_extent_0, 0},
    };
  }
  if (_halide_buffer_is_bounds_query(C_buffer)) {
    struct halide_dimension_t s2[2] = {
      {C_min_0, C_extent_0, 1, 0},
      {C_min_1, C_extent_1, C_extent_0, 0},
    };
  }
  if (_halide_buffer_is_bounds_query(deserializer_buffer)) {
    struct halide_dimension_t s3[6] = {
      {0, 4, 1, 0},
      {0, 4, 4, 0},
      {0, 4, 16, 0},
      {0, 4, 64, 0},
      {0, deserializer_extent_4_required, 256, 0},
      {0, (C_extent_1 + 15) / 16, deserializer_extent_4_required * 256, 0},
    };
  }
  if (!(_halide_buffer_is_bounds_query(deserializer_buffer) || (_halide_buffer_is_bounds_query(C_buffer) || (_halide_buffer_is_bounds_query(A_buffer) || _halide_buffer_is_bounds_query(B_buffer))))) {
    int64_t A_total_extent_1 = (int64_t)(A_extent_1) * (int64_t)(A_extent_0);
    int64_t B_total_extent_1 = (int64_t)(B_extent_1) * (int64_t)(B_extent_0);
    int64_t C_total_extent_1 = (int64_t)(C_extent_1) * (int64_t)(C_extent_0);
    int64_t deserializer_total_extent_1 = (int64_t)(deserializer_extent_1) * (int64_t)(deserializer_extent_0);
    int64_t deserializer_total_extent_2 = deserializer_total_extent_1 * (int64_t)(deserializer_extent_2);
    int64_t deserializer_total_extent_3 = deserializer_total_extent_2 * (int64_t)(deserializer_extent_3);
    int64_t deserializer_total_extent_4 = deserializer_total_extent_3 * (int64_t)(deserializer_extent_4);
    int64_t deserializer_total_extent_5 = deserializer_total_extent_4 * (int64_t)(deserializer_extent_5);
    int32_t serializer_k_extent_realized_s = (TransposeA ? A_extent_1 : A_extent_0);
    halide_buffer_t b0;
    struct halide_dimension_t s4[9] = {
      {0, 4, 1, 0},
      {0, 1, 4, 0},
      {0, 4, 4, 0},
      {0, 1, 16, 0},
      {0, 4, 16, 0},
      {0, 4, 64, 0},
      {0, (serializer_k_extent_realized_s + 15) / 16, 256, 0},
      {0, 1, (serializer_k_extent_realized_s + 15) / 16 * 256, 0},
      {0, (C_extent_1 + 15) / 16, (serializer_k_extent_realized_s + 15) / 16 * 256, 0},
    };
    struct halide_dimension_t s5[9] = {
      {0, 4, 1, 0},
      {0, 1, 4, 0},
      {0, 4, 4, 0},
      {0, 1, 16, 0},
      {0, 4, 16, 0},
      {0, 4, 64, 0},
      {0, (serializer_k_extent_realized_s + 15) / 16, 256, 0},
      {0, 1, (serializer_k_extent_realized_s + 15) / 16 * 256, 0},
      {0, (C_extent_1 + 15) / 16, (serializer_k_extent_realized_s + 15) / 16 * 256, 0},
    };
    struct halide_buffer_t * serializer_mem_channel_buffer = _halide_buffer_init(&b0, s4, (void *)((uint64_t)(ADD_UINT64_T_SUFFIX(0))), (uint64_t)(ADD_UINT64_T_SUFFIX(0)), (struct halide_device_interface_t *)((uint64_t)(ADD_UINT64_T_SUFFIX(0))), 2, 32, 9, s5, (uint64_t)(ADD_UINT64_T_SUFFIX(0)));
    int32_t halide_device_and_host_malloc_result_3 = 0;
    halide_sycl_device_and_host_malloc(serializer_mem_channel_buffer, q_mem);
;
    {
      float *serializer_mem_channel = (float *)(_halide_buffer_get_host(serializer_mem_channel_buffer));
      if (!serializer_mem_channel)
      {
        log("Condition 'serializer_mem_channel' failed with error id_msg: None");
        assert(false);
      }
      {
        int32_t addr_temp;
        addr_temp = 0;
        int32_t halide_copy_to_host_result_2 = 0;
        halide_sycl_buffer_copy(A_buffer, 1, q_mem);
;
        // kernel_serializer
        log("kernel kernel_serializer");
        float *A = (float*)(A_buffer->host);
        serializer_mem_channel = (float*)(serializer_mem_channel_buffer->host);
        {
          for (int i = 0; i < (C_extent_1 + 15) / 16; i++) {
            for (int k = 0; k < (serializer_k_extent_realized_s + 15) / 16; k++) {
              for (int kk = 0; kk < 4; kk++) {
                for (int ii = 0; ii < 4; ii++) {
                  for (int iii = 0; iii < 4; iii++) {
                    for (int kkk = 0; kkk < 4; kkk++) {
                      auto _D0 = (((HermitianA || SymmetricA) && UpA != ((TransposeA ? k * 16 + (kk * 4 + kkk) : i * 16 + (ii * 4 + iii))) <= ((TransposeA ? i * 16 + (ii * 4 + iii) : k * 16 + (kk * 4 + kkk))) ? ((TransposeA ? k * 16 + (kk * 4 + kkk) : i * 16 + (ii * 4 + iii))) : ((TransposeA ? i * 16 + (ii * 4 + iii) : k * 16 + (kk * 4 + kkk))))) + (((HermitianA || SymmetricA) && UpA != ((TransposeA ? k * 16 + (kk * 4 + kkk) : i * 16 + (ii * 4 + iii))) <= ((TransposeA ? i * 16 + (ii * 4 + iii) : k * 16 + (kk * 4 + kkk))) ? ((TransposeA ? i * 16 + (ii * 4 + iii) : k * 16 + (kk * 4 + kkk))) : ((TransposeA ? k * 16 + (kk * 4 + kkk) : i * 16 + (ii * 4 + iii))))) * A_stride_1 - (A_min_1 * A_stride_1 + A_min_0);
                      auto _D1 = (i * 16 + (ii * 4 + iii) < C_extent_1 && (k * 4 + kk) * 4 < serializer_k_extent_realized_s ? ((float *)A)[_D0] : float_from_bits(0));
                      serializer_mem_channel[addr_temp] = _D1;
                      addr_temp = addr_temp + 1;
                    }
                  }
                }
              }
            }
          }
        }
        _halide_buffer_set_host_dirty(serializer_mem_channel_buffer, (bool)(ADD_UINT64_T_SUFFIX(1)));
      }
      halide_sycl_buffer_copy(serializer_mem_channel_buffer, 0, q_mem);

      kernels_used_to_measure_time.push_back(oneapi_kernel_events.size());
      // kernel_aLoader
      log("kernel kernel_aLoader");
      serializer_mem_channel = (float*)(((device_handle*) serializer_mem_channel_buffer->device)->mem);
      oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
        h.single_task<class kernel_aLoader_class>([=](){
          int addr_temp;
          addr_temp = 0;
          for (int i = 0; i < (C_extent_1 + 15) >> 4; i++) {
            for (int j = (HalfSpaceOut ? i : 0); j < (C_extent_0 + 15) / 16; j++) {
              for (int k = 0; k < (serializer_k_extent_realized_s + 15) >> 4; k++) {
                for (int kk = 0; kk < 4; kk++) {
                  for (int ii = 0; ii < 4; ii++) {
                    for (int iii = 0; iii < 4; iii++) {
                      auto _D2 = (addr_temp / (((serializer_k_extent_realized_s + 15) >> 4) * (((C_extent_0 + 15) >> 4) - ((HalfSpaceOut ? i : 0))) * 64) * ((serializer_k_extent_realized_s + 15) >> 4) * 64 + addr_temp % (((serializer_k_extent_realized_s + 15) >> 4) * 64)) * 4;
                      aLoader_channel::template write<>(float4{
                        serializer_mem_channel[_D2 + 0],
                        serializer_mem_channel[_D2 + 1],
                        serializer_mem_channel[_D2 + 2],
                        serializer_mem_channel[_D2 + 3]
                      });
                      addr_temp = addr_temp + 1;
                    }
                  }
                }
              }
            }
          }
        }); //  h.single_task kernel_aLoader_class
      })); // q_kernel.submit
      // kernel_SA
      log("kernel kernel_SA");
      oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
        h.single_task<class kernel_SA_class>([=](){
          SA_channel_array_t SA_channel_array;
          float4 SA_value_shreg;
          uint32_t SA_time_stamp_shreg;
          float4 SA_in_v;
          uint SA_cycle;
          [[intel::fpga_memory(), intel::numbanks(4), intel::singlepump, intel::simple_dual_port]]
          float4 DB[2][4][4][4];
          fpga_tools::UnrolledLoop<4>([&](auto jjj_init) {
            if (jjj_init == 0) {
              SA_cycle = (uint)(ADD_UINT64_T_SUFFIX(0));
            }
          });
          int Cmin_sa = (C_extent_0 < C_extent_1 ? C_extent_0 : C_extent_1);
          int SA_tiles = (HalfSpaceOut
            ? (Cmin_sa + 15) / 16 * ((C_extent_0 + 15) / 16 * 2 - (Cmin_sa + 15) / 16 + 1) / 2
            : (C_extent_0 + 15) / 16 * ((C_extent_1 + 15) / 16));
          int SA_limit = (int)(SA_tiles * ((serializer_k_extent_realized_s + 15) / 16) + 2);
          while ((int)(SA_cycle / (uint)(ADD_UINT64_T_SUFFIX(64))) < SA_limit) {
            if ((int)(SA_cycle / (uint)(ADD_UINT64_T_SUFFIX(64))) < (SA_tiles * ((serializer_k_extent_realized_s + 15) / 16))) {
              SA_in_v = aLoader_channel::template read<>();
            }
            fpga_tools::UnrolledLoop<4>([&](auto buf) {
              if (buf == 0) {
                SA_value_shreg = SA_in_v;
                SA_time_stamp_shreg = SA_cycle;
              }
              SA_value_shreg = float4{
              sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SA_value_shreg[0])),
              sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SA_value_shreg[1])),
              sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SA_value_shreg[2])),
              sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SA_value_shreg[3]))
              };
              SA_time_stamp_shreg = sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SA_time_stamp_shreg));
              if (buf == (int)(SA_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64)) % (uint)(ADD_UINT64_T_SUFFIX(4)))) {
                DB[(bool)(SA_time_stamp_shreg / (uint)(ADD_UINT64_T_SUFFIX(64)) % (uint)(ADD_UINT64_T_SUFFIX(2)))][(int)(SA_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64))) / 16][(int)(SA_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64))) / 4 % 4][buf] = SA_value_shreg;
              }
              if ((uint)(ADD_UINT64_T_SUFFIX(0)) < SA_time_stamp_shreg / (uint)(ADD_UINT64_T_SUFFIX(64))) {
                SA_channel_array.template get<buf>() = DB[!(bool)(SA_time_stamp_shreg / (uint)(ADD_UINT64_T_SUFFIX(64)) % (uint)(ADD_UINT64_T_SUFFIX(2)))][(int)(SA_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64))) / 16][(int)(SA_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64))) / 4 % 4][buf];
              }
            });
            if ((uint)(ADD_UINT64_T_SUFFIX(0)) < SA_time_stamp_shreg / (uint)(ADD_UINT64_T_SUFFIX(64))) {
              SA_channel::template write<>(SA_channel_array);
            }
            SA_cycle = SA_cycle + (uint)(ADD_UINT64_T_SUFFIX(1));
          }
        }); //  h.single_task kernel_SA_class
      })); // q_kernel.submit
      int32_t serializer_1_j_extent_realized = max((HalfSpaceOut ? (C_extent_0 + 15) / 16 - (C_extent_1 + 15) / 16 : (C_extent_0 + 15) / 16), (C_extent_0 + 15) / 16);
      halide_buffer_t b1;
      struct halide_dimension_t s6[9] = {
        {0, 4, 1, 0},
        {0, 4, 4, 0},
        {0, 1, 16, 0},
        {0, 4, 16, 0},
        {0, 1, 64, 0},
        {0, 4, 64, 0},
        {0, (serializer_k_extent_realized_s + 15) / 16, 256, 0},
        {0, serializer_1_j_extent_realized, (serializer_k_extent_realized_s + 15) / 16 * 256, 0},
        {0, 1, (serializer_k_extent_realized_s + 15) / 16 * serializer_1_j_extent_realized * 256, 0},
      };
      struct halide_dimension_t s7[9] = {
        {0, 4, 1, 0},
        {0, 4, 4, 0},
        {0, 1, 16, 0},
        {0, 4, 16, 0},
        {0, 1, 64, 0},
        {0, 4, 64, 0},
        {0, (serializer_k_extent_realized_s + 15) / 16, 256, 0},
        {0, serializer_1_j_extent_realized, (serializer_k_extent_realized_s + 15) / 16 * 256, 0},
        {0, 1, (serializer_k_extent_realized_s + 15) / 16 * serializer_1_j_extent_realized * 256, 0},
      };
      struct halide_buffer_t * serializer_1_mem_channel_buffer = _halide_buffer_init(&b1, s6, (void *)((uint64_t)(ADD_UINT64_T_SUFFIX(0))), (uint64_t)(ADD_UINT64_T_SUFFIX(0)), (struct halide_device_interface_t *)((uint64_t)(ADD_UINT64_T_SUFFIX(0))), 2, 32, 9, s7, (uint64_t)(ADD_UINT64_T_SUFFIX(0)));
      int32_t halide_device_and_host_malloc_result_2 = 0;
      halide_sycl_device_and_host_malloc(serializer_1_mem_channel_buffer, q_mem);
;
      {
        float *serializer_1_mem_channel = (float *)(_halide_buffer_get_host(serializer_1_mem_channel_buffer));
        if (!serializer_1_mem_channel)
        {
          log("Condition 'serializer_1_mem_channel' failed with error id_msg: None");
          assert(false);
        }
        {
          int32_t addr_temp;
          addr_temp = 0;
          int32_t halide_copy_to_host_result_3 = 0;
          halide_sycl_buffer_copy(B_buffer, 1, q_mem);
;
          // kernel_serializer_1
          log("kernel kernel_serializer_1");
          float *B = (float*)(B_buffer->host);
          serializer_1_mem_channel = (float*)(serializer_1_mem_channel_buffer->host);
          {
            for (int j = 0; j < (C_extent_0 + 15) / 16; j++) {
              for (int k = 0; k < (serializer_k_extent_realized_s + 15) / 16; k++) {
                for (int kk = 0; kk < 4; kk++) {
                  for (int jj = 0; jj < 4; jj++) {
                    for (int jjj = 0; jjj < 4; jjj++) {
                      for (int kkk = 0; kkk < 4; kkk++) {
                        auto _D3 = (((HermitianB || SymmetricB) && UpB != ((TransposeB ? j * 16 + (jj * 4 + jjj) : k * 16 + (kk * 4 + kkk))) <= ((TransposeB ? k * 16 + (kk * 4 + kkk) : j * 16 + (jj * 4 + jjj))) ? ((TransposeB ? j * 16 + (jj * 4 + jjj) : k * 16 + (kk * 4 + kkk))) : ((TransposeB ? k * 16 + (kk * 4 + kkk) : j * 16 + (jj * 4 + jjj))))) + (((HermitianB || SymmetricB) && UpB != ((TransposeB ? j * 16 + (jj * 4 + jjj) : k * 16 + (kk * 4 + kkk))) <= ((TransposeB ? k * 16 + (kk * 4 + kkk) : j * 16 + (jj * 4 + jjj))) ? ((TransposeB ? k * 16 + (kk * 4 + kkk) : j * 16 + (jj * 4 + jjj))) : ((TransposeB ? j * 16 + (jj * 4 + jjj) : k * 16 + (kk * 4 + kkk))))) * B_stride_1 - (B_min_1 * B_stride_1 + B_min_0);
                        auto _D4 = ((k * 4 + kk) * 4 < serializer_k_extent_realized_s && (j * 4 + jj) * 4 < C_extent_0 ? ((float *)B)[_D3] : float_from_bits(0));
                        serializer_1_mem_channel[addr_temp] = _D4;
                        addr_temp = addr_temp + 1;
                      }
                    }
                  }
                }
              }
            }
          }
          _halide_buffer_set_host_dirty(serializer_1_mem_channel_buffer, (bool)(ADD_UINT64_T_SUFFIX(1)));
        }
        halide_sycl_buffer_copy(serializer_1_mem_channel_buffer, 0, q_mem);

        kernels_used_to_measure_time.push_back(oneapi_kernel_events.size());
        // kernel_bLoader
        log("kernel kernel_bLoader");
        serializer_1_mem_channel = (float*)(((device_handle*) serializer_1_mem_channel_buffer->device)->mem);
        oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
          h.single_task<class kernel_bLoader_class>([=](){
            int addr_temp;
            addr_temp = 0;
            for (int i = 0; i < (C_extent_1 + 15) >> 4; i++) {
              for (int j = (HalfSpaceOut ? i : 0); j < (C_extent_0 + 15) / 16; j++) {
                for (int k = 0; k < (serializer_k_extent_realized_s + 15) >> 4; k++) {
                  for (int kk = 0; kk < 4; kk++) {
                    for (int jj = 0; jj < 4; jj++) {
                      for (int jjj = 0; jjj < 4; jjj++) {
                        auto _D5 = addr_temp % (((serializer_k_extent_realized_s + 15) >> 4) * (((C_extent_0 + 15) >> 4) - ((HalfSpaceOut ? i : 0))) * 64) * 4;
                        bLoader_channel::template write<>(float4{
                          serializer_1_mem_channel[_D5 + 0],
                          serializer_1_mem_channel[_D5 + 1],
                          serializer_1_mem_channel[_D5 + 2],
                          serializer_1_mem_channel[_D5 + 3]
                        });
                        addr_temp = addr_temp + 1;
                      }
                    }
                  }
                }
              }
            }
          }); //  h.single_task kernel_bLoader_class
        })); // q_kernel.submit
        // kernel_SB
        log("kernel kernel_SB");
        oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
          h.single_task<class kernel_SB_class>([=](){
            SB_channel_array_t SB_channel_array;
            float4 SB_value_shreg;
            uint32_t SB_time_stamp_shreg;
            float4 SB_in_v;
            uint SB_cycle;
            [[intel::fpga_memory(), intel::numbanks(4), intel::singlepump, intel::simple_dual_port]]
            float4 DB[2][4][4][4];
            fpga_tools::UnrolledLoop<4>([&](auto iii_init) {
              if (iii_init == 0) {
                SB_cycle = (uint)(ADD_UINT64_T_SUFFIX(0));
              }
            });
            int Cmin_sb = (C_extent_0 < C_extent_1 ? C_extent_0 : C_extent_1);
            int SB_tiles = (HalfSpaceOut
              ? (Cmin_sb + 15) / 16 * ((C_extent_0 + 15) / 16 * 2 - (Cmin_sb + 15) / 16 + 1) / 2
              : (C_extent_0 + 15) / 16 * ((C_extent_1 + 15) / 16));
            int SB_limit = (int)(SB_tiles * ((serializer_k_extent_realized_s + 15) / 16) + 2);
            while ((int)(SB_cycle / (uint)(ADD_UINT64_T_SUFFIX(64))) < SB_limit) {
              if ((int)(SB_cycle / (uint)(ADD_UINT64_T_SUFFIX(64))) < (SB_tiles * ((serializer_k_extent_realized_s + 15) / 16))) {
                SB_in_v = bLoader_channel::template read<>();
              }
              fpga_tools::UnrolledLoop<4>([&](auto buf) {
                if (buf == 0) {
                  SB_value_shreg = SB_in_v;
                  SB_time_stamp_shreg = SB_cycle;
                }
                SB_value_shreg = float4{
                sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SB_value_shreg[0])),
                sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SB_value_shreg[1])),
                sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SB_value_shreg[2])),
                sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SB_value_shreg[3]))
                };
                SB_time_stamp_shreg = sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(SB_time_stamp_shreg));
                if (buf == (int)(SB_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64)) % (uint)(ADD_UINT64_T_SUFFIX(4)))) {
                  DB[(bool)(SB_time_stamp_shreg / (uint)(ADD_UINT64_T_SUFFIX(64)) % (uint)(ADD_UINT64_T_SUFFIX(2)))][(int)(SB_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64))) / 16][(int)(SB_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64))) / 4 % 4][buf] = SB_value_shreg;
                }
                if ((uint)(ADD_UINT64_T_SUFFIX(0)) < SB_time_stamp_shreg / (uint)(ADD_UINT64_T_SUFFIX(64))) {
                  SB_channel_array.template get<buf>() = DB[!(bool)(SB_time_stamp_shreg / (uint)(ADD_UINT64_T_SUFFIX(64)) % (uint)(ADD_UINT64_T_SUFFIX(2)))][(int)(SB_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64))) / 16][(int)(SB_time_stamp_shreg % (uint)(ADD_UINT64_T_SUFFIX(64))) % 4][buf];
                }
              });
              if ((uint)(ADD_UINT64_T_SUFFIX(0)) < SB_time_stamp_shreg / (uint)(ADD_UINT64_T_SUFFIX(64))) {
                SB_channel::template write<>(SB_channel_array);
              }
              SB_cycle = SB_cycle + (uint)(ADD_UINT64_T_SUFFIX(1));
            }
          }); //  h.single_task kernel_SB_class
        })); // q_kernel.submit
        kernels_used_to_measure_time.push_back(oneapi_kernel_events.size());
        // kernel_SignalGenerator
        log("kernel kernel_SignalGenerator");
        oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
          h.single_task<class kernel_SignalGenerator_class>([=](){
            for (int i = 0; i < (C_extent_1 + 31) >> 4; i++) {
              for (int j = (HalfSpaceOut ? i : 0); j < (C_extent_0 + 15) / 16; j++) {
                for (int k = 0; k < (serializer_k_extent_realized_s + 15) >> 4; k++) {
                  for (int kk = 0; kk < 4; kk++) {
                    for (int ii = 0; ii < 4; ii++) {
                      for (int jj = 0; jj < 4; jj++) {
                        bool signal0 = i < (C_extent_1 + 15) >> 4;
                        bool signal1 = k == 0 && kk == 0;
                        bool signal2 = k == (serializer_k_extent_realized_s - 1) >> 4 && kk == 3;
                        bool signal3 = jj == 0 && ii == 0 && k == (serializer_k_extent_realized_s - 1) >> 4 && kk == 3 && i < (C_extent_1 + 15) >> 4;
                        cgs signals = (cgs){signal0, signal1, signal2, signal3};
                        SignalGenerator_channel::template write<>(signals);
                      }
                    }
                  }
                }
              }
            }
          }); //  h.single_task kernel_SignalGenerator_class
        })); // q_kernel.submit
        // kernel_Product
        log("kernel kernel_Product");
        oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
          h.single_task<class kernel_Product_class>([=](){
            SB_channel_array_t SB_channel_array;
            SA_channel_array_t SA_channel_array;
            float Z_shreg[16][4][4];
            float4 tile_buf[16][4]; 
            int collect_pos = 0;
            bool collecting = false;
            bool emitting = false;
            int emit_row = 0;
            int emit_jj = 0;

            while(true) {
              cgs signals = SignalGenerator_channel::template read<>();
              bool signal0 = signals.f0;
              bool signal1 = signals.f1;
              bool signal2 = signals.f2;
              bool signal3 = signals.f3;
              bool this_signal3 = signal3;

              float4 Y_shreg[4];
              float4 X_shreg[4];
              float Z[4][4];

              fpga_tools::UnrolledLoop<4>([&](auto iii) {
                fpga_tools::UnrolledLoop<4>([&](auto jjj) {
                  Z[jjj][iii] = Z_shreg[15][jjj][iii];
                  fpga_tools::UnrolledLoop<15>([&](auto l1) {
                    Z_shreg[15 - l1][jjj][iii] = Z_shreg[14 - l1][jjj][iii];
                  });
                  Z_shreg[0][jjj][iii] = Z[jjj][iii];
                });
              });

              if (signal0) {
                SB_channel_array = SB_channel::template read<>();
                SA_channel_array = SA_channel::template read<>();
              }

              fpga_tools::UnrolledLoop<4>([&](auto iii) {
                fpga_tools::UnrolledLoop<4>([&](auto jjj) {
                  X_shreg[iii] = (jjj == 0 ? SA_channel_array.template get<iii>() : X_shreg[iii]);
                  X_shreg[iii] = float4{
                  sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(X_shreg[iii][0])),
                  sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(X_shreg[iii][1])),
                  sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(X_shreg[iii][2])),
                  sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(X_shreg[iii][3]))
                  };
                  Y_shreg[jjj] = (iii == 0 ? SB_channel_array.template get<jjj>() : Y_shreg[jjj]);
                  Y_shreg[jjj] = float4{
                  sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(Y_shreg[jjj][0])),
                  sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(Y_shreg[jjj][1])),
                  sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(Y_shreg[jjj][2])),
                  sycl::ext::intel::fpga_reg(sycl::ext::intel::fpga_reg(Y_shreg[jjj][3]))
                  };
                  float Z_shreg_;
                  Z_shreg_ = (signal1 ? float_from_bits(0) : sycl::ext::intel::fpga_reg(Z_shreg[0][jjj][iii]));
                  fpga_tools::UnrolledLoop<4>([&](auto kkk) {
                    Z_shreg_ = Z_shreg_ + X_shreg[iii][kkk] * Y_shreg[jjj][kkk];
                    if (kkk == 3) {
                      Z_shreg_ = sycl::ext::intel::fpga_reg(Z_shreg_);
                    }
                  });
                  Z_shreg[0][jjj][iii] = Z_shreg_;
                });
              });
              if (this_signal3) {
                collecting = true;
                emitting = false;
                collect_pos = 0;
              }
              if (signal2 && collecting) {
                const int ii_cur = collect_pos >> 2;  
                const int jj_cur = collect_pos & 3;    

                fpga_tools::UnrolledLoop<4>([&](auto iii_out) {
                  float4 out;
                  fpga_tools::UnrolledLoop<4>([&](auto jjj_out) {
                    out[jjj_out] = Z_shreg[0][jjj_out][iii_out];
                  });
                  const int row_nat = ii_cur * 4 + (int)iii_out;
                  tile_buf[row_nat][jj_cur] = out;
});

                collect_pos++;
                if (collect_pos == 16) {
                  collecting = false;
                  emitting = true;
                  emit_row = 0;
                  emit_jj = 0;
                }
              }

              if (emitting) {
                Product_channel::template write<>(tile_buf[emit_row][emit_jj]);

                emit_jj++;
                if (emit_jj == 4) {
                  emit_jj = 0;
                  emit_row++;
                  if (emit_row == 16) {
                    emitting = false;
                    break; 
                  }
                }
              }
                }
}); //  h.single_task kernel_Product_class
        })); // q_kernel.submit
        halide_buffer_t b2;
        struct halide_dimension_t s8[6] = {
          {0, 4, 1, 0},
          {0, 4, 4, 0},
          {0, 4, 16, 0},
          {0, 4, 64, 0},
          {0, serializer_1_j_extent_realized, 256, 0},
          {0, (C_extent_1 + 15) / 16, serializer_1_j_extent_realized * 256, 0},
        };
        struct halide_dimension_t s9[6] = {
          {0, 4, 1, 0},
          {0, 4, 4, 0},
          {0, 4, 16, 0},
          {0, 4, 64, 0},
          {0, serializer_1_j_extent_realized, 256, 0},
          {0, (C_extent_1 + 15) / 16, serializer_1_j_extent_realized * 256, 0},
        };
        struct halide_buffer_t * serializer_2_mem_channel_buffer = _halide_buffer_init(&b2, s8, (void *)((uint64_t)(ADD_UINT64_T_SUFFIX(0))), (uint64_t)(ADD_UINT64_T_SUFFIX(0)), (struct halide_device_interface_t *)((uint64_t)(ADD_UINT64_T_SUFFIX(0))), 2, 32, 6, s9, (uint64_t)(ADD_UINT64_T_SUFFIX(0)));
        int32_t halide_device_and_host_malloc_result_1 = 0;
        halide_sycl_device_and_host_malloc(serializer_2_mem_channel_buffer, q_mem);
;
        {
          float *serializer_2_mem_channel = (float *)(_halide_buffer_get_host(serializer_2_mem_channel_buffer));
          if (!serializer_2_mem_channel)
          {
            log("Condition 'serializer_2_mem_channel' failed with error id_msg: None");
            assert(false);
          }
          {
            int32_t addr_temp;
            addr_temp = 0;
            int32_t halide_copy_to_host_result_4 = 0;
            halide_sycl_buffer_copy(C_buffer, 1, q_mem);
;
            // kernel_serializer_2
            log("kernel kernel_serializer_2");
            float *C = (float*)(C_buffer->host);
            serializer_2_mem_channel = (float*)(serializer_2_mem_channel_buffer->host);
            {
              for (int i = 0; i < (C_extent_1 + 15) / 16; i++) {
                int serializer_2_s0_j_loop_min = (HalfSpaceOut ? i : 0);
                for (int j = serializer_2_s0_j_loop_min; j < (C_extent_0 + 15) / 16; j++) {
                  for (int iii = 0; iii < 4; iii++) {
                    for (int ii = 0; ii < 4; ii++) {
                      for (int jj = 0; jj < 4; jj++) {
                        for (int jjj = 0; jjj < 4; jjj++) {
                          auto _D6 = (((HermitianC || SymmetricC) && UpC != i * 16 + (ii * 4 + iii) <= j * 16 + (jj * 4 + jjj) ? i * 16 + (ii * 4 + iii) : j * 16 + (jj * 4 + jjj))) + (((HermitianC || SymmetricC) && UpC != i * 16 + (ii * 4 + iii) <= j * 16 + (jj * 4 + jjj) ? j * 16 + (jj * 4 + jjj) : i * 16 + (ii * 4 + iii))) * C_stride_1 - (C_min_1 * C_stride_1 + C_min_0);
                          auto _D7 = (i * 16 + (ii * 4 + iii) < C_extent_1 && beta != float_from_bits(0) && (j * 4 + jj) * 4 < C_extent_0 ? ((float *)C)[_D6] * beta : float_from_bits(0));
                          serializer_2_mem_channel[addr_temp] = _D7;
                          addr_temp = addr_temp + 1;
                        }
                      }
                    }
                  }
                }
              }
            }
            _halide_buffer_set_host_dirty(serializer_2_mem_channel_buffer, (bool)(ADD_UINT64_T_SUFFIX(1)));
          }
          halide_sycl_buffer_copy(serializer_2_mem_channel_buffer, 0, q_mem);

          kernels_used_to_measure_time.push_back(oneapi_kernel_events.size());
          // kernel_cLoader
          log("kernel kernel_cLoader");
          serializer_2_mem_channel = (float*)(((device_handle*) serializer_2_mem_channel_buffer->device)->mem);
          oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
            h.single_task<class kernel_cLoader_class>([=](){
              int addr_temp;
              addr_temp = 0;
              for (int i = 0; i < (C_extent_1 + 15) >> 4; i++) {
                for (int j = (HalfSpaceOut ? i : 0); j < (C_extent_0 + 15) / 16; j++) {
                  for (int iii = 0; iii < 4; iii++) {
                    for (int ii = 0; ii < 4; ii++) {
                      for (int jj = 0; jj < 4; jj++) {
                        cLoader_channel::template write<>(float4{
                          serializer_2_mem_channel[addr_temp * 4 + 0],
                          serializer_2_mem_channel[addr_temp * 4 + 1],
                          serializer_2_mem_channel[addr_temp * 4 + 2],
                          serializer_2_mem_channel[addr_temp * 4 + 3]
                        });
                        addr_temp = addr_temp + 1;
                      }
                    }
                  }
                }
              }
            }); //  h.single_task kernel_cLoader_class
          })); // q_kernel.submit
          kernels_used_to_measure_time.push_back(oneapi_kernel_events.size());
          // kernel_Out
          log("kernel kernel_Out");
          oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
            h.single_task<class kernel_Out_class>([=](){
              for (int i = 0; i < (C_extent_1 + 15) >> 4; i++) {
                for (int j = (HalfSpaceOut ? i : 0); j < (C_extent_0 + 15) / 16; j++) {
                  for (int iii = 0; iii < 4; iii++) {
                    for (int ii = 0; ii < 4; ii++) {
                      for (int jj = 0; jj < 4; jj++) {
                        float4 Add_shreg;
                        Add_shreg = cLoader_channel::template read<>() + Product_channel::template read<>() * alpha;
                        Out_channel::template write<>(Add_shreg);
                      }
                    }
                  }
                }
              }
            }); //  h.single_task kernel_Out_class
          })); // q_kernel.submit
          halide_buffer_t b3;
          struct halide_dimension_t s10[6] = {
            {0, 4, 1, 0},
            {0, 4, 4, 0},
            {0, 4, 16, 0},
            {0, 4, 64, 0},
            {0, serializer_1_j_extent_realized, 256, 0},
            {0, (C_extent_1 + 15) / 16, serializer_1_j_extent_realized * 256, 0},
          };
          struct halide_dimension_t s11[6] = {
            {0, 4, 1, 0},
            {0, 4, 4, 0},
            {0, 4, 16, 0},
            {0, 4, 64, 0},
            {0, serializer_1_j_extent_realized, 256, 0},
            {0, (C_extent_1 + 15) / 16, serializer_1_j_extent_realized * 256, 0},
          };
          struct halide_buffer_t * unloader_mem_channel_buffer = _halide_buffer_init(&b3, s10, (void *)((uint64_t)(ADD_UINT64_T_SUFFIX(0))), (uint64_t)(ADD_UINT64_T_SUFFIX(0)), (struct halide_device_interface_t *)((uint64_t)(ADD_UINT64_T_SUFFIX(0))), 2, 32, 6, s11, (uint64_t)(ADD_UINT64_T_SUFFIX(0)));
          int32_t halide_device_and_host_malloc_result = 0;
          halide_sycl_device_and_host_malloc(unloader_mem_channel_buffer, q_mem);
;
          {
            float *unloader_mem_channel = (float *)(_halide_buffer_get_host(unloader_mem_channel_buffer));
            if (!unloader_mem_channel)
            {
              log("Condition 'unloader_mem_channel' failed with error id_msg: None");
              assert(false);
            }
            halide_sycl_device_malloc(unloader_mem_channel_buffer, q_mem);

            kernels_used_to_measure_time.push_back(oneapi_kernel_events.size());
            // kernel_unloader
            log("kernel kernel_unloader");
            unloader_mem_channel = (float*)(((device_handle*) unloader_mem_channel_buffer->device)->mem);
            oneapi_kernel_events.push_back(q_kernel.submit([&](sycl::handler &h){
              h.single_task<class kernel_unloader_class>([=](){
                int addr_temp;
                addr_temp = 0;
                for (int i = 0; i < (C_extent_1 + 15) >> 4; i++) {
                  for (int j = (HalfSpaceOut ? i : 0); j < (C_extent_0 + 15) / 16; j++) {
                    for (int iii = 0; iii < 4; iii++) {
                      for (int ii = 0; ii < 4; ii++) {
                        for (int jj = 0; jj < 4; jj++) {
                          auto _D8 = Out_channel::template read<>();
                          Ppipe::write(_D8);
                          addr_temp = addr_temp + 1;
                        }
                      }
                    }
                  }
                }
              }); //  h.single_task kernel_unloader_class
            })); // q_kernel.submit
            oneapi_kernel_events.back().wait();
            halide_sycl_device_and_host_free(serializer_mem_channel_buffer, q_mem);

            halide_sycl_device_and_host_free(serializer_1_mem_channel_buffer, q_mem);

            halide_sycl_device_and_host_free(serializer_2_mem_channel_buffer, q_mem);

            halide_sycl_device_and_host_free(unloader_mem_channel_buffer, q_mem);
            return oneapi_kernel_events.back();
          serializer_2_mem_channel = NULL;
        }
        serializer_1_mem_channel = NULL;
      }
      serializer_mem_channel = NULL;
    }
  }
  if (oneapi_kernel_events.empty()) return sycl::event{};
  return oneapi_kernel_events.back();
}
} 

}
