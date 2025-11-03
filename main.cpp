#include "common/cuda_timer.h"
#include "common/tensor.h"

#include "cutlass/cutlass.h"
#include <cutlass/numeric_types.h>
#include "../csrc/flash_attn/src/flash.h"
#include "../csrc/flash_attn/src/static_switch.h"


using namespace FLASH_NAMESPACE;
// namespace FLASH_NAMESPACE {

void set_params_fprop(Flash_fwd_params &params,
                      // sizes
                      const size_t b,
                      const size_t seqlen_q,
                      const size_t seqlen_k,
                      const size_t seqlen_q_rounded,
                      const size_t seqlen_k_rounded,
                      const size_t h,
                      const size_t h_k,
                      const size_t d,
                      const size_t d_rounded,
                      // device pointers
                      void *q,
                      void *k,
                      void *v,
                      void *out,
                      void *cu_seqlens_q_d,
                      void *cu_seqlens_k_d,
                      void *seqused_k,
                      void *p_d,
                      void *softmax_lse_d,
                      float p_dropout,
                      float softmax_scale,
                      int window_size_left,
                      int window_size_right,
                      const float softcap,
                      bool seqlenq_ngroups_swapped=false,
                      const bool unpadded_lse=false) {

    // Reset the parameters
    params = {};

    params.is_bf16 = false;

    // Set the pointers and strides.
    params.q_ptr = q;
    params.k_ptr = k;
    params.v_ptr = v;
    // All stride are in elements, not bytes.
    params.q_row_stride = h * d;
    params.k_row_stride = h_k * d;
    params.v_row_stride = h_k * d;
    params.q_head_stride = d;
    params.k_head_stride = d;
    params.v_head_stride = d;
    params.o_ptr = out;
    params.o_row_stride = h * d;
    params.o_head_stride = d;
    
    DEF_CHECK(cu_seqlens_q_d);
    DEF_CHECK(cu_seqlens_k_d);
    params.cu_seqlens_q = static_cast<int *>(cu_seqlens_q_d);
    params.cu_seqlens_k = static_cast<int *>(cu_seqlens_k_d);
    params.seqused_k = static_cast<int *>(seqused_k);

    // P = softmax(QK^T)
    params.p_ptr = p_d;

    // Softmax sum
    params.softmax_lse_ptr = softmax_lse_d;

    // Set the dimensions.
    DEF_CHECK_EQ(h % h_k, 0);
    params.b = b;
    params.h = h;
    params.h_k = h_k;
    params.h_h_k_ratio = h / h_k;
    params.seqlen_q = seqlen_q; // max sequence length of Q
    params.seqlen_k = seqlen_k; // max sequence length of K
    params.seqlen_q_rounded = seqlen_q_rounded; // rounded up to multiple of 32
    params.seqlen_k_rounded = seqlen_k_rounded; // rounded up to multiple of 32
    params.d = d;
    params.d_rounded = d_rounded;

    // Set the different scale values.
    if (softcap > 0.0) {
        params.softcap = softmax_scale / softcap;
        params.scale_softmax = softcap;
        params.scale_softmax_log2 = softcap * M_LOG2E;
    } else{
        // Remove potential NaN
        params.softcap = 0.0;
        params.scale_softmax = softmax_scale;
        params.scale_softmax_log2 = softmax_scale * M_LOG2E;
    }

    // Set this to probability of keeping an element to simplify things.
    params.p_dropout = 1.f - p_dropout;
    // Convert p from float to int so we don't have to convert the random uint to float to compare.
    // [Minor] We want to round down since when we do the comparison we use <= instead of <
    // params.p_dropout_in_uint = uint32_t(std::floor(params.p_dropout * 4294967295.0));
    // params.p_dropout_in_uint16_t = uint16_t(std::floor(params.p_dropout * 65535.0));
    params.p_dropout_in_uint8_t = uint8_t(std::floor(params.p_dropout * 255.0));
    params.rp_dropout = 1.f / params.p_dropout;
    params.scale_softmax_rp_dropout = params.rp_dropout * params.scale_softmax;
    DEF_CHECK(p_dropout < 1.f);

    // Causal is the special case where window_size_right == 0 and window_size_left < 0.
    // Local is the more general case where window_size_right >= 0 or window_size_left >= 0.
    params.is_causal = window_size_left < 0 && window_size_right == 0;

    if (window_size_left < 0 && window_size_right >= 0) { window_size_left = seqlen_k; }
    if (window_size_left >= 0 && window_size_right < 0) { window_size_right = seqlen_k; }
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;

    params.is_seqlens_k_cumulative = true;
    params.unpadded_lse = unpadded_lse;
    params.seqlenq_ngroups_swapped = seqlenq_ngroups_swapped;
}




void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream, bool force_split_kernel=false) {
    using elem_type = cutlass::half_t;
    constexpr static int kHeadDim = 128;
    constexpr static bool Is_causal = true;
    run_mha_fwd_<elem_type, kHeadDim, Is_causal>(params, stream);
    // FP16_SWITCH(!params.is_bf16, [&] {
    //     HEADDIM_SWITCH(params.d, [&] {
    //         BOOL_SWITCH(params.is_causal, Is_causal, [&] {
    //             if (params.num_splits <= 1 && !force_split_kernel) {  // If we don't set it num_splits == 0
    //                 run_mha_fwd_<elem_type, kHeadDim, Is_causal>(params, stream);
    //             } else {
    //                 run_mha_fwd_splitkv_dispatch<elem_type, kHeadDim, Is_causal>(params, stream);
    //             }
    //         });
    //     });
    // });
}


void flash_attn_v2(void *q, 
                   void *k, 
                   void *v, 
                   void *o, 
                   void *lse, 
                   int *cu_seq_q, 
                   int *cu_seq_k, 
                   size_t total_q, 
                   size_t max_seq_q,
                   size_t max_seq_k, 
                   size_t batch, 
                   size_t head_q, 
                   size_t head_k, 
                   size_t head_size, 
                   bool is_causal,
                   int num_splits, 
                   bool is_alibi, 
                   const float softcap, 
                   cudaStream_t stream
                   ) {
    
    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    const int head_size_rounded = round_multiple(head_size, head_size <= 128 ? 32 : 64);
    const int seqlen_q_rounded = round_multiple(max_seq_q, 128);
    const int seqlen_k_rounded = round_multiple(max_seq_k, 128);                
    Flash_fwd_params params;
    set_params_fprop(params,
                     batch,
                     max_seq_q,
                     max_seq_k,
                     seqlen_q_rounded,
                     seqlen_k_rounded,
                     head_q,
                     head_k,
                     head_size,
                     head_size_rounded,
                     // device pointers
                     q,
                     k,
                     v,
                     o,
                     cu_seq_q,
                     cu_seq_k,
                     nullptr, // seqused_k
                     nullptr, // return_softmax ? p.data_ptr() : nullptr,
                     lse,
                     0.0f, // p_dropout
                     1.0f / sqrtf(static_cast<float>(head_size)), // softmax_scale
                     is_causal ? -1 : 0, // window_size_left
                     is_causal ? 0 : -1, // window_size_right
                     softcap,
                     false, // seqlenq_ngroups_swapped
                     true // unpadded_lse
                ); 
    params.total_q = total_q;
    params.page_block_size = 1;
    params.alibi_slopes_ptr = nullptr;

    bool paged_KV = false;
    run_mha_fwd(params, stream, paged_KV);
}


void get_cu_seq(Tensor<int> *cu_seq, size_t seq, bool is_seq_q = false, bool is_hybrid = false,
                size_t prefill_batch = 0, size_t decoding_batch = 0) {
    size_t batch = cu_seq->getShape()[0] - 1;
    int *cu_seq_ptr = cu_seq->getHostPtr();
    if (is_hybrid && is_seq_q) {
        DEF_CHECK_EQ(batch, prefill_batch + decoding_batch);
        for (size_t i = 0; i < decoding_batch + 1; ++i) {
            cu_seq_ptr[i] = i;
        }
        for (size_t i = 1; i < prefill_batch + 1; ++i) {
            cu_seq_ptr[decoding_batch + i] = cu_seq_ptr[decoding_batch] + i * seq;
        }
    } else {
        for (size_t i = 0; i < batch + 1; ++i) {
            cu_seq_ptr[i] = i * seq;
        }
    }
}

int main(int argc, char const *argv[])
{
    int gpu_rank = 0;
    DEF_CHECK_CUDART_ERROR(cudaSetDevice(gpu_rank));
    cudaDeviceProp dev_prop;
    DEF_CHECK_CUDART_ERROR(cudaGetDeviceProperties(&dev_prop, gpu_rank));

    const size_t batch_size = 2;
    const size_t seq_q = 256;
    const size_t seq_k = 256;
    const size_t head_q = 32;
    const size_t head_k = 32;
    const size_t head_size = 128;

    bool is_causal = true;
    bool is_hybrid = false;
    bool is_alibi = false;
    int num_splits = 1;
    float softcap = 20.0f;
    size_t total_q = 0;
    size_t total_k = 0; 
    size_t prefill_batch = 0;
    size_t decoding_batch = 0;
    if (is_hybrid) {
        DEF_CHECK_EQ(batch_size, prefill_batch + decoding_batch);
        total_q = prefill_batch * seq_q + decoding_batch;
    } else {
        total_q = batch_size * seq_q;
    }
    total_k = batch_size * seq_k;


    std::shared_ptr<Tensor<half>> q_tensor = nullptr;  // total_q * head_q * head_size
    std::shared_ptr<Tensor<half>> k_tensor = nullptr;  // total_k * head_k * head_size
    std::shared_ptr<Tensor<half>> v_tensor = nullptr;  // total_k * head_k * head_size
    std::shared_ptr<Tensor<half>> o_tensor = nullptr;  // total_q * head_q * head_size
    std::shared_ptr<Tensor<float>> lse_tensor = nullptr;  // total_q * head_q * head_size
    q_tensor = std::make_shared<Tensor<half>>(std::vector<size_t>{total_q, head_q, head_size}, "Tensor Q");
    DEF_CHECK(q_tensor);
    k_tensor = std::make_shared<Tensor<half>>(std::vector<size_t>{total_k, head_k, head_size}, "Tensor K");
    DEF_CHECK(k_tensor);
    v_tensor = std::make_shared<Tensor<half>>(std::vector<size_t>{total_k, head_k, head_size}, "Tensor V");
    DEF_CHECK(v_tensor);
    o_tensor = std::make_shared<Tensor<half>>(std::vector<size_t>{total_q, head_q, head_size}, "Tensor O");
    DEF_CHECK(o_tensor);
    lse_tensor = std::make_shared<Tensor<float>>(std::vector<size_t>{total_q, head_q}, "Tensor LSE");
    DEF_CHECK(lse_tensor);
    std::shared_ptr<Tensor<int>> cu_seq_q = nullptr;
    std::shared_ptr<Tensor<int>> cu_seq_k = nullptr;
    cu_seq_q = std::make_shared<Tensor<int>>(std::vector<size_t>{batch_size + 1}, "Tensor cu_seq_q");
    DEF_CHECK(cu_seq_q);
    cu_seq_k = std::make_shared<Tensor<int>>(std::vector<size_t>{batch_size + 1}, "Tensor cu_seq_k");
    DEF_CHECK(cu_seq_q);

    get_cu_seq(cu_seq_q.get(), seq_q, true, is_hybrid, prefill_batch, decoding_batch);
    cu_seq_q->moveToDevice();
    get_cu_seq(cu_seq_k.get(), seq_k);
    cu_seq_k->moveToDevice();


    int iterations = 10;
    cudaStream_t stream = nullptr;
    std::shared_ptr<CudaTimer> cuda_timer = std::make_shared<CudaTimer>(stream);
    DEF_CHECK(cuda_timer);
    

    cuda_timer->start();
    for (size_t i = 0; i < iterations; ++i) {
        flash_attn_v2(
            reinterpret_cast<void *>(q_tensor->getDevPtr()), 
            reinterpret_cast<void *>(k_tensor->getDevPtr()),
            reinterpret_cast<void *>(v_tensor->getDevPtr()), 
            reinterpret_cast<void *>(o_tensor->getDevPtr()),
            reinterpret_cast<void *>(lse_tensor->getDevPtr()),
            cu_seq_q->getDevPtr(),
            cu_seq_k->getDevPtr(), 
            total_q, 
            seq_q, 
            seq_k, 
            batch_size, 
            head_q,
            head_k, 
            head_size, 
            is_causal, 
            num_splits, 
            is_alibi,
            softcap, 
            stream
        );
    }

    double cuda_time = static_cast<double>(cuda_timer->end()) / static_cast<double>(iterations);
    FLOG("run time: %.3f ms", cuda_time);

    return 0;
}
// }

