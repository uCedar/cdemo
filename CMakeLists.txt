cmake_minimum_required(VERSION 3.16)

project(flash-attention-v2 LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDA REQUIRED)

find_program(GPU_dev_info nvidia-smi)
if(NOT GPU_dev_info)
    message(FATAL_ERROR "GPU driver not found.")
endif()

find_program(NVCC nvcc)
if(NOT NVCC)
    message(FATAL_ERROR "NVCC not found. Please make sure CUDA Toolkit is installed.")
endif()

execute_process(COMMAND ${GPU_dev_info} OUTPUT_VARIABLE GPU_dev_version)
string(REGEX MATCH "H100" GPU_H100 ${GPU_dev_version})

execute_process(COMMAND ${NVCC} --version OUTPUT_VARIABLE NVCC_VERSION_OUTPUT)
string(REGEX MATCH "([0-9]+\\.[0-9]+)" NVCC_VERSION ${NVCC_VERSION_OUTPUT})

if(NOT NVCC_VERSION)
    message(FATAL_ERROR "Failed to determine NVCC version.")
endif()

if(GPU_H100 AND NVCC_VERSION GREATER_EQUAL 12)
    set(compute_capability "90a")
    add_definitions(-DHOPPER)
else()
    set(compute_capability "80")
endif()

message("compute_capability: ${compute_capability}")

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --use_fast_math -t 8 \
                    -gencode=arch=compute_${compute_capability},code=\\\"sm_${compute_capability},compute_${compute_capability}\\\" \
                    ")

find_package(gflags REQUIRED)


execute_process(
  COMMAND python -c "import os; import torch; print(os.path.dirname(torch.__file__))"
  OUTPUT_VARIABLE PYTORCH_ROOT
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
message("PYTORCH_ROOT: ${PYTORCH_ROOT}")
include_directories(${PYTORCH_ROOT}/include)


execute_process(
  COMMAND python -c "import torch;print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
message("TORCH_CMAKE_PREFIX_PATH: ${TORCH_CMAKE_PREFIX_PATH}")
# 将其添加到 CMAKE_PREFIX_PATH（保留已有值）
list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH}")

# ################ CUDA ################
find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)

include_directories("../csrc/cutlass/include")
include_directories("../csrc/flash_attn/src")

include_directories("./common")
include_directories(${CUDAToolkit_INCLUDE_DIRS})
include_directories(${CUDA_TOOLKIT_ROOT_DIR}/include)
link_directories(${CUDA_TOOLKIT_ROOT_DIR}/lib64)

message("CUDA_TOOLKIT_ROOT_DIR: ${CUDA_TOOLKIT_ROOT_DIR}")


if(compute_capability STREQUAL "90a")
    add_library(flash_attn SHARED
        ../csrc/flash_attn/src/flash_fwd_hdim128_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim128_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim128_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim128_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim192_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim192_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim192_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim192_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim256_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim256_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim256_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim256_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim32_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim32_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim32_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim32_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim64_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim64_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim64_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim64_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim96_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim96_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim96_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim96_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim128_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim128_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim128_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim128_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim192_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim192_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim192_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim192_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim256_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim256_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim256_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim256_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim32_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim32_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim32_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim32_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim64_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim64_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim64_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim64_fp16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim96_bf16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim96_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim96_fp16_causal_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_split_hdim96_fp16_sm80.cu

        ../hopper/flash_fwd_combine.cu
    )
else()
    add_library(flash_attn SHARED
        # ../csrc/flash_attn/src/flash_fwd_hdim128_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim128_bf16_sm80.cu
        ../csrc/flash_attn/src/flash_fwd_hdim128_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim128_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim192_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim192_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim192_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim192_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim256_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim256_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim256_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim256_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim32_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim32_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim32_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim32_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim64_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim64_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim64_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim64_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim96_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim96_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim96_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_hdim96_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim128_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim128_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim128_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim128_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim192_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim192_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim192_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim192_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim256_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim256_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim256_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim256_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim32_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim32_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim32_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim32_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim64_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim64_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim64_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim64_fp16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim96_bf16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim96_bf16_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim96_fp16_causal_sm80.cu
        # ../csrc/flash_attn/src/flash_fwd_split_hdim96_fp16_sm80.cu
    )
endif()

set_target_properties(flash_attn PROPERTIES CUDA_ARCHITECTURES "${compute_capability}")


add_executable(flash_attention_cdemo ./main.cpp)
target_link_libraries(flash_attention_cdemo flash_attn ${GFLAGS_LIBRARIES} ${TORCH_LIBRARIES})