#pragma once

#include "common.h"

class CudaTimer {
public:
    CudaTimer(cudaStream_t stream = nullptr) : m_stream(stream) {
        DEF_CHECK_CUDART_ERROR(cudaEventCreate(&m_start));
        DEF_CHECK(m_start);
        DEF_CHECK_CUDART_ERROR(cudaEventCreate(&m_end));
        DEF_CHECK(m_end);
    }

    ~CudaTimer() {
        if (m_start) {
            DEF_CHECK_CUDART_ERROR(cudaEventDestroy(m_start));
            m_start = nullptr;
        }

        if (m_end) {
            DEF_CHECK_CUDART_ERROR(cudaEventDestroy(m_end));
            m_end = nullptr;
        }
    }

    void start() {
        DEF_CHECK_CUDART_ERROR(cudaEventRecord(m_start, m_stream));
    }

    float end() {
        DEF_CHECK_CUDART_ERROR(cudaEventRecord(m_end, m_stream));
        DEF_CHECK_CUDART_ERROR(cudaEventSynchronize(m_end));
        DEF_CHECK_CUDART_ERROR(cudaEventElapsedTime(&m_elapsed_time, m_start, m_end));

        return m_elapsed_time;
    }

private:
    const cudaStream_t m_stream = nullptr;

    cudaEvent_t m_start = nullptr;
    cudaEvent_t m_end = nullptr;
    float m_elapsed_time = 0.0;

    DEF_DISALLOW_COPY_AND_ASSIGN(CudaTimer);
};
