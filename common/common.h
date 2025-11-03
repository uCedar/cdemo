#pragma once

#include "cuda_fp16.h"
#include "logging.h"
#include "util.h"

#define DEF_LIKELY(x) __builtin_expect(!!(x), 1)
#define DEF_UNLIKELY(x) __builtin_expect(!!(x), 0)

#define DEF_CHECK(x)                      \
    do {                                  \
        if (DEF_UNLIKELY(!(x))) {         \
            FLOG("Check failed: %s", #x); \
            exit(EXIT_FAILURE);           \
        }                                 \
    } while (0)

#define DEF_CHECK_EQ(x, y) DEF_CHECK((x) == (y))
#define DEF_CHECK_NE(x, y) DEF_CHECK((x) != (y))
#define DEF_CHECK_LE(x, y) DEF_CHECK((x) <= (y))
#define DEF_CHECK_LT(x, y) DEF_CHECK((x) < (y))
#define DEF_CHECK_GE(x, y) DEF_CHECK((x) >= (y))
#define DEF_CHECK_GT(x, y) DEF_CHECK((x) > (y))

#define DEF_DISALLOW_COPY_AND_ASSIGN(TypeName) \
    TypeName(const TypeName &) = delete;       \
    void operator=(const TypeName &) = delete

#define DEF_CHECK_CUDART_ERROR(_expr_)                                                            \
    do {                                                                                          \
        cudaError_t _ret_ = _expr_;                                                               \
        if (DEF_UNLIKELY(_ret_ != cudaSuccess)) {                                                 \
            const char *_err_str_ = cudaGetErrorName(_ret_);                                      \
            int _rt_version_ = 0;                                                                 \
            cudaRuntimeGetVersion(&_rt_version_);                                                 \
            int _driver_version_ = 0;                                                             \
            cudaDriverGetVersion(&_driver_version_);                                              \
            FLOG("CUDA Runtime API error = %04d \"%s\", runtime version: %d, driver version: %d", \
                 static_cast<int>(_ret_), _err_str_, _rt_version_, _driver_version_);             \
            exit(EXIT_FAILURE);                                                                   \
        }                                                                                         \
    } while (0)

#define DEF_UNUSED(x) (void)(x)
