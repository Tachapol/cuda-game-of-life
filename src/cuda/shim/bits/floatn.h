#pragma once
// Compatibility shim for CUDA < 12.4 (EDG frontend) with GCC >= 13 and glibc >= 2.38
// (e.g., Ubuntu 24.04 nodes running CUDA 12.2). glibc's <bits/floatn.h> skips typedefs
// for _Float32/_Float64/_Float128/_Float32x/_Float64x in C++ when __GNUC__ >= 13,
// assuming builtin types that nvcc's cudafe++/cicc frontend lacks prior to CUDA 12.4.
#include_next <bits/floatn.h>

#if defined(__CUDACC__) && defined(__cplusplus) && \
    defined(__GNUC__) && (__GNUC__ >= 13) && \
    (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ < 12 || \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ < 4))
#undef __HAVE_FLOAT16
#define __HAVE_FLOAT16 0
#undef __HAVE_FLOAT32
#define __HAVE_FLOAT32 0
#undef __HAVE_FLOAT64
#define __HAVE_FLOAT64 0
#undef __HAVE_FLOAT128
#define __HAVE_FLOAT128 0
#undef __HAVE_FLOAT32X
#define __HAVE_FLOAT32X 0
#undef __HAVE_FLOAT64X
#define __HAVE_FLOAT64X 0
#undef __HAVE_FLOAT128X
#define __HAVE_FLOAT128X 0
#undef __HAVE_DISTINCT_FLOAT16
#define __HAVE_DISTINCT_FLOAT16 0
#undef __HAVE_DISTINCT_FLOAT32
#define __HAVE_DISTINCT_FLOAT32 0
#undef __HAVE_DISTINCT_FLOAT64
#define __HAVE_DISTINCT_FLOAT64 0
#undef __HAVE_DISTINCT_FLOAT128
#define __HAVE_DISTINCT_FLOAT128 0
#undef __HAVE_DISTINCT_FLOAT32X
#define __HAVE_DISTINCT_FLOAT32X 0
#undef __HAVE_DISTINCT_FLOAT64X
#define __HAVE_DISTINCT_FLOAT64X 0
#undef __HAVE_DISTINCT_FLOAT128X
#define __HAVE_DISTINCT_FLOAT128X 0
#undef __HAVE_FLOAT128_UNLIKE_LDBL
#define __HAVE_FLOAT128_UNLIKE_LDBL 0
#endif
