#pragma once
#pragma GCC system_header
// Compatibility shim for CUDA < 12.4 (EDG frontend) with GCC >= 13 libstdc++.
// GCC 13's preprocessor evaluates __has_builtin(...) to 1 for newer GCC 13 type-trait
// intrinsics (__is_convertible, __remove_reference, __reference_*_from_temporary, etc.)
// that nvcc's cudafe++/cicc frontend prior to CUDA 12.4 does not recognize.
// Disabling __has_builtin after <bits/c++config.h> selects libstdc++'s standard C++ fallbacks.
#include_next <bits/c++config.h>

#if defined(__CUDACC__) && defined(__cplusplus) && \
    defined(__GNUC__) && (__GNUC__ >= 13) && \
    (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ < 12 || \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ < 4))
#define __has_builtin(x) 0
#endif
