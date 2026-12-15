#ifndef __GSPAR_INCLUDED__
#define __GSPAR_INCLUDED__

// ---------------------------------------------------------------------------
//  GSParLib Unified Header
//  Selects backend according to compile-time macro
// ---------------------------------------------------------------------------

// Enforce that only one backend is defined
#if (defined(GPU_BACKEND_CUDA) + defined(GPU_BACKEND_HIP_AMD) + defined(GPU_BACKEND_HIP_NVIDIA) + defined(GPU_BACKEND_HIP_INTEL) + defined(GPU_BACKEND_OPENCL)) > 1
#   error "Multiple GPU backends defined. Define only one of: GPU_BACKEND_CUDA, GPU_BACKEND_HIP_AMD, GPU_BACKEND_HIP_NVIDIA, GPU_BACKEND_HIP_INTEL, or GPU_BACKEND_OPENCL."
#endif

// ---------------------------------------------------------------------------
// CUDA Backend
// ---------------------------------------------------------------------------
#if defined(GPU_BACKEND_CUDA)
    #include "GSPar_CUDA.hpp"

// ---------------------------------------------------------------------------
// HIP Backend
// ---------------------------------------------------------------------------
#elif defined(GPU_BACKEND_HIP)
    #include "GSPar_HIP_AMD.hpp"

// ---------------------------------------------------------------------------
// HIP Backend
// ---------------------------------------------------------------------------
#elif defined(GPU_BACKEND_HIP_NVIDIA)
    #include "GSPar_HIP_NVIDIA.hpp"

// ---------------------------------------------------------------------------
// HIP Backend
// ---------------------------------------------------------------------------
#elif defined(GPU_BACKEND_HIP_INTEL)
    #include "GSPar_HIP_Intel.hpp"

// ---------------------------------------------------------------------------
// OpenCL Backend (default fallback)
// ---------------------------------------------------------------------------
#elif defined(GPU_BACKEND_OPENCL)
    #include "GSPar_OpenCL.hpp"

// ---------------------------------------------------------------------------
// Default fallback if no backend is defined
// ---------------------------------------------------------------------------
#else
#   warning "No GPU backend defined. Defaulting to OpenCL."
#   include "GSPar_OpenCL.hpp"
#endif

#endif // __GSPAR_INCLUDED__
