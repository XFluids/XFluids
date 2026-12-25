# // =======================================================
# #### libPoissonX integration (local external/libPoissonX or POISSONX_ROOT)
# // =======================================================
set(POISSONX_LOCAL_DIR "${CMAKE_SOURCE_DIR}/external/libPoissonX")
if(NOT POISSONX_ROOT)
  set(POISSONX_ROOT "/data2/libPoissonX" CACHE PATH "Path to libPoissonX root")
endif()

# Helper to auto-discover transitive backend libraries when linking a standalone libpoissonx.a
macro(_poissonx_find_backend_libs _out_libs)
  set(${_out_libs} "")
  # cuFFT / cudart
  find_library(_px_cufft cufft HINTS /usr/local/cuda/lib64 /usr/local/cuda/lib "$ENV{CUDA_HOME}/lib64")
  find_library(_px_cudart cudart HINTS /usr/local/cuda/lib64 /usr/local/cuda/lib "$ENV{CUDA_HOME}/lib64")
  if(_px_cufft)
    list(APPEND ${_out_libs} "${_px_cufft}")
    if(_px_cudart)
      list(APPEND ${_out_libs} "${_px_cudart}")
    endif()
  endif()
  # hipFFT / amdhip64
  find_library(_px_hipfft hipfft HINTS /opt/rocm/lib /opt/rocm/lib64 "$ENV{ROCM_PATH}/lib")
  find_library(_px_amdhip64 amdhip64 HINTS /opt/rocm/lib /opt/rocm/lib64 "$ENV{ROCM_PATH}/lib")
  if(_px_hipfft)
    list(APPEND ${_out_libs} "${_px_hipfft}")
    if(_px_amdhip64)
      list(APPEND ${_out_libs} "${_px_amdhip64}")
    endif()
  endif()
  # oneMKL (C DFTI or SYCL DFT)
  find_library(_px_mkl_rt mkl_rt HINTS /opt/intel/oneapi/mkl/latest/lib /opt/intel/oneapi/2025.1/lib "$ENV{MKLROOT}/lib")
  if(_px_mkl_rt)
    list(APPEND ${_out_libs} "${_px_mkl_rt}")
  endif()
  # FFTW3 + OpenMP
  find_library(_px_fftw3_omp fftw3_omp HINTS /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/lib)
  find_library(_px_fftw3f_omp fftw3f_omp HINTS /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/lib)
  find_library(_px_fftw3 fftw3 HINTS /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/lib)
  find_library(_px_fftw3f fftw3f HINTS /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/lib)
  foreach(_fl IN LISTS _px_fftw3_omp _px_fftw3f_omp _px_fftw3 _px_fftw3f)
    if(_fl)
      list(APPEND ${_out_libs} "${_fl}")
    endif()
  endforeach()
endmacro()

set(_px_found FALSE)

# 1. Prefer drop-in prebuilt archive under external/libPoissonX/
find_library(_px_local_lib NAMES poissonx libpoissonx.a
  HINTS "${POISSONX_LOCAL_DIR}/lib" "${POISSONX_LOCAL_DIR}"
  NO_DEFAULT_PATH)
find_path(_px_local_inc poissonx/poissonx.hpp
  HINTS "${POISSONX_LOCAL_DIR}/include" "${POISSONX_LOCAL_DIR}"
  NO_DEFAULT_PATH)

if(_px_local_lib AND _px_local_inc)
  message(STATUS "libPoissonX: Using local external/libPoissonX: ${_px_local_lib}")
  if(NOT TARGET PoissonX::poissonx)
    add_library(PoissonX::poissonx STATIC IMPORTED GLOBAL)
    set_target_properties(PoissonX::poissonx PROPERTIES
      IMPORTED_LOCATION "${_px_local_lib}"
      INTERFACE_INCLUDE_DIRECTORIES "${_px_local_inc}"
    )
    _poissonx_find_backend_libs(_px_deps)
    if(USE_MPI)
      set_property(TARGET PoissonX::poissonx APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS POISSONX_HAS_MPI=1)
      list(APPEND _px_deps ${MPI_CXX})
    endif()
    if(SYCL_COMPILE_SYSTEM STREQUAL "ACPP" AND TARGET AdaptiveCpp::acpp-rt)
      list(APPEND _px_deps AdaptiveCpp::acpp-rt)
    endif()
    set_target_properties(PoissonX::poissonx PROPERTIES INTERFACE_LINK_LIBRARIES "${_px_deps}")
  endif()
  set(_px_found TRUE)
endif()

# 2. Try CMake package config from POISSONX_ROOT/build or installed prefix
if(NOT _px_found)
  find_package(libPoissonX CONFIG QUIET
    HINTS
      "${POISSONX_ROOT}/build"
      "${POISSONX_ROOT}/lib/cmake/libPoissonX"
      "${POISSONX_ROOT}/lib64/cmake/libPoissonX")
  if(libPoissonX_FOUND AND TARGET PoissonX::poissonx)
    message(STATUS "libPoissonX: Found CMake package at ${libPoissonX_DIR}")
    set(_px_found TRUE)
  endif()
endif()

# 3. Fallback: direct prebuilt lib/libpoissonx.a + include/ under POISSONX_ROOT
if(NOT _px_found)
  find_library(_px_root_lib NAMES poissonx libpoissonx.a
    HINTS "${POISSONX_ROOT}/lib" "${POISSONX_ROOT}/build"
    NO_DEFAULT_PATH)
  find_path(_px_root_inc poissonx/poissonx.hpp
    HINTS "${POISSONX_ROOT}/include"
    NO_DEFAULT_PATH)
  if(_px_root_lib AND _px_root_inc)
    message(STATUS "libPoissonX: Using archive ${_px_root_lib} (inc: ${_px_root_inc})")
    if(NOT TARGET PoissonX::poissonx)
      add_library(PoissonX::poissonx STATIC IMPORTED GLOBAL)
      set_target_properties(PoissonX::poissonx PROPERTIES
        IMPORTED_LOCATION "${_px_root_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${_px_root_inc}"
      )
      _poissonx_find_backend_libs(_px_deps)
      if(USE_MPI)
        set_property(TARGET PoissonX::poissonx APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS POISSONX_HAS_MPI=1)
        list(APPEND _px_deps ${MPI_CXX})
      endif()
      if(SYCL_COMPILE_SYSTEM STREQUAL "ACPP" AND TARGET AdaptiveCpp::acpp-rt)
        list(APPEND _px_deps AdaptiveCpp::acpp-rt)
      endif()
      set_target_properties(PoissonX::poissonx PROPERTIES INTERFACE_LINK_LIBRARIES "${_px_deps}")
    endif()
    set(_px_found TRUE)
  endif()
endif()

if(NOT _px_found)
  message(FATAL_ERROR
    "libPoissonX not found! Please set -DPOISSONX_ROOT=/path/to/libPoissonX "
    "or place include/ and lib/libpoissonx.a under external/libPoissonX.")
endif()
