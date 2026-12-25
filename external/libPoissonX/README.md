# libPoissonX Integration in XFluids

`cmake/init_poissonx.cmake` locates `libPoissonX` in the following priority order:
1. Local drop-in prebuilt archive under this directory:
   - `external/libPoissonX/include/poissonx/poissonx.hpp`
   - `external/libPoissonX/lib/libpoissonx.a` (or `external/libPoissonX/libpoissonx.a`)
2. CMake package config under `${POISSONX_ROOT}/build` or `${POISSONX_ROOT}/lib/cmake/libPoissonX` (default `POISSONX_ROOT=/data2/libPoissonX`).
3. Direct archive `${POISSONX_ROOT}/lib/libpoissonx.a` + `${POISSONX_ROOT}/include`.

Example configure for XFluids incompressible mode:
```bash
cmake -S /data2/XFluids -B /data2/XFluids/build_incomp \
  -DINCOMPRESSIBLE=ON -DINIT_SAMPLE=incomp-tgv3d \
  -DPOISSONX_ROOT=/data2/libPoissonX \
  -DUSE_MPI=ON
```
