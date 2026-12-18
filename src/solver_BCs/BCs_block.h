#pragma once

#include "../read_ini/setupini.h"

float FluidBoundaryCondition(sycl::queue &q, Setup setup, BConditions BCs[6], real_t *d_UI
#if defined(USE_MPI) && MPI_TIMING_DETAIL
                             , double *dir_time = nullptr, double *dir_bytes = nullptr,
                             double *face_time = nullptr, double *face_bytes = nullptr,
                             double *sync_wait_time = nullptr,
                             double *pre_mpi_sync_wait_time = nullptr,
                             double *post_mpi_sync_wait_time = nullptr
#endif
                             );
