#include "BCs_block.h"
#include "BCs_kernels.hpp"

float FluidBoundaryCondition(sycl::queue &q, Setup setup, BConditions BCs[6], real_t *d_UI
#if defined(USE_MPI) && MPI_TIMING_DETAIL
							 , double *dir_time, double *dir_bytes, double *face_time, double *face_bytes,
							 double *sync_wait_time, double *pre_mpi_sync_wait_time,
							 double *post_mpi_sync_wait_time
#endif
							 )
{
	Block bl = setup.BlSz;
#if defined(USE_MPI) && MPI_TIMING_DETAIL
	if (dir_time)
		for (int d = 0; d < 3; ++d) dir_time[d] = 0.0;
	if (dir_bytes)
		for (int d = 0; d < 3; ++d) dir_bytes[d] = 0.0;
	if (face_time)
		for (int f = 0; f < 6; ++f) face_time[f] = 0.0;
	if (face_bytes)
		for (int f = 0; f < 6; ++f) face_bytes[f] = 0.0;
	if (sync_wait_time) *sync_wait_time = 0.0;
	if (pre_mpi_sync_wait_time) *pre_mpi_sync_wait_time = 0.0;
	if (post_mpi_sync_wait_time) *post_mpi_sync_wait_time = 0.0;
#endif
#if USE_MPI
	MpiTrans Trans = *(setup.mpiTrans);
// =======================================================
#ifdef EXPLICIT_ALLOC
	// =======================================================
	real_t *ptr_TransBufSend_xmin = Trans.d_mpiData.TransBufSend_xmin;
	real_t *ptr_TransBufSend_xmax = Trans.d_mpiData.TransBufSend_xmax;
	real_t *ptr_TransBufRecv_xmin = Trans.d_mpiData.TransBufRecv_xmin;
	real_t *ptr_TransBufRecv_xmax = Trans.d_mpiData.TransBufRecv_xmax;

	real_t *ptr_TransBufSend_ymin = Trans.d_mpiData.TransBufSend_ymin;
	real_t *ptr_TransBufSend_ymax = Trans.d_mpiData.TransBufSend_ymax;
	real_t *ptr_TransBufRecv_ymin = Trans.d_mpiData.TransBufRecv_ymin;
	real_t *ptr_TransBufRecv_ymax = Trans.d_mpiData.TransBufRecv_ymax;

	real_t *ptr_TransBufSend_zmin = Trans.d_mpiData.TransBufSend_zmin;
	real_t *ptr_TransBufSend_zmax = Trans.d_mpiData.TransBufSend_zmax;
	real_t *ptr_TransBufRecv_zmin = Trans.d_mpiData.TransBufRecv_zmin;
	real_t *ptr_TransBufRecv_zmax = Trans.d_mpiData.TransBufRecv_zmax;
	// =======================================================
#else
	// =======================================================
#define ptr_TransBufSend_xmin Trans.d_mpiData->TransBufSend_xmin
#define ptr_TransBufSend_xmax Trans.d_mpiData->TransBufSend_xmax
#define ptr_TransBufRecv_xmin Trans.d_mpiData->TransBufRecv_xmin
#define ptr_TransBufRecv_xmax Trans.d_mpiData->TransBufRecv_xmax

#define ptr_TransBufSend_ymin Trans.d_mpiData->TransBufSend_ymin
#define ptr_TransBufSend_ymax Trans.d_mpiData->TransBufSend_ymax
#define ptr_TransBufRecv_ymin Trans.d_mpiData->TransBufRecv_ymin
#define ptr_TransBufRecv_ymax Trans.d_mpiData->TransBufRecv_ymax

#define ptr_TransBufSend_zmin Trans.d_mpiData->TransBufSend_zmin
#define ptr_TransBufSend_zmax Trans.d_mpiData->TransBufSend_zmax
#define ptr_TransBufRecv_zmin Trans.d_mpiData->TransBufRecv_zmin
#define ptr_TransBufRecv_zmax Trans.d_mpiData->TransBufRecv_zmax
	// =======================================================
#endif // end EXPLICIT_ALLOC
// =======================================================
#endif // end USE_MPI

	float duration = 0.0f;
#if defined(USE_MPI) && MPI_TIMING_DETAIL
	if (sync_wait_time) *sync_wait_time = 0.0;
#endif

	// =======================================================
	// Phase 1: Pack all directions (submit GPU kernels, no wait between)
	// =======================================================
#if USE_MPI
	if (Trans.nProcs > 1)
	{
#endif // USE_MPI
	if (bl.DimX
#if USE_MPI
		&& (Trans.neighborsBC[XMIN] == BC_COPY || Trans.neighborsBC[XMAX] == BC_COPY)
#endif
	)
	{
		auto local_ndrange_x = sycl::range<3>(bl.Bwidth_X, bl.dim_block_y, bl.dim_block_z);
		auto global_ndrange_x = sycl::range<3>(bl.Bwidth_X,
											   (bl.Ymax + local_ndrange_x[1] - 1) / local_ndrange_x[1] * local_ndrange_x[1],
											   (bl.Zmax + local_ndrange_x[2] - 1) / local_ndrange_x[2] * local_ndrange_x[2]);
#if USE_MPI
		q.submit([&](sycl::handler &h)
				 { h.parallel_for(sycl::nd_range<3>(global_ndrange_x, local_ndrange_x), [=](sycl::nd_item<3> index)
								  {
									  int i0 = index.get_global_id(0) + 0;
									  int i1 = index.get_global_id(0) + bl.Xmax - bl.Bwidth_X;
									  int j = index.get_global_id(1);
									  int k = index.get_global_id(2);
									  FluidMpiCopyKernelX(i0, j, k, bl, ptr_TransBufSend_xmin, d_UI, 0, -bl.Bwidth_X, BorToBuf);
									  FluidMpiCopyKernelX(i1, j, k, bl, ptr_TransBufSend_xmax, d_UI, bl.Xmax - bl.Bwidth_X, bl.Bwidth_X, BorToBuf);
								  }); });
#endif // USE_MPI
	}

	if (bl.DimY
#if USE_MPI
		&& (Trans.neighborsBC[YMIN] == BC_COPY || Trans.neighborsBC[YMAX] == BC_COPY)
#endif
	)
	{
		auto local_ndrange_y = sycl::range<3>(bl.dim_block_x, bl.Bwidth_Y, bl.dim_block_z);
		auto global_ndrange_y = sycl::range<3>((bl.Xmax + local_ndrange_y[0] - 1) / local_ndrange_y[0] * local_ndrange_y[0],
											   bl.Bwidth_Y,
											   (bl.Zmax + local_ndrange_y[2] - 1) / local_ndrange_y[2] * local_ndrange_y[2]);
#if USE_MPI
		q.submit([&](sycl::handler &h)
				 { h.parallel_for(sycl::nd_range<3>(global_ndrange_y, local_ndrange_y), [=](sycl::nd_item<3> index)
								  {
									  int i = index.get_global_id(0);
									  int j0 = index.get_global_id(1) + 0;
									  int j1 = index.get_global_id(1) + bl.Ymax - bl.Bwidth_Y;
									  int k = index.get_global_id(2);
									  FluidMpiCopyKernelY(i, j0, k, bl, ptr_TransBufSend_ymin, d_UI, 0, -bl.Bwidth_Y, BorToBuf);
									  FluidMpiCopyKernelY(i, j1, k, bl, ptr_TransBufSend_ymax, d_UI, bl.Ymax - bl.Bwidth_Y, bl.Bwidth_Y, BorToBuf);
								  }); });
#endif // USE_MPI
	}

	if (bl.DimZ
#if USE_MPI
		&& (Trans.neighborsBC[ZMIN] == BC_COPY || Trans.neighborsBC[ZMAX] == BC_COPY)
#endif
	)
	{
		auto local_ndrange_z = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.Bwidth_Z);
		auto global_ndrange_z = sycl::range<3>((bl.Xmax + local_ndrange_z[0] - 1) / local_ndrange_z[0] * local_ndrange_z[0],
											   (bl.Ymax + local_ndrange_z[1] - 1) / local_ndrange_z[1] * local_ndrange_z[1],
											   bl.Bwidth_Z);
#if USE_MPI
		q.submit([&](sycl::handler &h)
				 { h.parallel_for(sycl::nd_range<3>(global_ndrange_z, local_ndrange_z), [=](sycl::nd_item<3> index)
								  {
									  int i = index.get_global_id(0);
									  int j = index.get_global_id(1);
									  int k0 = index.get_global_id(2) + 0;
									  int k1 = index.get_global_id(2) + bl.Zmax - bl.Bwidth_Z;
									  FluidMpiCopyKernelZ(i, j, k0, bl, ptr_TransBufSend_zmin, d_UI, 0, -bl.Bwidth_Z, BorToBuf);
									  FluidMpiCopyKernelZ(i, j, k1, bl, ptr_TransBufSend_zmax, d_UI, bl.Zmax - bl.Bwidth_Z, bl.Bwidth_Z, BorToBuf);
								  }); });
#endif // USE_MPI
	}
#if USE_MPI
	} // end if (Trans.nProcs > 1)
#endif // USE_MPI

#if USE_MPI
	if (Trans.nProcs > 1)
	{
		// Wait for all pack kernels to complete
		q.wait();

		// =======================================================
		// Phase 2: Non-blocking MPI for all directions simultaneously
		// =======================================================
#if MPI_TIMING_DETAIL
		double pre_mpi_sync_wait_local = 0.0;
		double mpi_sync_start = MPI_Wtime();
#endif
		Trans.communicator->synchronize();
#if MPI_TIMING_DETAIL
		pre_mpi_sync_wait_local += MPI_Wtime() - mpi_sync_start;
		double pair_sync_wait_local = 0.0;
		double post_sync_wait_local = 0.0;
		Trans.MpiTransBufAll(q, dir_time, dir_bytes, face_time, face_bytes,
		                     &pair_sync_wait_local, &post_sync_wait_local);
		if (sync_wait_time) *sync_wait_time += pair_sync_wait_local;
		if (pre_mpi_sync_wait_time) *pre_mpi_sync_wait_time += pre_mpi_sync_wait_local;
		if (post_mpi_sync_wait_time) *post_mpi_sync_wait_time += post_sync_wait_local;
		if (dir_time)
			duration = static_cast<float>(dir_time[0] + dir_time[1] + dir_time[2]);
#else
		Trans.MpiTransBufAll(q);
#endif
	}
#endif // USE_MPI

	// =======================================================
	// Phase 3: Unpack all directions (submit GPU kernels, single wait at end)
	// =======================================================
	if (bl.DimX)
	{
		auto local_ndrange_x = sycl::range<3>(bl.Bwidth_X, bl.dim_block_y, bl.dim_block_z);
		auto global_ndrange_x = sycl::range<3>(bl.Bwidth_X,
											   (bl.Ymax + local_ndrange_x[1] - 1) / local_ndrange_x[1] * local_ndrange_x[1],
											   (bl.Zmax + local_ndrange_x[2] - 1) / local_ndrange_x[2] * local_ndrange_x[2]);
		BConditions BC0 = BCs[0], BC1 = BCs[1];
		q.submit([&](sycl::handler &h)
				 { h.parallel_for(
					   sycl::nd_range<3>(global_ndrange_x, local_ndrange_x), [=](sycl::nd_item<3> index)
					   {
						   int i0 = index.get_global_id(0) + 0;
						   int i1 = index.get_global_id(0) + bl.Xmax - bl.Bwidth_X;
						   int j = index.get_global_id(1);
						   int k = index.get_global_id(2);
#if USE_MPI
						   if (Trans.neighborsBC[XMIN] == BC_COPY)
							   FluidMpiCopyKernelX(i0, j, k, bl, ptr_TransBufRecv_xmin, d_UI, 0, -bl.Bwidth_X, BufToBC);
						   else
#endif // USE_MPI
							   FluidBCKernelX(i0, j, k, bl, BC0, d_UI, 0, bl.Bwidth_X, 1);
#if USE_MPI
						   if (Trans.neighborsBC[XMAX] == BC_COPY)
							   FluidMpiCopyKernelX(i1, j, k, bl, ptr_TransBufRecv_xmax, d_UI, bl.Xmax - bl.Bwidth_X, bl.Bwidth_X, BufToBC);
						   else
#endif // USE_MPI
							   FluidBCKernelX(i1, j, k, bl, BC1, d_UI, bl.X_inner, bl.Xmax - bl.Bwidth_X - 1, -1); }); });
	}

	if (bl.DimY)
	{
		auto local_ndrange_y = sycl::range<3>(bl.dim_block_x, bl.Bwidth_Y, bl.dim_block_z);
		auto global_ndrange_y = sycl::range<3>((bl.Xmax + local_ndrange_y[0] - 1) / local_ndrange_y[0] * local_ndrange_y[0],
											   bl.Bwidth_Y,
											   (bl.Zmax + local_ndrange_y[2] - 1) / local_ndrange_y[2] * local_ndrange_y[2]);
		BConditions BC2 = BCs[2], BC3 = BCs[3];
		q.submit([&](sycl::handler &h)
				 { h.parallel_for(
					   sycl::nd_range<3>(global_ndrange_y, local_ndrange_y), [=](sycl::nd_item<3> index)
					   {
									  int i = index.get_global_id(0);
									  int j0 = index.get_global_id(1) + 0;
									  int j1 = index.get_global_id(1) + bl.Ymax - bl.Bwidth_Y;
									  int k = index.get_global_id(2);
#if USE_MPI
									  if (Trans.neighborsBC[YMIN] == BC_COPY)
										  FluidMpiCopyKernelY(i, j0, k, bl, ptr_TransBufRecv_ymin, d_UI, 0, -bl.Bwidth_Y, BufToBC);
									  else
#endif // USE_MPI
										  FluidBCKernelY(i, j0, k, bl, BC2, d_UI, 0, bl.Bwidth_Y, 1);
#if USE_MPI
									  if (Trans.neighborsBC[YMAX] == BC_COPY)
										  FluidMpiCopyKernelY(i, j1, k, bl, ptr_TransBufRecv_ymax, d_UI, bl.Ymax - bl.Bwidth_Y, bl.Bwidth_Y, BufToBC);
									  else
#endif // USE_MPI
										  FluidBCKernelY(i, j1, k, bl, BC3, d_UI, bl.Y_inner, bl.Ymax - bl.Bwidth_Y - 1, -1); }); });
	}

	if (bl.DimZ)
	{
		auto local_ndrange_z = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.Bwidth_Z);
		auto global_ndrange_z = sycl::range<3>((bl.Xmax + local_ndrange_z[0] - 1) / local_ndrange_z[0] * local_ndrange_z[0],
											   (bl.Ymax + local_ndrange_z[1] - 1) / local_ndrange_z[1] * local_ndrange_z[1],
											   bl.Bwidth_Z);
		BConditions BC4 = BCs[4], BC5 = BCs[5];
		q.submit([&](sycl::handler &h)
				 { h.parallel_for(
					   sycl::nd_range<3>(global_ndrange_z, local_ndrange_z), [=](sycl::nd_item<3> index)
					   {
						   int i = index.get_global_id(0);
						   int j = index.get_global_id(1);
						   int k0 = index.get_global_id(2) + 0;
						   int k1 = index.get_global_id(2) + bl.Zmax - bl.Bwidth_Z;
#if USE_MPI
						   if (Trans.neighborsBC[ZMIN] == BC_COPY)
							   FluidMpiCopyKernelZ(i, j, k0, bl, ptr_TransBufRecv_zmin, d_UI, 0, -bl.Bwidth_Z, BufToBC);
						   else
#endif // USE_MPI
							   FluidBCKernelZ(i, j, k0, bl, BC4, d_UI, 0, bl.Bwidth_Z, 1);
#if USE_MPI
						   if (Trans.neighborsBC[ZMAX] == BC_COPY)
							   FluidMpiCopyKernelZ(i, j, k1, bl, ptr_TransBufRecv_zmax, d_UI, bl.Zmax - bl.Bwidth_Z, bl.Bwidth_Z, BufToBC);
						   else
#endif
							   FluidBCKernelZ(i, j, k1, bl, BC5, d_UI, bl.Z_inner, bl.Zmax - bl.Bwidth_Z - 1, -1); }); });
	}

	q.wait();

	return duration;
}
