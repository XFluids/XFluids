#pragma once

#include <iomanip>
#include <iostream>
#include <vector>
#include "Eigen_value.hpp"
#include "Reconstruction_kernels.hpp"
#include "../viscosity/Visc_block.hpp"
#include "PositivityPreserving_kernels.hpp"
#include "../../solver_UpdateStates/UpdateStates_block.h"

std::vector<float> GetLU(sycl::queue &q, Setup &setup, Block bl, BConditions BCs[6], Thermal thermal, real_t *UI, real_t *LU,
						 real_t *FluxF, real_t *FluxG, real_t *FluxH, real_t *FluxFw, real_t *FluxGw, real_t *FluxHw,
						 real_t const Gamma, int const Mtrl_ind, FlowData &fdata,
						 real_t *eigen_local_x, real_t *eigen_local_y, real_t *eigen_local_z, real_t *eigen_l, real_t *eigen_r,
						 real_t *uvw_c_max, real_t *eigen_block_x, real_t *eigen_block_y, real_t *eigen_block_z)
{
	MeshSize ms = bl.Ms;
	real_t *rho = fdata.rho;
	real_t *p = fdata.p;
	real_t *H = fdata.H;
	real_t *c = fdata.c;
	real_t *u = fdata.u;
	real_t *v = fdata.v;
	real_t *w = fdata.w;
	real_t *T = fdata.T;

	std::vector<float> timer_LU;
	xfluids_time_point runtime_lu_start = 0.0, runtime_lu_astart = 0.0;
	float runtime_velDeri = 0.0f, runtime_transport = 0.0f, runtime_updatelu = 0.0f;
	float runtime_ppx = 0.0f, runtime_ppy = 0.0f, runtime_ppz = 0.0f, runtime_pp = 0.0f;
	float runtime_viscx = 0.0f, runtime_viscy = 0.0f, runtime_viscz = 0.0f, runtime_visc = 0.0f;
	float runtime_fluxx = 0.0f, runtime_fluxy = 0.0f, runtime_fluxz = 0.0f, runtime_flux = 0.0f;
	float runtime_eigenx = 0.0f, runtime_eigeny = 0.0f, runtime_eigenz = 0.0f, runtime_eigen = 0.0f;
	float runtime_geigenx = 0.0f, runtime_geigeny = 0.0f, runtime_geigenz = 0.0f, runtime_geigen = 0.0f;
#if defined(USE_MPI) && MPI_TIMING_DETAIL
	float runtime_mpi_compute_sync = 0.0f;
	float runtime_mpi_reduce = 0.0f;
#endif

	auto global_ndrange_max = range<3>(bl.Xmax, bl.Ymax, bl.Zmax);
	auto local_ndrange = range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
	auto global_ndrange_x = range<3>(bl.X_inner + 1, bl.Y_inner, bl.Z_inner);
	auto global_ndrange_y = range<3>(bl.X_inner, bl.Y_inner + 1, bl.Z_inner);
	auto global_ndrange_z = range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner + 1);

	Assign temk(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "GetLocalEigen");
	{ // get local eigen
		runtime_lu_astart = XFluidsTimerNow();
		if (bl.DimX)
		{
			// #ifdef DEBUG
			// 	// std::cout << "  sleep before ReconstructFluxX\n";
			// 	// sleep(5);
			// #endif // end DEBUG
			// proceed at x directiom and get F-flux terms at node wall

			q.submit([&](sycl::handler &h) {																					   //
				h.parallel_for(sycl::nd_range<3>(temk.global_nd_reverse_xyz(global_ndrange_max), temk.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2);
					int j = index.get_global_id(1);
					int k = index.get_global_id(0);
					GetLocalEigen(i, j, k, ms, _DF(1.0), _DF(0.0), _DF(0.0), eigen_local_x, u, v, w, c);
				});
			});
		}
#if __SYNC_TIMER_
		q.wait();
		runtime_eigenx = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
		runtime_lu_start = XFluidsTimerNow();
#endif // end __SYNC_TIMER_
		if (bl.DimY)
		{
			// #ifdef DEBUG
			// 	// std::cout << "  sleep before ReconstructFluxY\n";
			// 	// sleep(5);
			// #endif // end DEBUG
			// proceed at y directiom and get G-flux terms at node wall

			q.submit([&](sycl::handler &h) {																					   //
				h.parallel_for(sycl::nd_range<3>(temk.global_nd_reverse_xyz(global_ndrange_max), temk.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2);
					int j = index.get_global_id(1);
					int k = index.get_global_id(0);
					GetLocalEigen(i, j, k, ms, _DF(0.0), _DF(1.0), _DF(0.0), eigen_local_y, u, v, w, c);
				});
			});
		}
#if __SYNC_TIMER_
		q.wait();
		runtime_eigeny = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
		runtime_lu_start = XFluidsTimerNow();
#endif // end __SYNC_TIMER_
		if (bl.DimZ)
		{
			// #ifdef DEBUG
			// 	// std::cout << "  sleep before ReconstructFluxZ\n";
			// 	// sleep(5);
			// #endif // end DEBUG
			// proceed at y directiom and get G-flux terms at node wall

			q.submit([&](sycl::handler &h) {																					   //
				h.parallel_for(sycl::nd_range<3>(temk.global_nd_reverse_xyz(global_ndrange_max), temk.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2);
					int j = index.get_global_id(1);
					int k = index.get_global_id(0);
					GetLocalEigen(i, j, k, ms, _DF(0.0), _DF(0.0), _DF(1.0), eigen_local_z, u, v, w, c);
				});
			});
		}
	}
	q.wait();
#if __SYNC_TIMER_
	runtime_eigenz = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
#endif
	runtime_eigen = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
	if (Setup::adv_push)
		Setup::adv_nd[Setup::adv_id].push_back(temk.Time(runtime_eigen));

#if 3 == Artificial_type
	{ // get global LF eigen, only needed by GLF artificial viscosity
		runtime_lu_astart = XFluidsTimerNow();
		q.memset(eigen_block_x, 0, Emax * sizeof(real_t));
		q.memset(eigen_block_y, 0, Emax * sizeof(real_t));
		q.memset(eigen_block_z, 0, Emax * sizeof(real_t));
		if (bl.DimX)
			for (size_t nn = 0; nn < Emax; nn++)
			{
				q.submit([&](sycl::handler &h) {																											//
					auto reduction_max_eigen = sycl_reduction_max(eigen_block_x[nn]);																		//
					h.parallel_for(sycl::nd_range<3>(global_ndrange_max, local_ndrange), reduction_max_eigen, [=](nd_item<3> index, auto &temp_max_eigen) { //
						int i = index.get_global_id(0);
						int j = index.get_global_id(1);
						int k = index.get_global_id(2);
						const long id = XFLUIDS_MESH_ID(bl.Xmax, bl.Ymax, i, j, k);
						const long meshSize = bl.XYZmaxBlock;
						temp_max_eigen.combine(sycl::fabs(eigen_local_x[meshSize * nn + id]));
					});
				});
			}
#if __SYNC_TIMER_
		q.wait();
		runtime_geigenx = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
		runtime_lu_start = XFluidsTimerNow();
#endif // end __SYNC_TIMER_
		if (bl.DimY)
			for (size_t nn = 0; nn < Emax; nn++)
			{
				q.submit([&](sycl::handler &h) {																											//
					auto reduction_max_eigen = sycl_reduction_max(eigen_block_y[nn]);																		//
					h.parallel_for(sycl::nd_range<3>(global_ndrange_max, local_ndrange), reduction_max_eigen, [=](nd_item<3> index, auto &temp_max_eigen) { //
						int i = index.get_global_id(0);
						int j = index.get_global_id(1);
						int k = index.get_global_id(2);
						const long id = XFLUIDS_MESH_ID(bl.Xmax, bl.Ymax, i, j, k);
						const long meshSize = bl.XYZmaxBlock;
						temp_max_eigen.combine(sycl::fabs(eigen_local_y[meshSize * nn + id]));
					});
				});
			}
#if __SYNC_TIMER_
		q.wait();
		runtime_geigeny = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
		runtime_lu_start = XFluidsTimerNow();
#endif // end __SYNC_TIMER_
		if (bl.DimZ)
			for (size_t nn = 0; nn < Emax; nn++)
			{
				q.submit([&](sycl::handler &h) {																											//
					auto reduction_max_eigen = sycl_reduction_max(eigen_block_z[nn]);																		//
					h.parallel_for(sycl::nd_range<3>(global_ndrange_max, local_ndrange), reduction_max_eigen, [=](nd_item<3> index, auto &temp_max_eigen) { //
						int i = index.get_global_id(0);
						int j = index.get_global_id(1);
						int k = index.get_global_id(2);
						const long id = XFLUIDS_MESH_ID(bl.Xmax, bl.Ymax, i, j, k);
						const long meshSize = bl.XYZmaxBlock;
						temp_max_eigen.combine(sycl::fabs(eigen_local_z[meshSize * nn + id]));
					});
				});
			}
		q.wait();
#if __SYNC_TIMER_
		runtime_geigenz = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
#endif // end __SYNC_TIMER_
#ifdef USE_MPI
#if MPI_TIMING_DETAIL
		double mpi_reduce_sync_start = MPI_Wtime();
#endif
		setup.mpiTrans->communicator->synchronize();
#if MPI_TIMING_DETAIL
		runtime_mpi_compute_sync += static_cast<float>(MPI_Wtime() - mpi_reduce_sync_start);
#endif
		runtime_lu_start = XFluidsTimerNow();
		{
			real_t reduced_x[Emax], reduced_y[Emax], reduced_z[Emax];
#if MPI_TIMING_DETAIL
			double mpi_reduce_start = MPI_Wtime();
#endif
			setup.mpiTrans->communicator->allReduce(eigen_block_x, reduced_x, Emax,
			                                        setup.mpiTrans->data_type, mpiUtils::MpiComm::MAX);
			setup.mpiTrans->communicator->allReduce(eigen_block_y, reduced_y, Emax,
			                                        setup.mpiTrans->data_type, mpiUtils::MpiComm::MAX);
			setup.mpiTrans->communicator->allReduce(eigen_block_z, reduced_z, Emax,
			                                        setup.mpiTrans->data_type, mpiUtils::MpiComm::MAX);
#if MPI_TIMING_DETAIL
			double reduce_elapsed = MPI_Wtime() - mpi_reduce_start;
			runtime_mpi_reduce += static_cast<float>(reduce_elapsed);
#endif
			for (size_t nn = 0; nn < Emax; nn++)
			{
				eigen_block_x[nn] = reduced_x[nn];
				eigen_block_y[nn] = reduced_y[nn];
				eigen_block_z[nn] = reduced_z[nn];
			}

#if MPI_TIMING_DETAIL && MPI_COMPUTELU_REDUCE_DETAIL
			static int reduce_detail_print_count = 0;
			if (setup.mpiTrans->nProcs > 1 && reduce_detail_print_count < 12)
			{
				double reduce_elapsed_max = 0.0;
				setup.mpiTrans->communicator->allReduce(&reduce_elapsed, &reduce_elapsed_max, 1,
				                                        mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::MAX);
				if (setup.mpiTrans->myRank == 0)
				{
					std::cout << "ComputeLU eigen allReduce detail #" << reduce_detail_print_count
					          << ": local_rank0 XYZ=" << std::setw(10) << std::setprecision(6) << reduce_elapsed
					          << "s | rank_max XYZ=" << std::setw(10) << std::setprecision(6) << reduce_elapsed_max
					          << "s\n";
				}
				++reduce_detail_print_count;
			}
#endif
		}
#if __SYNC_TIMER_
		runtime_geigenx += static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
#endif // end __SYNC_TIMER_
#endif // end MPI
		runtime_geigen = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
	}
#endif

	{ // // Reconstruction Physical Fluxes
		runtime_lu_astart = XFluidsTimerNow();
		Assign temfwx(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "GetWallFluxX");
		if (bl.DimX)
		{
#if __VENDOR_SUBMIT__
			CheckGPUErrors(vendorSetDevice(setup.DeviceSelect[2]));
			static bool dummx = (GetKernelAttributes((const void *)ReconstructFluxXVendorWrapper, "ReconstructFluxXVendorWrapper"), true); // call only once
			ReconstructFluxXVendorWrapper<<<temfwx.global_gd(global_ndrange_x), temfwx.local_blk>>>(bl.dx, ms, thermal, UI, FluxF, FluxFw, eigen_local_x, eigen_l, eigen_r, fdata.b1x,
																									fdata.b3x, fdata.c2x, fdata.zix, p, rho, u, v, w, fdata.y, T, H, eigen_block_x);
#else
			q.submit([&](sycl::handler &h) {																						 //
				h.parallel_for(sycl::nd_range<3>(temfwx.global_nd_reverse_xyz(global_ndrange_x), temfwx.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + ms.Bwidth_X - 1;
					int j = index.get_global_id(1) + ms.Bwidth_Y;
					int k = index.get_global_id(0) + ms.Bwidth_Z;
					ReconstructFluxX(i, j, k, bl.dx, ms, thermal, UI, FluxF, FluxFw, eigen_local_x, eigen_l, eigen_r,
									 fdata.b1x, fdata.b3x, fdata.c2x, fdata.zix, p, rho, u, v, w, fdata.y, T, H, eigen_block_x);
				});
			});
#endif
		}

		if (Setup::adv_push || __SYNC_TIMER_)
		{
#if __VENDOR_SUBMIT__
			CheckGPUErrors(vendorDeviceSynchronize());
#else
			q.wait();
#endif
			runtime_fluxx = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temfwx.Time(runtime_fluxx));
			runtime_lu_start = XFluidsTimerNow();
		}

		Assign temfwy(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "GetWallFluxY");
		if (bl.DimY)
		{
#if __VENDOR_SUBMIT__
			CheckGPUErrors(vendorSetDevice(setup.DeviceSelect[2]));
			static bool dummy = (GetKernelAttributes((const void *)ReconstructFluxYVendorWrapper, "ReconstructFluxYVendorWrapper"), true); // call only once
			ReconstructFluxYVendorWrapper<<<temfwy.global_gd(global_ndrange_y), temfwy.local_blk>>>(bl.dy, ms, thermal, UI, FluxG, FluxGw, eigen_local_y, eigen_l, eigen_r, fdata.b1y,
																									fdata.b3y, fdata.c2y, fdata.ziy, p, rho, u, v, w, fdata.y, T, H, eigen_block_y);
#else
			q.submit([&](sycl::handler &h) {																						 //
				h.parallel_for(sycl::nd_range<3>(temfwy.global_nd_reverse_xyz(global_ndrange_y), temfwy.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + ms.Bwidth_X;
					int j = index.get_global_id(1) + ms.Bwidth_Y - 1;
					int k = index.get_global_id(0) + ms.Bwidth_Z;
					ReconstructFluxY(i, j, k, bl.dy, ms, thermal, UI, FluxG, FluxGw, eigen_local_y, eigen_l, eigen_r,
									 fdata.b1y, fdata.b3y, fdata.c2y, fdata.ziy, p, rho, u, v, w, fdata.y, T, H, eigen_block_y);
				});
			});
#endif
		}

		if (Setup::adv_push || __SYNC_TIMER_)
		{
#if __VENDOR_SUBMIT__
			CheckGPUErrors(vendorDeviceSynchronize());
#else
			q.wait();
#endif
			runtime_fluxy = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temfwy.Time(runtime_fluxy));
			runtime_lu_start = XFluidsTimerNow();
		}

		Assign temfwz(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "GetWallFluxZ");
		if (bl.DimZ)
		{
#if __VENDOR_SUBMIT__
			CheckGPUErrors(vendorSetDevice(setup.DeviceSelect[2]));
			static bool dummz = (GetKernelAttributes((const void *)ReconstructFluxZVendorWrapper, "ReconstructFluxZVendorWrapper"), true); // call only once
			ReconstructFluxZVendorWrapper<<<temfwz.global_gd(global_ndrange_z), temfwz.local_blk>>>(bl.dz, ms, thermal, UI, FluxH, FluxHw, eigen_local_z, eigen_l, eigen_r, fdata.b1z,
																									fdata.b3z, fdata.c2z, fdata.ziz, p, rho, u, v, w, fdata.y, T, H, eigen_block_z);
#else
			q.submit([&](sycl::handler &h) {																						 //
				h.parallel_for(sycl::nd_range<3>(temfwz.global_nd_reverse_xyz(global_ndrange_z), temfwz.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + ms.Bwidth_X;
					int j = index.get_global_id(1) + ms.Bwidth_Y;
					int k = index.get_global_id(0) + ms.Bwidth_Z - 1;
					ReconstructFluxZ(i, j, k, bl.dz, ms, thermal, UI, FluxH, FluxHw, eigen_local_z, eigen_l, eigen_r,
									 fdata.b1z, fdata.b3z, fdata.c2z, fdata.ziz, p, rho, u, v, w, fdata.y, T, H, eigen_block_z);
				});
			});
#endif
		}

#if __VENDOR_SUBMIT__
		CheckGPUErrors(vendorDeviceSynchronize());
#else
		q.wait();
#endif
		if (Setup::adv_push || __SYNC_TIMER_)
		{
			runtime_fluxz = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temfwz.Time(runtime_fluxz));
		}
	}
	runtime_flux = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));

	// 	// 	int cellsize = bl.Xmax * bl.Ymax * bl.Zmax * sizeof(real_t) * NUM_SPECIES;
	// 	// 	q.memcpy(fdata.preFwx, FluxFw, cellsize);
	// 	// 	q.memcpy(fdata.preFwy, FluxGw, cellsize);
	// 	// 	q.memcpy(fdata.preFwz, FluxHw, cellsize);
	// 	// 	q.wait();

	// NOTE: positive preserving
	auto global_ndrange_inner = range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner);
	if (PositivityPreserving)
	{
		real_t lambda_x0 = uvw_c_max[0], lambda_y0 = uvw_c_max[1], lambda_z0 = uvw_c_max[2];
		real_t lambda_x = bl.CFLnumber / lambda_x0, lambda_y = bl.CFLnumber / lambda_y0, lambda_z = bl.CFLnumber / lambda_z0;
		real_t *epsilon = static_cast<real_t *>(sycl::malloc_shared((NUM_SPECIES + 2) * sizeof(real_t), q));
		epsilon[0] = _DF(1.0e-13), epsilon[1] = _DF(1.0e-13); // 0 for rho and 1 for T and P
		for (size_t ii = 2; ii < NUM_SPECIES + 2; ii++)		  // for Yi
			epsilon[ii] = _DF(0.0);							  // Ini epsilon for y1-yN(N species)

		Assign temppx(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "PositivityPreservingKernelX");
		runtime_lu_astart = XFluidsTimerNow();
		if (bl.DimX)
		{																											 // sycl::stream error_out(1024 * 1024, 1024, h);
			q.submit([&](sycl::handler &h) {																		 //
				h.parallel_for(sycl::nd_range<3>(temppx.global_nd_reverse_xyz(global_ndrange_inner), temppx.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + ms.Bwidth_X;
					int j = index.get_global_id(1) + ms.Bwidth_Y;
					int k = index.get_global_id(0) + ms.Bwidth_Z;
					int id_l = (ms.Xmax * ms.Ymax * k + ms.Xmax * j + i);
					int id_r = (ms.Xmax * ms.Ymax * k + ms.Xmax * j + i + 1);
					PositivityPreservingKernel(i, j, k, id_l, id_r, ms, thermal, UI, FluxF, FluxFw, T, lambda_x0, lambda_x, epsilon);
				});
			});
		}

		if (Setup::adv_push || __SYNC_TIMER_)
		{
			q.wait();
			runtime_ppx = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temppx.Time(runtime_ppx));
			runtime_lu_start = XFluidsTimerNow();
		}

		Assign temppy(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "PositivityPreservingKernelY");
		if (bl.DimY)
		{																											 // sycl::stream error_out(1024 * 1024, 1024, h);
			q.submit([&](sycl::handler &h) {																		 //
				h.parallel_for(sycl::nd_range<3>(temppy.global_nd_reverse_xyz(global_ndrange_inner), temppy.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + ms.Bwidth_X;
					int j = index.get_global_id(1) + ms.Bwidth_Y;
					int k = index.get_global_id(0) + ms.Bwidth_Z;
					int id_l = (ms.Xmax * ms.Ymax * k + ms.Xmax * j + i);
					int id_r = (ms.Xmax * ms.Ymax * k + ms.Xmax * (j + 1) + i);
					PositivityPreservingKernel(i, j, k, id_l, id_r, ms, thermal, UI, FluxG, FluxGw, T, lambda_y0, lambda_y, epsilon);
				});
			});
		}

		if (Setup::adv_push || __SYNC_TIMER_)
		{
			q.wait();
			runtime_ppy = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temppy.Time(runtime_ppy));
			runtime_lu_start = XFluidsTimerNow();
		}

		Assign temppz(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "PositivityPreservingKernelZ");
		if (bl.DimZ)
		{
			q.submit([&](sycl::handler &h) {																		 //
				h.parallel_for(sycl::nd_range<3>(temppz.global_nd_reverse_xyz(global_ndrange_inner), temppz.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + ms.Bwidth_X;
					int j = index.get_global_id(1) + ms.Bwidth_Y;
					int k = index.get_global_id(0) + ms.Bwidth_Z;
					int id_l = (ms.Xmax * ms.Ymax * k + ms.Xmax * j + i);
					int id_r = (ms.Xmax * ms.Ymax * (k + 1) + ms.Xmax * j + i);
					PositivityPreservingKernel(i, j, k, id_l, id_r, ms, thermal, UI, FluxH, FluxHw, T, lambda_z0, lambda_z, epsilon);
				});
			});
		}
		q.wait();
		if (Setup::adv_push || __SYNC_TIMER_)
		{
			runtime_ppz = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temppz.Time(runtime_ppz));
		}
		runtime_pp = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
	}

	// 	// 	q.wait();
	// 	// 	int cellsize = bl.Xmax * bl.Ymax * bl.Zmax * sizeof(real_t) * NUM_SPECIES;
	// 	// 	q.memcpy(fdata.preFwx, FluxFw, cellsize);
	// 	// 	q.memcpy(fdata.preFwy, FluxGw, cellsize);
	// 	// 	q.memcpy(fdata.preFwz, FluxHw, cellsize);
	// 	// 	q.wait();

	/**
	 * NOTE: calculate and add viscous wall Flux to physical convection Flux
	 * Viscous LU including physical visc(?????,Visc_Heat transfer(???), mass Diffusion(??????)
	 * Physical Visc must be included, Visc_Heat is alternative, Visc_Diffu depends on compent
	 */
	if (Visc)
	{
		runtime_lu_astart = XFluidsTimerNow();
		GetCellCenterDerivative(q, bl, fdata, BCs); // get Vortex
		runtime_velDeri = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));

		real_t *va = fdata.viscosity_aver;
		real_t *tca = fdata.thermal_conduct_aver;
		real_t *Da = fdata.Dkm_aver;
		real_t *hi = fdata.hi;

		Assign temcoeff(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "Gettransport_coeff_aver");
		runtime_lu_astart = XFluidsTimerNow();
#if __VENDOR_SUBMIT__
		CheckGPUErrors(vendorSetDevice(setup.DeviceSelect[2]));
		static bool dummv = (GetKernelAttributes((const void *)Gettransport_coeff_averVendorWrapper, "Gettransport_coeff_averVendorWrapper"), true); // call only once
		Gettransport_coeff_averVendorWrapper<<<temcoeff.global_gd(global_ndrange_max), temcoeff.local_blk>>>(bl, thermal, va, tca, Da, fdata.y, hi, rho, p, T, fdata.Ertemp1, fdata.Ertemp2);
		CheckGPUErrors(vendorDeviceSynchronize());
#else
		q.submit([&](sycl::handler &h) {																								//
			 h.parallel_for(sycl::nd_range<3>(temcoeff.global_nd_reverse_xyz(global_ndrange_max), temcoeff.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
				 int i = index.get_global_id(2);
				 int j = index.get_global_id(1);
				 int k = index.get_global_id(0);
				 Gettransport_coeff_aver(i, j, k, bl, thermal, va, tca, Da, fdata.y, hi, rho, p, T, fdata.Ertemp1, fdata.Ertemp2);
			 });
		 })
			.wait();
#endif
		runtime_transport = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
		if (Setup::adv_push)
			Setup::adv_nd[Setup::adv_id].push_back(temcoeff.Time(runtime_transport));

		// // // get visc robust limiter
		// if (Visc_Diffu)
		// {
		// 	runtime_lu_astart = XFluidsTimerNow();

		// 	// Phase 2: Single wait for all species reduction kernels
		// 	q.wait();
		// 	if (Setup::adv_push)
		// 	{
		// 		float batch_time = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
		// 		// Update the last pushed adv_nd entry with the actual batch time
		// 		for (size_t nn = 0; nn < NUM_SPECIES; nn++)
		// 		{
		// 			size_t idx = Setup::adv_nd[Setup::adv_id].size() - NUM_SPECIES + nn;
		// 			Setup::adv_nd[Setup::adv_id][idx].time = batch_time / NUM_SPECIES;
		// 		}
		// 	}
		// }

		// // calculate viscous Fluxes
		Assign temvFwx(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "GetWallViscousFluxX");
		runtime_lu_astart = XFluidsTimerNow();
		if (bl.DimX)
		{
			q.submit([&](sycl::handler &h) {																									   //
				h.parallel_for(sycl::nd_range<3>(temvFwx.global_nd_reverse_xyz(global_ndrange_x), temvFwx.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + bl.Bwidth_X - 1;
					int j = index.get_global_id(1) + bl.Bwidth_Y;
					int k = index.get_global_id(0) + bl.Bwidth_Z;
					GetWallViscousFluxX(i, j, k, bl, FluxFw, va, tca, Da, T, rho, hi, fdata.y, u, v, w, fdata.Vde,
										fdata.visFwx, fdata.Dim_wallx, fdata.hi_wallx, fdata.Yi_wallx, fdata.Yil_wallx);
				});
			}); //.wait()
		}

		if (Setup::adv_push || __SYNC_TIMER_)
		{
			q.wait();
			runtime_viscx = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temvFwx.Time(runtime_viscx));
			runtime_lu_start = XFluidsTimerNow();
		}

		Assign temvFwy(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "GetWallViscousFluxY");
		if (bl.DimY)
		{
			q.submit([&](sycl::handler &h) {																									   //
				h.parallel_for(sycl::nd_range<3>(temvFwy.global_nd_reverse_xyz(global_ndrange_y), temvFwy.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + bl.Bwidth_X;
					int j = index.get_global_id(1) + bl.Bwidth_Y - 1;
					int k = index.get_global_id(0) + bl.Bwidth_Z;
					GetWallViscousFluxY(i, j, k, bl, FluxGw, va, tca, Da, T, rho, hi, fdata.y, u, v, w, fdata.Vde,
										fdata.visFwy, fdata.Dim_wally, fdata.hi_wally, fdata.Yi_wally, fdata.Yil_wally);
				});
			}); //.wait()
		}

		if (Setup::adv_push || __SYNC_TIMER_)
		{
			q.wait();
			runtime_viscy = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temvFwy.Time(runtime_viscy));
			runtime_lu_start = XFluidsTimerNow();
		}

		Assign temvFwz(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "GetWallViscousFluxZ");
		if (bl.DimZ)
		{
			q.submit([&](sycl::handler &h) {																									   //
				h.parallel_for(sycl::nd_range<3>(temvFwz.global_nd_reverse_xyz(global_ndrange_z), temvFwz.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
					int i = index.get_global_id(2) + bl.Bwidth_X;
					int j = index.get_global_id(1) + bl.Bwidth_Y;
					int k = index.get_global_id(0) + bl.Bwidth_Z - 1;
					GetWallViscousFluxZ(i, j, k, bl, FluxHw, va, tca, Da, T, rho, hi, fdata.y, u, v, w, fdata.Vde,
										fdata.visFwz, fdata.Dim_wallz, fdata.hi_wallz, fdata.Yi_wallz, fdata.Yil_wallz);
				});
			}); //.wait()
		}
		q.wait();
		if (Setup::adv_push || __SYNC_TIMER_)
		{
			runtime_viscz = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
			if (Setup::adv_push)
				Setup::adv_nd[Setup::adv_id].push_back(temvFwz.Time(runtime_viscz));
		}
		runtime_visc = static_cast<float>(XFluidsTimerElapsed(runtime_lu_astart));
	}

	Assign temulu(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "UpdateFluidLU");
	runtime_lu_start = XFluidsTimerNow();
	q.submit([&](sycl::handler &h) {																							  //
		 h.parallel_for(sycl::nd_range<3>(temulu.global_nd_reverse_xyz(global_ndrange_inner), temulu.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
			 int i = index.get_global_id(2) + bl.Bwidth_X;
			 int j = index.get_global_id(1) + bl.Bwidth_Y;
			 int k = index.get_global_id(0) + bl.Bwidth_Z;
			 UpdateFluidLU(i, j, k, bl, LU, FluxFw, FluxGw, FluxHw);
		 });
	 })
		.wait();
	runtime_updatelu = static_cast<float>(XFluidsTimerElapsed(runtime_lu_start));
	if (Setup::adv_push)
		Setup::adv_nd[Setup::adv_id].push_back(temulu.Time(runtime_updatelu));

	timer_LU.push_back(runtime_eigenx);
	timer_LU.push_back(runtime_eigeny);
	timer_LU.push_back(runtime_eigenz);
	timer_LU.push_back(runtime_eigen);
	timer_LU.push_back(runtime_geigenx);
	timer_LU.push_back(runtime_geigeny);
	timer_LU.push_back(runtime_geigenz);
	timer_LU.push_back(runtime_geigen);
	timer_LU.push_back(runtime_fluxx);
	timer_LU.push_back(runtime_fluxy);
	timer_LU.push_back(runtime_fluxz);
	timer_LU.push_back(runtime_flux);
	timer_LU.push_back(runtime_ppx);
	timer_LU.push_back(runtime_ppy);
	timer_LU.push_back(runtime_ppz);
	timer_LU.push_back(runtime_pp);
	timer_LU.push_back(runtime_velDeri);
	timer_LU.push_back(runtime_transport);
	timer_LU.push_back(runtime_viscx);
	timer_LU.push_back(runtime_viscy);
	timer_LU.push_back(runtime_viscz);
	timer_LU.push_back(runtime_visc);
	timer_LU.push_back(runtime_updatelu);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
	timer_LU.push_back(runtime_mpi_compute_sync);
	timer_LU.push_back(runtime_mpi_reduce);
#endif

	return timer_LU;
}