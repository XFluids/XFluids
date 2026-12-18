#include "Reaction_kernels.hpp"
#include "kattribute/attribute.h"

void ChemeODEQ2Solver(sycl::queue &q, Setup &Fs, Thermal thermal, FlowData &fdata, real_t *UI, Reaction react, const real_t dt)
{
	Block bl = Fs.BlSz;
	MeshSize ms = bl.Ms;
	real_t *p = fdata.p;
	real_t *H = fdata.H;
	real_t *c = fdata.c;
	real_t *u = fdata.u;
	real_t *v = fdata.v;
	real_t *w = fdata.w;
	real_t *T = fdata.T;
	real_t *rho = fdata.rho;

	auto global_ndrange = sycl::range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner);
	Assign temk(Setup::adv_nd[Setup::adv_id][Setup::sbm_id++].local_nd, "ChemeODEQ2SolverKernel");
	xfluids_time_point runtime_ef_start = XFluidsTimerNow();
#if __VENDOR_SUBMIT__
	CheckGPUErrors(vendorSetDevice(Fs.DeviceSelect[2]));
	static bool dummy = (GetKernelAttributes((const void *)ChemeODEQ2SolverKernelVendorWrapper1<NUM_SPECIES, NUM_REA>, "ChemeODEQ2SolverKernelVendorWrapper1"), true); // call only once
	ChemeODEQ2SolverKernelVendorWrapper1<NUM_SPECIES, NUM_REA><<<temk.global_gd(global_ndrange), temk.local_blk>>>(ms, thermal, react, UI, fdata.y, rho, T, fdata.p, dt);
	CheckGPUErrors(vendorDeviceSynchronize());
#else
	q.submit([&](sycl::handler &h) {																					//
		 h.parallel_for(sycl::nd_range<3>(temk.global_nd_reverse_xyz(global_ndrange), temk.local_nd_reverse_xyz()), [=](sycl::nd_item<3> index) { //
			 int i = index.get_global_id(2) + ms.Bwidth_X;
			 int j = index.get_global_id(1) + ms.Bwidth_Y;
			 int k = index.get_global_id(0) + ms.Bwidth_Z;
			 ChemeODEQ2SolverKernel1<NUM_SPECIES, NUM_REA>(i, j, k, ms, thermal, react, UI, fdata.y, rho, T, fdata.p, dt);
		 });
	 })
		.wait();
#endif
	if (Setup::adv_push)
		Setup::adv_nd[Setup::adv_id].push_back(temk.Time(OutThisTime(runtime_ef_start)));
}
