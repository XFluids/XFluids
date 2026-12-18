#pragma once

#include "global_setup.h"
#include "ProductionRates.h"
#include "../read_ini/setupini.h"

template <int _NS, int _NR>
SYCL_DEVICE bool SkipInactiveReactionCell(Reaction react, const real_t *yi)
{
#if REACTION_SKIP_INERT_CELLS
	real_t active_yi = _DF(0.0);
	for (int n = 0; n < _NS; n++)
	{
		bool participates = false;
		for (int r = 0; r < _NR; r++)
		{
			int react_offset = r * _NS + n;
			participates = participates || (react.Nu_f_[react_offset] > 0) || (react.Nu_b_[react_offset] > 0);
		}
		if (participates)
			active_yi += sycl::fabs(yi[n]);
	}
	return active_yi <= static_cast<real_t>(REACTION_ACTIVE_YI_MIN);
#else
	(void)react;
	(void)yi;
	return false;
#endif
}

/**
 *@brief In this version, temperature is not as a solution element of vector y.
		 In contrast, temperature is solved independently from solved species' fractions, and the test is corresponding to the CVode.
 *@brief ChemeODEQ2SolverKernel0 is the SYCL kernel for reaction integral of the computation domain
 */
template <int _NS = 1, int _NR>
extern SYCL_KERNEL void ChemeODEQ2SolverKernel0(int i, int j, int k, MeshSize bl, Thermal thermal, Reaction react,
												real_t *UI, real_t *y, real_t *rho, real_t *T, real_t *p, const real_t dt)
{
	MARCO_DOMAIN();
	if (i >= Xmax - bl.Bwidth_X)
		return;
	if (j >= Ymax - bl.Bwidth_Y)
		return;
	if (k >= Zmax - bl.Bwidth_Z)
		return;

	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);

	real_t _yi[_NS], *yi = &(y[_NS * id]), TT = T[id], _rho = rho[id];
	for (int n = 0; n < _NS; n++)
		_yi[n] = yi[n];
	if (SkipInactiveReactionCell<_NS, _NR>(react, _yi))
		return;

	real_t e0 = get_Cope(thermal, _yi, TT);
	Chemeq2<_NS, _NR>(&thermal, &react, _yi, dt, TT, _rho, p[id]);

	// update partial density according to output of ChemQ2
	const long XYZmaxBlock = bl.XYZmaxBlock;
	real_t e1 = get_Cope(thermal, _yi, TT);

	for (int n = 0; n < _NS - 1; n++)
		UI[XYZmaxBlock * (n + 5) + id] = _yi[n] * _rho;
	T[id] = TT, UI[XYZmaxBlock * 4 + id] += (e1 - e0) * _rho;
}

/**
 *@brief ChemeODEQ2SolverKernel1 is the SYCL kernel for reaction integral of the computation domain
 *@note In this version, temperature is solved as a solution element of vector y like CVode does
 */
template <int _NS = 1, int _NR>
extern SYCL_KERNEL void ChemeODEQ2SolverKernel1(int i, int j, int k, MeshSize bl, Thermal thermal, Reaction react,
												real_t *UI, real_t *y, real_t *rho, real_t *T, real_t *p, const real_t dt)
{
	MARCO_DOMAIN();
	if (i >= Xmax - bl.Bwidth_X)
		return;
	if (j >= Ymax - bl.Bwidth_Y)
		return;
	if (k >= Zmax - bl.Bwidth_Z)
		return;

	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);

	real_t _y[_NS + 1] = {T[id]}, *yi = &(y[_NS * id]), *_yi = _y + 1, _rho = rho[id];
	for (int n = 0; n < _NS; n++)
		_yi[n] = yi[n];
	if (SkipInactiveReactionCell<_NS, _NR>(react, _yi))
		return;
	real_t e0 = get_Cope(thermal, _yi, _y[0]);
	Chemeq2<_NS, _NR>(&thermal, &react, _y, dt, _rho, p[id]);

	// update partial density according to output of ChemQ2
	const long XYZmaxBlock = bl.XYZmaxBlock;
	real_t e1 = get_Cope(thermal, _yi, _y[0]);

	for (int n = 0; n < _NS - 1; n++)
		UI[XYZmaxBlock * (n + 5) + id] = _yi[n] * _rho;
	T[id] = _y[0], UI[XYZmaxBlock * 4 + id] += (e1 - e0) * _rho;
}

#if __VENDOR_SUBMIT__

template <int _NS = 1, int _NR>
_VENDOR_KERNEL_LB_(__LBMt, 1)
void ChemeODEQ2SolverKernelVendorWrapper0(MeshSize bl, Thermal thermal, Reaction react, real_t *UI, real_t *y, real_t *rho, real_t *T, real_t *p, const real_t dt)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x + bl.Bwidth_X;
	int j = blockIdx.y * blockDim.y + threadIdx.y + bl.Bwidth_Y;
	int k = blockIdx.z * blockDim.z + threadIdx.z + bl.Bwidth_Z;

	ChemeODEQ2SolverKernel0<_NS, _NR>(i, j, k, bl, thermal, react, UI, y, rho, T, p, dt);
}

template <int _NS = 1, int _NR>
_VENDOR_KERNEL_LB_(__LBMt, 1)
void ChemeODEQ2SolverKernelVendorWrapper1(MeshSize bl, Thermal thermal, Reaction react, real_t *UI, real_t *y, real_t *rho, real_t *T, real_t *p, const real_t dt)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x + bl.Bwidth_X;
	int j = blockIdx.y * blockDim.y + threadIdx.y + bl.Bwidth_Y;
	int k = blockIdx.z * blockDim.z + threadIdx.z + bl.Bwidth_Z;

	ChemeODEQ2SolverKernel1<_NS, _NR>(i, j, k, bl, thermal, react, UI, y, rho, T, p, dt);
}

#endif

// extern SYCL_KERNEL void ChemeODEQ2SolverKernel(int i, int j, int k, MeshSize bl, Thermal thermal, Reaction react, real_t *UI, real_t *y, real_t *rho, real_t *T, real_t *e, const real_t dt)
// {
// 	MARCO_DOMAIN();
// 	if (i >= Xmax - bl.Bwidth_X)
// 		return;
// 	if (j >= Ymax - bl.Bwidth_Y)
// 		return;
// 	if (k >= Zmax - bl.Bwidth_Z)
// 		return;

// 	int id = Xmax * Ymax * k + Xmax * j + i;

// 	real_t Kf[NUM_REA], Kb[NUM_REA], *yi = &(y[NUM_SPECIES * id]);
// 	get_KbKf(Kf, Kb, react.Rargus, thermal._Wi, thermal.Hia, thermal.Hib, react.Nu_d_, T[id]); // get_e
// 	// for (size_t n = 0; n < Emax - NUM_COP; n++)
// 	// {
// 	//         U[n] = UI[(Xmax * Ymax * Zmax) * n + id];
// 	// }
// 	// real_t rho1 = _DF(1.0) / U[0];
// 	// real_t u = U[1] * rho1;
// 	// real_t v = U[2] * rho1;
// 	// real_t w = U[3] * rho1;
// 	// real_t e = U[4] * rho1 - _DF(0.5) * (u * u + v * v + w * w);
// 	Chemeq2(id, thermal, Kf, Kb, react.React_ThirdCoef, react.Rargus, react.Nu_b_, react.Nu_f_, react.Nu_d_, react.third_ind,
// 			react.reaction_list, react.reactant_list, react.product_list, react.rns, react.rts, react.pls, yi, dt, T[id], rho[id], e[id]);
// 	// update partial density according to C0
// 	for (int n = 0; n < NUM_COP; n++)
// 	{
// 		UI[(Xmax * Ymax * Zmax) * n + id + 5] = yi[n] * rho[id];
// 	}
// }

// #if __VENDOR_SUBMIT__
// _VENDOR_KERNEL_LB_(__LBMt, 1)
// void ChemeODEQ2SolverKernelVendorWrapper(MeshSize bl, Thermal thermal, Reaction react, real_t *UI, real_t *y, real_t *rho, real_t *T, real_t *e, const real_t dt)
// {
// 	int i = blockIdx.x * blockDim.x + threadIdx.x + bl.Bwidth_X;
// 	int j = blockIdx.y * blockDim.y + threadIdx.y + bl.Bwidth_Y;
// 	int k = blockIdx.z * blockDim.z + threadIdx.z + bl.Bwidth_Z;

// 	ChemeODEQ2SolverKernel(i, j, k, bl, thermal, react, UI, y, rho, T, e, dt);
// }

// #endif
