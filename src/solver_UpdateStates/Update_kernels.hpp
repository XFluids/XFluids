#pragma once

#include "Update_device.hpp"

extern void Updaterhoyi(int i, int j, int k, MeshSize bl, real_t *UI, real_t *rho, real_t *_y)
{
	if (i >= bl.Xmax)
		return;
	if (j >= bl.Ymax)
		return;
	if (k >= bl.Zmax)
		return;

	const long id = XFLUIDS_MESH_ID(bl.Xmax, bl.Ymax, i, j, k);
	real_t U[Emax], *yi = &(_y[NUM_SPECIES * id]);
	for (int n = 0; n < Emax; n++)
		U[n] = UI[bl.XYZmaxBlock * n + id];

	Getrhoyi(U, rho[id], yi);
	for (int n = 0; n < Emax; n++)
		UI[bl.XYZmaxBlock * n + id] = U[n];
}

extern SYCL_KERNEL void UpdateFuidStatesKernel(int i, int j, int k, MeshSize bl, Thermal thermal, real_t *UI, real_t *FluxF, real_t *FluxG, real_t *FluxH,
											   real_t *rho, real_t *p, real_t *u, real_t *v, real_t *w, real_t *c, real_t *gamma, real_t *e, real_t *H,
											   real_t *T, real_t *_y, real_t *Ri, real_t *Cp)
{
	MARCO_DOMAIN_GHOST();
	if (i >= Xmax)
		return;
	if (j >= Ymax)
		return;
	if (k >= Zmax)
		return;

	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
	real_t U[Emax], Fx[Emax], Fy[Emax], Fz[Emax], *yi = &(_y[NUM_SPECIES * id]);
	for (int n = 0; n < Emax; n++)
		U[n] = UI[bl.XYZmaxBlock * n + id];

	// Getrhoyi(U, rho[id], yi);
	GetStates(U, rho[id], u[id], v[id], w[id], p[id], H[id], c[id], gamma[id], T[id], e[id], Cp[id], Ri[id], thermal, yi);

	GetPhysFlux(U, yi, Fx, Fy, Fz, rho[id], u[id], v[id], w[id], p[id], H[id], c[id]);
	for (int n = 0; n < Emax; n++)
	{
		FluxF[bl.XYZmaxBlock * n + id] = Fx[n];
		FluxG[bl.XYZmaxBlock * n + id] = Fy[n];
		FluxH[bl.XYZmaxBlock * n + id] = Fz[n];
	}

	// // real_t de_fx[Emax], de_fy[Emax], de_fz[Emax];
	// // get_Array(FluxF, de_fx, Emax, id);
	// // get_Array(FluxG, de_fy, Emax, id);
	// // get_Array(FluxH, de_fz, Emax, id);
}

#if __VENDOR_SUBMIT__
_VENDOR_KERNEL_LB_(__LBMt, 1)
void UpdateFuidStatesKernelVendorWrapper(MeshSize bl, Thermal thermal, real_t *UI, real_t *FluxF, real_t *FluxG, real_t *FluxH,
										 real_t *rho, real_t *p, real_t *u, real_t *v, real_t *w, real_t *c, real_t *gamma,
										 real_t *e, real_t *H, real_t *T, real_t *_y, real_t *Ri, real_t *Cp)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int k = blockIdx.z * blockDim.z + threadIdx.z;

	UpdateFuidStatesKernel(i, j, k, bl, thermal, UI, FluxF, FluxG, FluxH, rho, p, u, v, w, c, gamma, e, H, T, _y, Ri, Cp);
}
#endif

extern void UpdateURK3rdKernel(int i, int j, int k, MeshSize bl, real_t *U, real_t *U1, real_t *LU, real_t const dt, int flag)
{
	if (i >= bl.Xmax)
		return;
	if (j >= bl.Ymax)
		return;
	if (k >= bl.Zmax)
		return;

	const long id = XFLUIDS_MESH_ID(bl.Xmax, bl.Ymax, i, j, k);

	// real_t de_U[Emax], de_U1[Emax], de_LU[Emax];
	switch (flag)
	{
	case 1:
		for (int n = 0; n < Emax; n++)
			U1[bl.XYZmaxBlock * n + id] = U[bl.XYZmaxBlock * n + id] + dt * LU[bl.XYZmaxBlock * n + id];
		break;
	case 2:
		for (int n = 0; n < Emax; n++)
			U1[bl.XYZmaxBlock * n + id] = _DF(0.75) * U[bl.XYZmaxBlock * n + id] + _DF(0.25) * U1[bl.XYZmaxBlock * n + id] + _DF(0.25) * dt * LU[bl.XYZmaxBlock * n + id];
		break;
	case 3:
		for (int n = 0; n < Emax; n++)
			U[bl.XYZmaxBlock * n + id] = (U[bl.XYZmaxBlock * n + id] + _DF(2.0) * U1[bl.XYZmaxBlock * n + id] + _DF(2.0) * dt * LU[bl.XYZmaxBlock * n + id]) * _OT;
		break;
	}
	// get_Array(U, de_U, Emax, id);
	// get_Array(U1, de_U1, Emax, id);
	// get_Array(LU, de_LU, Emax, id);
}
