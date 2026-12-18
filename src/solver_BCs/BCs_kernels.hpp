#pragma once

#include "../read_ini/setupini.h"

extern void FluidBCKernel(BoundaryRange &BC, Block &bl, real_t *d_UI)
{
}

extern void FluidBCKernelX(int i, int j, int k, Block bl, BConditions const BC, real_t *d_UI, int const mirror_offset, int const index_inner, int const sign)
{
	MARCO_DOMAIN_GHOST();
	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
	const long ui_cells = bl.XYZmaxBlock;

	if (j >= Ymax)
		return;
	if (k >= Zmax)
		return;

	switch (BC)
	{
	case Symmetry:
	{
		int offset = 2 * (Bwidth_X + mirror_offset) - 1;
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, offset - i, j, k);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
		d_UI[ui_cells * 1 + id] = -d_UI[ui_cells * 1 + target_id];
	}
	break;

	case Periodic:
	{
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i + sign * X_inner, j, k);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
	}
	break;

	case Inflow:
		break;

	case Outflow:
	{
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, index_inner, j, k);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
	}
	break;

	case nslipWall:
	{
		int offset = 2 * (Bwidth_X + mirror_offset) - 1;
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, offset - i, j, k);
		d_UI[ui_cells * 0 + id] = d_UI[ui_cells * 0 + target_id];
		d_UI[ui_cells * 1 + id] = -d_UI[ui_cells * 1 + target_id];
		d_UI[ui_cells * 2 + id] = -d_UI[ui_cells * 2 + target_id];
		d_UI[ui_cells * 3 + id] = -d_UI[ui_cells * 3 + target_id];
		d_UI[ui_cells * 4 + id] = d_UI[ui_cells * 4 + target_id];
#ifdef COP
		for (int n = Emax - NUM_COP; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
#endif // end COP
	}
	break;

	case viscWall:
	{
		int offset = 2 * (Bwidth_X + mirror_offset) - 1;
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, offset - i, j, k);
		d_UI[ui_cells * 0 + id] = d_UI[ui_cells * 0 + target_id];
		d_UI[ui_cells * 1 + id] = -d_UI[ui_cells * 1 + target_id];
		d_UI[ui_cells * 2 + id] = -d_UI[ui_cells * 2 + target_id];
		d_UI[ui_cells * 3 + id] = -d_UI[ui_cells * 3 + target_id];
		d_UI[ui_cells * 4 + id] = d_UI[ui_cells * 4 + target_id];
#ifdef COP
		for (int n = Emax - NUM_COP; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
#endif // end COP
	}
	break;

	case slipWall:
	{
		int offset = 2 * (Bwidth_X + mirror_offset) - 1;
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, offset - i, j, k);
		d_UI[ui_cells * 0 + id] = d_UI[ui_cells * 0 + target_id];
		d_UI[ui_cells * 1 + id] = -d_UI[ui_cells * 1 + target_id];
		d_UI[ui_cells * 2 + id] = -d_UI[ui_cells * 2 + target_id];
		d_UI[ui_cells * 3 + id] = -d_UI[ui_cells * 3 + target_id];
		d_UI[ui_cells * 4 + id] = d_UI[ui_cells * 4 + target_id];
#ifdef COP
		for (int n = Emax - NUM_COP; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
#endif // end COP
	}
	break;

	case innerBlock:
		break;

#ifdef USE_MPI
	case BC_COPY:
		break;
	case BC_UNDEFINED:
		break;
#endif
	}
}

extern void FluidBCKernelY(int i, int j, int k, Block bl, BConditions const BC, real_t *d_UI, int const mirror_offset, int const index_inner, int const sign)
{
	MARCO_DOMAIN_GHOST();
	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
	const long ui_cells = bl.XYZmaxBlock;

	if (i >= Xmax)
		return;
	if (k >= Zmax)
		return;

	switch (BC)
	{
	case Symmetry:
	{
		int offset = 2 * (Bwidth_Y + mirror_offset) - 1;
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i, offset - j, k);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
		d_UI[ui_cells * 2 + id] = -d_UI[ui_cells * 2 + target_id];
	}
	break;

	case Periodic:
	{
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j + sign * Y_inner, k);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
	}
	break;

	case Inflow:
		break;

	case Outflow:
	{
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i, index_inner, k);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
	}
	break;

	case nslipWall:
	{
		int offset = 2 * (Bwidth_Y + mirror_offset) - 1;
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i, offset - j, k);
		d_UI[ui_cells * 0 + id] = d_UI[ui_cells * 0 + target_id];
		d_UI[ui_cells * 1 + id] = -d_UI[ui_cells * 1 + target_id];
		d_UI[ui_cells * 2 + id] = -d_UI[ui_cells * 2 + target_id];
		d_UI[ui_cells * 3 + id] = -d_UI[ui_cells * 3 + target_id];
		d_UI[ui_cells * 4 + id] = d_UI[ui_cells * 4 + target_id];
#ifdef COP
		for (int n = Emax - NUM_COP; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
#endif // end COP
	}
	break;

	case viscWall:
		break;

	case slipWall:
		break;

	case innerBlock:
		break;

#ifdef USE_MPI
	case BC_COPY:
		break;
	case BC_UNDEFINED:
		break;
#endif
	}
}

extern void FluidBCKernelZ(int i, int j, int k, Block bl, BConditions const BC, real_t *d_UI, int const mirror_offset, int const index_inner, int const sign)
{
	MARCO_DOMAIN_GHOST();
	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
	const long ui_cells = bl.XYZmaxBlock;

	if (i >= Xmax)
		return;
	if (j >= Ymax)
		return;

	switch (BC)
	{
	case Symmetry:
	{
		int offset = 2 * (Bwidth_Z + mirror_offset) - 1;
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, offset - k);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
		d_UI[ui_cells * 3 + id] = -d_UI[ui_cells * 3 + target_id];
	}
	break;

	case Periodic:
	{
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k + sign * Z_inner);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
	}
	break;

	case Inflow:
		break;

	case Outflow:
	{
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, index_inner);
		for (int n = 0; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
	}
	break;

	case nslipWall:
	{
		int offset = 2 * (Bwidth_Z + mirror_offset) - 1;
		const long target_id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, offset - k);
		d_UI[ui_cells * 0 + id] = d_UI[ui_cells * 0 + target_id];
		d_UI[ui_cells * 1 + id] = -d_UI[ui_cells * 1 + target_id];
		d_UI[ui_cells * 2 + id] = -d_UI[ui_cells * 2 + target_id];
		d_UI[ui_cells * 3 + id] = -d_UI[ui_cells * 3 + target_id];
		d_UI[ui_cells * 4 + id] = d_UI[ui_cells * 4 + target_id];
#ifdef COP
		for (int n = Emax - NUM_COP; n < Emax; n++)
			d_UI[ui_cells * static_cast<long>(n) + id] = d_UI[ui_cells * static_cast<long>(n) + target_id];
#endif // end COP
	}
	break;

	case viscWall:
		break;

	case slipWall:
		break;

	case innerBlock:
		break;

#ifdef USE_MPI
	case BC_COPY:
		break;
	case BC_UNDEFINED:
		break;
#endif
	}
}

extern void FluidMpiCopyKernelX(int i, int j, int k, Block bl, real_t *d_TransBuf, real_t *d_UI, const int index_offset,
											  const int Bwidth_Xset, const MpiCpyType Cpytype)
{
	int Xmax = bl.Xmax, Ymax = bl.Ymax, Zmax = bl.Zmax;
	if (j >= Ymax)
		return;
	if (k >= bl.Zmax)
		return;

	const int bx = sycl::abs(Bwidth_Xset);
	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
	const long tid = static_cast<long>(bx) * static_cast<long>(Ymax) * static_cast<long>(k) +
	                   static_cast<long>(bx) * static_cast<long>(j) + static_cast<long>(i - index_offset);
	const long fid = XFLUIDS_MESH_ID(Xmax, Ymax, i - Bwidth_Xset, j, k);
	const long buf_cells = static_cast<long>(bx) * static_cast<long>(Ymax) * static_cast<long>(Zmax);
	const long ui_cells = bl.XYZmaxBlock;

	for (size_t n = 0; n < Emax; n++)
	{
		if (BorToBuf == Cpytype)
			d_TransBuf[buf_cells * n + tid] = d_UI[ui_cells * n + fid];
		if (BufToBC == Cpytype)
			d_UI[ui_cells * n + id] = d_TransBuf[buf_cells * n + tid];
	}
}

extern void FluidMpiCopyKernelY(int i, int j, int k, Block bl, real_t *d_TransBuf, real_t *d_UI, const int index_offset,
											  const int Bwidth_Yset, const MpiCpyType Cpytype)
{
	int Xmax = bl.Xmax, Ymax = bl.Ymax, Zmax = bl.Zmax;
	if (j >= Ymax)
		return;
	if (k >= bl.Zmax)
		return;

	const int by = sycl::abs(Bwidth_Yset);
	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
	const long tid = static_cast<long>(Xmax) * static_cast<long>(by) * static_cast<long>(k) +
	                   static_cast<long>(Xmax) * static_cast<long>(j - index_offset) + static_cast<long>(i);
	const long fid = XFLUIDS_MESH_ID(Xmax, Ymax, i, j - Bwidth_Yset, k);
	const long buf_cells = static_cast<long>(Xmax) * static_cast<long>(by) * static_cast<long>(Zmax);
	const long ui_cells = bl.XYZmaxBlock;

	for (size_t n = 0; n < Emax; n++)
	{
		if (BorToBuf == Cpytype)
			d_TransBuf[buf_cells * n + tid] = d_UI[ui_cells * n + fid];
		if (BufToBC == Cpytype)
			d_UI[ui_cells * n + id] = d_TransBuf[buf_cells * n + tid];
	}
}

extern void FluidMpiCopyKernelZ(int i, int j, int k, Block bl, real_t *d_TransBuf, real_t *d_UI, const int index_offset,
											  const int Bwidth_Zset, const MpiCpyType Cpytype)
{
	int Xmax = bl.Xmax, Ymax = bl.Ymax, Zmax = bl.Zmax;
	if (j >= Ymax)
		return;
	if (k >= bl.Zmax)
		return;

	const int bz = sycl::abs(Bwidth_Zset);
	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
	const long tid = static_cast<long>(Xmax) * static_cast<long>(Ymax) * static_cast<long>(k - index_offset) +
	                   static_cast<long>(Xmax) * static_cast<long>(j) + static_cast<long>(i);
	const long fid = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k - Bwidth_Zset);
	const long buf_cells = static_cast<long>(Xmax) * static_cast<long>(Ymax) * static_cast<long>(bz);
	const long ui_cells = bl.XYZmaxBlock;

	for (size_t n = 0; n < Emax; n++)
	{
		if (BorToBuf == Cpytype)
			d_TransBuf[buf_cells * n + tid] = d_UI[ui_cells * n + fid];
		if (BufToBC == Cpytype)
			d_UI[ui_cells * n + id] = d_TransBuf[buf_cells * n + tid];
	}
}
