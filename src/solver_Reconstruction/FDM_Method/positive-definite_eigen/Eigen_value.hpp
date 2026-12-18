#pragma once

#include "Eigen_callback.h"

extern void GetLocalEigen(int i, int j, int k, MeshSize bl, real_t AA, real_t BB, real_t CC, real_t *eigen_local, real_t *u, real_t *v, real_t *w, real_t *c)
{
	MARCO_DOMAIN();
	if (i >= Xmax)
		return;
	if (j >= Ymax)
		return;
	if (k >= Zmax)
		return;

	const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
	const long XYZmaxBlock = bl.XYZmaxBlock;

#if SCHEME_ORDER <= 6
	real_t uu = AA * u[id] + BB * v[id] + CC * w[id];
	real_t uuPc = uu + c[id];
	real_t uuMc = uu - c[id];

	// local eigen values
	eigen_local[XYZmaxBlock * 0 + id] = uuMc;
	for (size_t ii = 1; ii < Emax - 1; ii++)
	{
		eigen_local[XYZmaxBlock * ii + id] = uu;
	}
	eigen_local[XYZmaxBlock * (Emax - 1) + id] = uuPc;
#elif SCHEME_ORDER == 7
	for (size_t ii = 0; ii < Emax; ii++)
		eigen_local[XYZmaxBlock * ii + id] = _DF(0.0);
#endif // end FLUX_method

	// real_t de_fw[Emax];
	// get_Array(eigen_local, de_fw, Emax, id);
	// real_t de_fx[Emax];
}
