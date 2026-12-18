#pragma once

#include "sycl_devices.hpp"

/**
 * @brief  Initialize Fluid states espically primitive quantity;
 * @return void
 */
extern void InitialStatesKernel(int i, int j, int k, Block bl, IniShape ini, MaterialProperty material, Thermal thermal,
                                              real_t *u, real_t *v, real_t *w, real_t *rho, real_t *p, real_t *_y, real_t *T) {}

// isentropic vortex problem
// the periodic time is 10s with the [0,10]x[0,10] domain
extern void InitialUFKernel(int i, int j, int k, Block bl, MaterialProperty material, Thermal thermal, real_t *U, real_t *U1, real_t *LU,
                                          real_t *FluxF, real_t *FluxG, real_t *FluxH, real_t *FluxFw, real_t *FluxGw, real_t *FluxHw,
                                          real_t *u, real_t *v, real_t *w, real_t *rho, real_t *p, real_t *_y, real_t *T, real_t *H, real_t *c)
{
    MARCO_DOMAIN_GHOST();
    if (i >= Xmax)
        return;
    if (j >= Ymax)
        return;
    if (k >= Zmax)
        return;

    const long id = XFLUIDS_MESH_ID(Xmax, Ymax, i, j, k);
    const long XYZmaxBlock = bl.XYZmaxBlock;
    real_t dx = bl.dx, dy = bl.dy, dz = bl.dz;
    real_t x = bl.DimX ? (i - Bwidth_X + bl.myMpiPos_x * (Xmax - Bwidth_X - Bwidth_X)) * dx + _DF(0.5) * dx + bl.Domain_xmin : _DF(0.0);
    real_t y = bl.DimY ? (j - Bwidth_Y + bl.myMpiPos_y * (Ymax - Bwidth_Y - Bwidth_Y)) * dy + _DF(0.5) * dy + bl.Domain_ymin : _DF(0.0);
    real_t z = bl.DimZ ? (k - Bwidth_Z + bl.myMpiPos_z * (Zmax - Bwidth_Z - Bwidth_Z)) * dz + _DF(0.5) * dz + bl.Domain_zmin : _DF(0.0);

    real_t beta = _DF(5.0);
    real_t beta2 = beta * beta;
    real_t _x_vortex = (x - _DF(0.5) * bl.Domain_length);
    real_t _y_vortex = (y - _DF(0.5) * bl.Domain_width);
    real_t r2 = (_x_vortex * _x_vortex + _y_vortex * _y_vortex);
    real_t inter1 = beta2 * sycl::exp(_DF(1.0) - r2) / _DF(28.0) / pi / pi;
    real_t inter2 = _DF(0.5) * beta * sycl::exp(_DF(0.5) * (_DF(1.0) - r2)) / pi;

    rho[id] = _DF(0.0);
    p[id] = _DF(0.0);
    T[id] = _DF(0.0);
    u[id] = _DF(0.0);
    v[id] = _DF(0.0);
    w[id] = _DF(0.0);

    // initial
    rho[id] = sycl::pow(_DF(1.0) - inter1, _DF(2.5));
    p[id] = sycl::pow(rho[id], _DF(1.4));
    u[id] = _DF(1.0) - inter2 * _y_vortex;
    v[id] = _DF(1.0) + inter2 * _x_vortex;

    // initial U[0]-U[3]
    U[XYZmaxBlock * 0 + id] = rho[id];
    U[XYZmaxBlock * 1 + id] = rho[id] * u[id];
    U[XYZmaxBlock * 2 + id] = rho[id] * v[id];
    U[XYZmaxBlock * 3 + id] = rho[id] * w[id];
    // EOS included, gamma gas
    real_t Gamma_tmp = _DF(1.4);
    U[XYZmaxBlock * 4 + id] = p[id] / (Gamma_tmp - _DF(1.0)) + _DF(0.5) * rho[id] * (u[id] * u[id] + v[id] * v[id] + w[id] * w[id]);

    // initial flux terms F, G, H
    FluxF[XYZmaxBlock * 0 + id] = U[XYZmaxBlock * 1 + id];
    FluxF[XYZmaxBlock * 1 + id] = U[XYZmaxBlock * 1 + id] * u[id] + p[id];
    FluxF[XYZmaxBlock * 2 + id] = U[XYZmaxBlock * 1 + id] * v[id];
    FluxF[XYZmaxBlock * 3 + id] = U[XYZmaxBlock * 1 + id] * w[id];
    FluxF[XYZmaxBlock * 4 + id] = (U[XYZmaxBlock * 4 + id] + p[id]) * u[id];

    FluxG[XYZmaxBlock * 0 + id] = U[XYZmaxBlock * 2 + id];
    FluxG[XYZmaxBlock * 1 + id] = U[XYZmaxBlock * 2 + id] * u[id];
    FluxG[XYZmaxBlock * 2 + id] = U[XYZmaxBlock * 2 + id] * v[id] + p[id];
    FluxG[XYZmaxBlock * 3 + id] = U[XYZmaxBlock * 2 + id] * w[id];
    FluxG[XYZmaxBlock * 4 + id] = (U[XYZmaxBlock * 4 + id] + p[id]) * v[id];

    FluxH[XYZmaxBlock * 0 + id] = U[XYZmaxBlock * 3 + id];
    FluxH[XYZmaxBlock * 1 + id] = U[XYZmaxBlock * 3 + id] * u[id];
    FluxH[XYZmaxBlock * 2 + id] = U[XYZmaxBlock * 3 + id] * v[id];
    FluxH[XYZmaxBlock * 3 + id] = U[XYZmaxBlock * 3 + id] * w[id] + p[id];
    FluxH[XYZmaxBlock * 4 + id] = (U[XYZmaxBlock * 4 + id] + p[id]) * w[id];

    // give intial value for the interval matrixes
    for (int n = 0; n < Emax; n++)
    {
        LU[XYZmaxBlock * n + id] = _DF(0.0);         // incremental of one time step
        U1[XYZmaxBlock * n + id] = U[XYZmaxBlock * n + id]; // intermediate conwervatives
        FluxFw[XYZmaxBlock * n + id] = _DF(0.0);     // numerical flux F
        FluxGw[XYZmaxBlock * n + id] = _DF(0.0);     // numerical flux G
        FluxHw[XYZmaxBlock * n + id] = _DF(0.0);     // numerical flux H
    }
}
