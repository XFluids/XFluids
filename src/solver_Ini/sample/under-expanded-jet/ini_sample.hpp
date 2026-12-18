#pragma once
 
#include "sycl_devices.hpp"

/**
 * @brief  Initialize Fluid states espically primitive quantity;
 * @return void
 */
extern void InitialStatesKernel(int i, int j, int k, Block bl, IniShape ini, MaterialProperty material, Thermal thermal,
                                              real_t *u, real_t *v, real_t *w, real_t *rho, real_t *p, real_t *_y, real_t *T) {}

/**
 * @brief  Initialize conservative quantity;
 * @return void
 */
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

    int id = Xmax * Ymax * k + Xmax * j + i;
    real_t dx = bl.dx, dy = bl.dy, dz = bl.dz;
    real_t x = bl.DimX ? (i - Bwidth_X + bl.myMpiPos_x * (Xmax - Bwidth_X - Bwidth_X)) * dx + _DF(0.5) * dx + bl.Domain_xmin : _DF(0.0);
    real_t y = bl.DimY ? (j - Bwidth_Y + bl.myMpiPos_y * (Ymax - Bwidth_Y - Bwidth_Y)) * dy + _DF(0.5) * dy + bl.Domain_ymin : _DF(0.0);
    real_t z = bl.DimZ ? (k - Bwidth_Z + bl.myMpiPos_z * (Zmax - Bwidth_Z - Bwidth_Z)) * dz + _DF(0.5) * dz + bl.Domain_zmin : _DF(0.0);

    rho[id] = _DF(0.0);
    p[id] = _DF(0.0);
    T[id] = _DF(0.0);
    u[id] = _DF(0.0);
    v[id] = _DF(0.0);
    w[id] = _DF(0.0);

    real_t *yi = &(_y[NUM_SPECIES * id]);
    for (size_t n = 0; n < NUM_SPECIES; n++)
        yi[n] = thermal.species_ratio_out[n];
    // #ifdef COP // to be 1d shock without define React
    //     for (size_t i = 0; i < NUM_SPECIES; i++)
    //         _y[i][id] = thermal.species_ratio_out[i];
    // #endif // end COP

    //     // // Ini yi
    //     real_t *yi = &(_y[NUM_SPECIES * id]); //[NUM_SPECIES];

    // 2D under-expanded jet
    if (i <= 3)
    {
        if (-0.015 < y && y < 0.015)
        {
            p[id] = 10.0 * 101325.0;
            T[id] = 1000.0;
            yi[0] = 0.0087;
            yi[1] = 0.2329;
            yi[2] = 0.7584;
        }
        else if (-0.015 * 25 < y && y < 0.015 * 25)
        {
            p[id] = 1.0 * 101325.0;
            T[id] = 300.0;
            yi[0] = 0.0;
            yi[1] = 0.233;
            yi[2] = 0.767;
        }
        else
        {
            p[id] = 1.0 * 101325.0;
            T[id] = 300.0;
            yi[0] = 0.0;
            yi[1] = 0.233;
            yi[2] = 0.767;
        }
    }
    else
    {
        p[id] = 1.0 * 101325.0;
        T[id] = 300.0;
        yi[0] = 0.0;
        yi[1] = 0.233;
        yi[2] = 0.767;
    }

    // Get R of mixture
    real_t R = get_CopR(thermal._Wi, yi);
    rho[id] = p[id] / R / T[id]; // T[id] = p[id] / R / rho[id]; //
    real_t Gamma_m = get_CopGamma(thermal, yi, T[id]);
    c[id] = sycl::sqrt(p[id] / rho[id] * Gamma_m);

    if (i <= 3)
    {
        if (-0.015 < y && y < 0.015)
        {
            u[id] = c[id];
        }
        else if (-0.015 * 25 < y && y < 0.015 * 25)
        {
            u[id] = 0.0575 * c[id];
        }
        else
        {
            u[id] = 0.0 * c[id];
        }
    }
    else
    {
        u[id] = 0.0 * c[id];
    }

    // U[4] of mixture differ from pure gas
    real_t h = get_Coph(thermal, yi, T[id]);
    U[(Xmax * Ymax * Zmax) * 4 + id] = rho[id] * (h + _DF(0.5) * (u[id] * u[id] + v[id] * v[id] + w[id] * w[id])) - p[id];
    H[id] = (U[(Xmax * Ymax * Zmax) * 4 + id] + p[id]) / rho[id];
    // initial U[0]-U[3]
    U[(Xmax * Ymax * Zmax) * 0 + id] = rho[id];
    U[(Xmax * Ymax * Zmax) * 1 + id] = rho[id] * u[id];
    U[(Xmax * Ymax * Zmax) * 2 + id] = rho[id] * v[id];
    U[(Xmax * Ymax * Zmax) * 3 + id] = rho[id] * w[id];

    // initial flux terms F, G, H
    FluxF[(Xmax * Ymax * Zmax) * 0 + id] = U[(Xmax * Ymax * Zmax) * 1 + id];
    FluxF[(Xmax * Ymax * Zmax) * 1 + id] = U[(Xmax * Ymax * Zmax) * 1 + id] * u[id] + p[id];
    FluxF[(Xmax * Ymax * Zmax) * 2 + id] = U[(Xmax * Ymax * Zmax) * 1 + id] * v[id];
    FluxF[(Xmax * Ymax * Zmax) * 3 + id] = U[(Xmax * Ymax * Zmax) * 1 + id] * w[id];
    FluxF[(Xmax * Ymax * Zmax) * 4 + id] = (U[(Xmax * Ymax * Zmax) * 4 + id] + p[id]) * u[id];

    FluxG[(Xmax * Ymax * Zmax) * 0 + id] = U[(Xmax * Ymax * Zmax) * 2 + id];
    FluxG[(Xmax * Ymax * Zmax) * 1 + id] = U[(Xmax * Ymax * Zmax) * 2 + id] * u[id];
    FluxG[(Xmax * Ymax * Zmax) * 2 + id] = U[(Xmax * Ymax * Zmax) * 2 + id] * v[id] + p[id];
    FluxG[(Xmax * Ymax * Zmax) * 3 + id] = U[(Xmax * Ymax * Zmax) * 2 + id] * w[id];
    FluxG[(Xmax * Ymax * Zmax) * 4 + id] = (U[(Xmax * Ymax * Zmax) * 4 + id] + p[id]) * v[id];

    FluxH[(Xmax * Ymax * Zmax) * 0 + id] = U[(Xmax * Ymax * Zmax) * 3 + id];
    FluxH[(Xmax * Ymax * Zmax) * 1 + id] = U[(Xmax * Ymax * Zmax) * 3 + id] * u[id];
    FluxH[(Xmax * Ymax * Zmax) * 2 + id] = U[(Xmax * Ymax * Zmax) * 3 + id] * v[id];
    FluxH[(Xmax * Ymax * Zmax) * 3 + id] = U[(Xmax * Ymax * Zmax) * 3 + id] * w[id] + p[id];
    FluxH[(Xmax * Ymax * Zmax) * 4 + id] = (U[(Xmax * Ymax * Zmax) * 4 + id] + p[id]) * w[id];

#ifdef COP
    for (size_t ii = 5; ii < Emax; ii++)
    { // equations of species
        U[(Xmax * Ymax * Zmax) * ii + id] = rho[id] * yi[ii - 5];
        FluxF[(Xmax * Ymax * Zmax) * ii + id] = rho[id] * u[id] * yi[ii - 5];
        FluxG[(Xmax * Ymax * Zmax) * ii + id] = rho[id] * v[id] * yi[ii - 5];
        FluxH[(Xmax * Ymax * Zmax) * ii + id] = rho[id] * w[id] * yi[ii - 5];
    }
#endif // end COP

    // give intial value for the interval matrixes
    for (int n = 0; n < Emax; n++)
    {
        LU[(Xmax * Ymax * Zmax) * n + id] = _DF(0.0);         // incremental of one time step
        U1[(Xmax * Ymax * Zmax) * n + id] = U[(Xmax * Ymax * Zmax) * n + id]; // intermediate conwervatives
        FluxFw[(Xmax * Ymax * Zmax) * n + id] = _DF(0.0);     // numerical flux F
        FluxGw[(Xmax * Ymax * Zmax) * n + id] = _DF(0.0);     // numerical flux G
        FluxHw[(Xmax * Ymax * Zmax) * n + id] = _DF(0.0);     // numerical flux H
    }
}
