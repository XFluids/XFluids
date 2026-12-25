#pragma once

#include "Incomp_setup.h"
#include "include/sycl_devices.hpp"

// =======================================================
//  SYCL Device Kernels for Incompressible MAC Solver
//  Matches ConservICLS-Nphase discrete operators on XFluids
//  Block layout: id = Xmax * Ymax * k + Xmax * j + i.
// =======================================================

inline int incomp_idx(int i, int j, int k, int Xmax, int Ymax)
{
    return Xmax * Ymax * k + Xmax * j + i;
}

// =======================================================
// 1. Initialization Kernel (staggered MAC coordinates)
// =======================================================
inline void IncompInitKernel(int i, int j, int k, Block bl, IncompParams prm,
                             real_t *u, real_t *v, real_t *w,
                             real_t *p, real_t *p_new, real_t *p_old,
                             real_t *rho, real_t *miu,
                             real_t *rho_u, real_t *rho_v, real_t *rho_w)
{
    MARCO_DOMAIN_GHOST();
    if (i >= Xmax || j >= Ymax || k >= Zmax)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t dx = bl.dx, dy = bl.dy, dz = bl.dz;

    // Cell-center coordinates
    real_t xc = bl.DimX ? (real_t(i - Bwidth_X + bl.myMpiPos_x * X_inner) + _DF(0.5)) * dx + bl.Domain_xmin : _DF(0.0);
    real_t yc = bl.DimY ? (real_t(j - Bwidth_Y + bl.myMpiPos_y * Y_inner) + _DF(0.5)) * dy + bl.Domain_ymin : _DF(0.0);
    real_t zc = bl.DimZ ? (real_t(k - Bwidth_Z + bl.myMpiPos_z * Z_inner) + _DF(0.5)) * dz + bl.Domain_zmin : _DF(0.0);

    // Staggered face coordinates (right face i+1/2, j+1/2, k+1/2)
    real_t xu = bl.DimX ? (xc + _DF(0.5) * dx) : _DF(0.0);
    real_t yv = bl.DimY ? (yc + _DF(0.5) * dy) : _DF(0.0);
    real_t zw = bl.DimZ ? (zc + _DF(0.5) * dz) : _DF(0.0);

    real_t ui = _DF(0.0), vi = _DF(0.0), wi = _DF(0.0), pi_val = _DF(0.0);

    switch (prm.init_case)
    {
    case INCOMP_INIT_ZERO:
    case INCOMP_INIT_CAVITY:
        break;

    case INCOMP_INIT_UNIFORM:
        ui = bl.DimX ? prm.u_bulk : _DF(0.0);
        break;

    case INCOMP_INIT_TGV2D:
    {
        // 2D Taylor-Green vortex in active 2D plane (X-Y by default, or Y-Z if !DimX)
        if (bl.DimX && bl.DimY)
        {
            real_t kx = _DF(2.0) * pi / bl.Domain_length;
            real_t ky = _DF(2.0) * pi / bl.Domain_width;
            ui = -sycl::cos(kx * (xu - bl.Domain_xmin)) * sycl::sin(ky * (yc - bl.Domain_ymin));
            vi = sycl::sin(kx * (xc - bl.Domain_xmin)) * sycl::cos(ky * (yv - bl.Domain_ymin));
            pi_val = -_DF(0.25) * prm.rho0 *
                     (sycl::cos(_DF(2.0) * kx * (xc - bl.Domain_xmin)) +
                      sycl::cos(_DF(2.0) * ky * (yc - bl.Domain_ymin)));
        }
        else if (bl.DimY && bl.DimZ)
        {
            real_t ky = _DF(2.0) * pi / bl.Domain_width;
            real_t kz = _DF(2.0) * pi / bl.Domain_height;
            vi = -sycl::cos(ky * (yv - bl.Domain_ymin)) * sycl::sin(kz * (zc - bl.Domain_zmin));
            wi = sycl::sin(ky * (yc - bl.Domain_ymin)) * sycl::cos(kz * (zw - bl.Domain_zmin));
            pi_val = -_DF(0.25) * prm.rho0 *
                     (sycl::cos(_DF(2.0) * ky * (yc - bl.Domain_ymin)) +
                      sycl::cos(_DF(2.0) * kz * (zc - bl.Domain_zmin)));
        }
        break;
    }

    case INCOMP_INIT_TGV3D:
    {
        real_t kx = _DF(2.0) * pi / bl.Domain_length;
        real_t ky = _DF(2.0) * pi / bl.Domain_width;
        real_t kz = _DF(2.0) * pi / bl.Domain_height;
        ui = sycl::sin(kx * (xu - bl.Domain_xmin)) * sycl::cos(ky * (yc - bl.Domain_ymin)) * sycl::cos(kz * (zc - bl.Domain_zmin));
        vi = -sycl::cos(kx * (xc - bl.Domain_xmin)) * sycl::sin(ky * (yv - bl.Domain_ymin)) * sycl::cos(kz * (zc - bl.Domain_zmin));
        wi = _DF(0.0);
        pi_val = (prm.rho0 / _DF(16.0)) *
                 (sycl::cos(_DF(2.0) * kx * (xc - bl.Domain_xmin)) + sycl::cos(_DF(2.0) * ky * (yc - bl.Domain_ymin))) *
                 (sycl::cos(_DF(2.0) * kz * (zc - bl.Domain_zmin)) + _DF(2.0));
        break;
    }

    case INCOMP_INIT_POISEUILLE:
    {
        if (prm.init_analytical_steady)
        {
            if (prm.poiseuille_dir == 0)
            {
                real_t eta = bl.DimZ ? (zc - bl.Domain_zmin) / bl.Domain_height : (yc - bl.Domain_ymin) / bl.Domain_width;
                ui = _DF(6.0) * prm.u_bulk * eta * (_DF(1.0) - eta);
            }
            else
            {
                real_t eta = bl.DimZ ? (zc - bl.Domain_zmin) / bl.Domain_height : (xc - bl.Domain_xmin) / bl.Domain_length;
                vi = _DF(6.0) * prm.u_bulk * eta * (_DF(1.0) - eta);
            }
        }
        break;
    }

    case INCOMP_INIT_COUETTE:
    {
        if (prm.init_analytical_steady)
        {
            if (bl.DimZ)
            {
                real_t eta = (zc - bl.Domain_zmin) / bl.Domain_height;
                ui = prm.wall_vel[ZMIN][0] + (prm.wall_vel[ZMAX][0] - prm.wall_vel[ZMIN][0]) * eta;
                vi = prm.wall_vel[ZMIN][1] + (prm.wall_vel[ZMAX][1] - prm.wall_vel[ZMIN][1]) * eta;
            }
            else if (bl.DimY)
            {
                real_t eta = (yc - bl.Domain_ymin) / bl.Domain_width;
                ui = prm.wall_vel[YMIN][0] + (prm.wall_vel[YMAX][0] - prm.wall_vel[YMIN][0]) * eta;
            }
        }
        break;
    }
    }

    u[id] = ui;
    v[id] = vi;
    w[id] = wi;
    p[id] = pi_val;
    p_new[id] = pi_val;
    p_old[id] = pi_val;
    rho[id] = prm.rho1;
    miu[id] = prm.miu1;
    rho_u[id] = prm.rho1;
    rho_v[id] = prm.rho1;
    rho_w[id] = prm.rho1;
}

// =======================================================
// 2. Momentum Convection Kernels (CNTR2, UPW2B, WENO5)
//    Exact port of ConservICLS-Nphase/src/mom.f90
// =======================================================
inline void IncompMomConvCNTR2Kernel(int i, int j, int k, Block bl,
                                     const real_t *u, const real_t *v, const real_t *w,
                                     real_t *RCu, real_t *RCv, real_t *RCw)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    int ip = bl.DimX ? (i + 1) : i;
    int im = bl.DimX ? (i - 1) : i;
    int jp = bl.DimY ? (j + 1) : j;
    int jm = bl.DimY ? (j - 1) : j;
    int kp = bl.DimZ ? (k + 1) : k;
    int km = bl.DimZ ? (k - 1) : k;

    auto U = [&](int ii, int jj, int kk) -> real_t { return u[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto V = [&](int ii, int jj, int kk) -> real_t { return v[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto W = [&](int ii, int jj, int kk) -> real_t { return w[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };

    // X-momentum convection
    real_t rcu = _DF(0.0);
    if (bl.DimX)
    {
        real_t uc = U(i, j, k);
        real_t uuip = _DF(0.25) * (U(ip, j, k) + uc) * (U(ip, j, k) + uc);
        real_t uuim = _DF(0.25) * (U(im, j, k) + uc) * (U(im, j, k) + uc);
        rcu += (-uuip + uuim) * bl._dx;
        if (bl.DimY)
        {
            real_t uvjp = _DF(0.25) * (U(i, jp, k) + uc) * (V(ip, j, k) + V(i, j, k));
            real_t uvjm = _DF(0.25) * (U(i, jm, k) + uc) * (V(ip, jm, k) + V(i, jm, k));
            rcu += (-uvjp + uvjm) * bl._dy;
        }
        if (bl.DimZ)
        {
            real_t uwkp = _DF(0.25) * (U(i, j, kp) + uc) * (W(ip, j, k) + W(i, j, k));
            real_t uwkm = _DF(0.25) * (U(i, j, km) + uc) * (W(ip, j, km) + W(i, j, km));
            rcu += (-uwkp + uwkm) * bl._dz;
        }
    }
    RCu[id] = rcu;

    // Y-momentum convection
    real_t rcv = _DF(0.0);
    if (bl.DimY)
    {
        real_t vc = V(i, j, k);
        if (bl.DimX)
        {
            real_t uvip = _DF(0.25) * (U(i, j, k) + U(i, jp, k)) * (vc + V(ip, j, k));
            real_t uvim = _DF(0.25) * (U(im, j, k) + U(im, jp, k)) * (vc + V(im, j, k));
            rcv += (-uvip + uvim) * bl._dx;
        }
        real_t vvjp = _DF(0.25) * (vc + V(i, jp, k)) * (vc + V(i, jp, k));
        real_t vvjm = _DF(0.25) * (vc + V(i, jm, k)) * (vc + V(i, jm, k));
        rcv += (-vvjp + vvjm) * bl._dy;
        if (bl.DimZ)
        {
            real_t wvkp = _DF(0.25) * (W(i, j, k) + W(i, jp, k)) * (V(i, j, kp) + vc);
            real_t wvkm = _DF(0.25) * (W(i, j, km) + W(i, jp, km)) * (V(i, j, km) + vc);
            rcv += (-wvkp + wvkm) * bl._dz;
        }
    }
    RCv[id] = rcv;

    // Z-momentum convection
    real_t rcw = _DF(0.0);
    if (bl.DimZ)
    {
        real_t wc = W(i, j, k);
        if (bl.DimX)
        {
            real_t uwip = _DF(0.25) * (wc + W(ip, j, k)) * (U(i, j, k) + U(i, j, kp));
            real_t uwim = _DF(0.25) * (wc + W(im, j, k)) * (U(im, j, k) + U(im, j, kp));
            rcw += (-uwip + uwim) * bl._dx;
        }
        if (bl.DimY)
        {
            real_t vwjp = _DF(0.25) * (wc + W(i, jp, k)) * (V(i, j, k) + V(i, j, kp));
            real_t vwjm = _DF(0.25) * (wc + W(i, jm, k)) * (V(i, jm, k) + V(i, jm, kp));
            rcw += (-vwjp + vwjm) * bl._dy;
        }
        real_t wwkp = _DF(0.25) * (wc + W(i, j, kp)) * (wc + W(i, j, kp));
        real_t wwkm = _DF(0.25) * (wc + W(i, j, km)) * (wc + W(i, j, km));
        rcw += (-wwkp + wwkm) * bl._dz;
    }
    RCw[id] = rcw;
}

inline void IncompMomConvUPW2BKernel(int i, int j, int k, Block bl,
                                     const real_t *u, const real_t *v, const real_t *w,
                                     real_t *RCu, real_t *RCv, real_t *RCw)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    constexpr real_t beta = _DF(0.5);
    int id = incomp_idx(i, j, k, Xmax, Ymax);
    int ip = bl.DimX ? (i + 1) : i;
    int im = bl.DimX ? (i - 1) : i;
    int jp = bl.DimY ? (j + 1) : j;
    int jm = bl.DimY ? (j - 1) : j;
    int kp = bl.DimZ ? (k + 1) : k;
    int km = bl.DimZ ? (k - 1) : k;

    auto U = [&](int ii, int jj, int kk) -> real_t { return u[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto V = [&](int ii, int jj, int kk) -> real_t { return v[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto W = [&](int ii, int jj, int kk) -> real_t { return w[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto flux_upw = [&](real_t af, real_t ql, real_t qr) -> real_t {
        return af * _DF(0.5) * (ql + qr) - _DF(0.5) * beta * sycl::fabs(af) * (qr - ql);
    };

    real_t rcu = _DF(0.0);
    if (bl.DimX)
    {
        real_t uc = U(i, j, k);
        real_t uuip = flux_upw(_DF(0.5) * (U(ip, j, k) + uc), uc, U(ip, j, k));
        real_t uuim = flux_upw(_DF(0.5) * (U(im, j, k) + uc), U(im, j, k), uc);
        rcu += (-uuip + uuim) * bl._dx;
        if (bl.DimY)
        {
            real_t uvjp = flux_upw(_DF(0.5) * (V(ip, j, k) + V(i, j, k)), uc, U(i, jp, k));
            real_t uvjm = flux_upw(_DF(0.5) * (V(ip, jm, k) + V(i, jm, k)), U(i, jm, k), uc);
            rcu += (-uvjp + uvjm) * bl._dy;
        }
        if (bl.DimZ)
        {
            real_t uwkp = flux_upw(_DF(0.5) * (W(ip, j, k) + W(i, j, k)), uc, U(i, j, kp));
            real_t uwkm = flux_upw(_DF(0.5) * (W(ip, j, km) + W(i, j, km)), U(i, j, km), uc);
            rcu += (-uwkp + uwkm) * bl._dz;
        }
    }
    RCu[id] = rcu;

    real_t rcv = _DF(0.0);
    if (bl.DimY)
    {
        real_t vc = V(i, j, k);
        if (bl.DimX)
        {
            real_t uvip = flux_upw(_DF(0.5) * (U(i, j, k) + U(i, jp, k)), vc, V(ip, j, k));
            real_t uvim = flux_upw(_DF(0.5) * (U(im, j, k) + U(im, jp, k)), V(im, j, k), vc);
            rcv += (-uvip + uvim) * bl._dx;
        }
        real_t vvjp = flux_upw(_DF(0.5) * (vc + V(i, jp, k)), vc, V(i, jp, k));
        real_t vvjm = flux_upw(_DF(0.5) * (vc + V(i, jm, k)), V(i, jm, k), vc);
        rcv += (-vvjp + vvjm) * bl._dy;
        if (bl.DimZ)
        {
            real_t wvkp = flux_upw(_DF(0.5) * (W(i, j, k) + W(i, jp, k)), vc, V(i, j, kp));
            real_t wvkm = flux_upw(_DF(0.5) * (W(i, j, km) + W(i, jp, km)), V(i, j, km), vc);
            rcv += (-wvkp + wvkm) * bl._dz;
        }
    }
    RCv[id] = rcv;

    real_t rcw = _DF(0.0);
    if (bl.DimZ)
    {
        real_t wc = W(i, j, k);
        if (bl.DimX)
        {
            real_t uwip = flux_upw(_DF(0.5) * (U(i, j, k) + U(i, j, kp)), wc, W(ip, j, k));
            real_t uwim = flux_upw(_DF(0.5) * (U(im, j, k) + U(im, j, kp)), W(im, j, k), wc);
            rcw += (-uwip + uwim) * bl._dx;
        }
        if (bl.DimY)
        {
            real_t vwjp = flux_upw(_DF(0.5) * (V(i, j, k) + V(i, j, kp)), wc, W(i, jp, k));
            real_t vwjm = flux_upw(_DF(0.5) * (V(i, jm, k) + V(i, jm, kp)), W(i, jm, k), wc);
            rcw += (-vwjp + vwjm) * bl._dy;
        }
        real_t wwkp = flux_upw(_DF(0.5) * (wc + W(i, j, kp)), wc, W(i, j, kp));
        real_t wwkm = flux_upw(_DF(0.5) * (wc + W(i, j, km)), W(i, j, km), wc);
        rcw += (-wwkp + wwkm) * bl._dz;
    }
    RCw[id] = rcw;
}

inline real_t incomp_weno5_deriv(real_t v1, real_t v2, real_t v3, real_t v4, real_t v5)
{
    constexpr real_t eps = _DF(1.0e-6);
    real_t d1 = v1 - _DF(2.0) * v2 + v3;
    real_t d2 = v1 - _DF(4.0) * v2 + _DF(3.0) * v3;
    real_t S1 = (_DF(13.0) / _DF(12.0)) * d1 * d1 + _DF(0.25) * d2 * d2;

    real_t e1 = v2 - _DF(2.0) * v3 + v4;
    real_t e2 = v2 - v4;
    real_t S2 = (_DF(13.0) / _DF(12.0)) * e1 * e1 + _DF(0.25) * e2 * e2;

    real_t f1 = v3 - _DF(2.0) * v4 + v5;
    real_t f2 = _DF(3.0) * v3 - _DF(4.0) * v4 + v5;
    real_t S3 = (_DF(13.0) / _DF(12.0)) * f1 * f1 + _DF(0.25) * f2 * f2;

    real_t a1 = _DF(0.1) / ((eps + S1) * (eps + S1));
    real_t a2 = _DF(0.6) / ((eps + S2) * (eps + S2));
    real_t a3 = _DF(0.3) / ((eps + S3) * (eps + S3));
    real_t inv_a = _DF(1.0) / (a1 + a2 + a3);

    real_t q1 = (_DF(1.0) / _DF(3.0)) * v1 - (_DF(7.0) / _DF(6.0)) * v2 + (_DF(11.0) / _DF(6.0)) * v3;
    real_t q2 = (-_DF(1.0) / _DF(6.0)) * v2 + (_DF(5.0) / _DF(6.0)) * v3 + (_DF(1.0) / _DF(3.0)) * v4;
    real_t q3 = (_DF(1.0) / _DF(3.0)) * v3 + (_DF(5.0) / _DF(6.0)) * v4 - (_DF(1.0) / _DF(6.0)) * v5;

    return (a1 * q1 + a2 * q2 + a3 * q3) * inv_a;
}

inline void IncompMomConvWENO5Kernel(int i, int j, int k, Block bl,
                                     const real_t *u, const real_t *v, const real_t *w,
                                     real_t *RCu, real_t *RCv, real_t *RCw)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    int ip = bl.DimX ? (i + 1) : i;
    int im = bl.DimX ? (i - 1) : i;
    int jp = bl.DimY ? (j + 1) : j;
    int jm = bl.DimY ? (j - 1) : j;
    int kp = bl.DimZ ? (k + 1) : k;
    int km = bl.DimZ ? (k - 1) : k;

    auto U = [&](int ii, int jj, int kk) -> real_t { return u[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto V = [&](int ii, int jj, int kk) -> real_t { return v[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto W = [&](int ii, int jj, int kk) -> real_t { return w[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };

    auto advect_scalar = [&](const real_t *f, real_t wu, real_t wv, real_t ww) -> real_t {
        auto F = [&](int ii, int jj, int kk) -> real_t { return f[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
        real_t conv = _DF(0.0);
        if (bl.DimX)
        {
            real_t df = (wu > _DF(0.0))
                            ? incomp_weno5_deriv((F(i - 2, j, k) - F(i - 3, j, k)) * bl._dx,
                                                 (F(i - 1, j, k) - F(i - 2, j, k)) * bl._dx,
                                                 (F(i, j, k) - F(i - 1, j, k)) * bl._dx,
                                                 (F(i + 1, j, k) - F(i, j, k)) * bl._dx,
                                                 (F(i + 2, j, k) - F(i + 1, j, k)) * bl._dx)
                            : incomp_weno5_deriv((F(i + 3, j, k) - F(i + 2, j, k)) * bl._dx,
                                                 (F(i + 2, j, k) - F(i + 1, j, k)) * bl._dx,
                                                 (F(i + 1, j, k) - F(i, j, k)) * bl._dx,
                                                 (F(i, j, k) - F(i - 1, j, k)) * bl._dx,
                                                 (F(i - 1, j, k) - F(i - 2, j, k)) * bl._dx);
            conv += wu * df;
        }
        if (bl.DimY)
        {
            real_t df = (wv > _DF(0.0))
                            ? incomp_weno5_deriv((F(i, j - 2, k) - F(i, j - 3, k)) * bl._dy,
                                                 (F(i, j - 1, k) - F(i, j - 2, k)) * bl._dy,
                                                 (F(i, j, k) - F(i, j - 1, k)) * bl._dy,
                                                 (F(i, j + 1, k) - F(i, j, k)) * bl._dy,
                                                 (F(i, j + 2, k) - F(i, j + 1, k)) * bl._dy)
                            : incomp_weno5_deriv((F(i, j + 3, k) - F(i, j + 2, k)) * bl._dy,
                                                 (F(i, j + 2, k) - F(i, j + 1, k)) * bl._dy,
                                                 (F(i, j + 1, k) - F(i, j, k)) * bl._dy,
                                                 (F(i, j, k) - F(i, j - 1, k)) * bl._dy,
                                                 (F(i, j - 1, k) - F(i, j - 2, k)) * bl._dy);
            conv += wv * df;
        }
        if (bl.DimZ)
        {
            real_t df = (ww > _DF(0.0))
                            ? incomp_weno5_deriv((F(i, j, k - 2) - F(i, j, k - 3)) * bl._dz,
                                                 (F(i, j, k - 1) - F(i, j, k - 2)) * bl._dz,
                                                 (F(i, j, k) - F(i, j, k - 1)) * bl._dz,
                                                 (F(i, j, k + 1) - F(i, j, k)) * bl._dz,
                                                 (F(i, j, k + 2) - F(i, j, k + 1)) * bl._dz)
                            : incomp_weno5_deriv((F(i, j, k + 3) - F(i, j, k + 2)) * bl._dz,
                                                 (F(i, j, k + 2) - F(i, j, k + 1)) * bl._dz,
                                                 (F(i, j, k + 1) - F(i, j, k)) * bl._dz,
                                                 (F(i, j, k) - F(i, j, k - 1)) * bl._dz,
                                                 (F(i, j, k - 1) - F(i, j, k - 2)) * bl._dz);
            conv += ww * df;
        }
        return -conv;
    };

    if (bl.DimX)
    {
        real_t wu = U(i, j, k);
        real_t wv = bl.DimY ? _DF(0.25) * (V(i, j, k) + V(ip, j, k) + V(i, jm, k) + V(ip, jm, k)) : _DF(0.0);
        real_t ww = bl.DimZ ? _DF(0.25) * (W(i, j, k) + W(ip, j, k) + W(i, j, km) + W(ip, j, km)) : _DF(0.0);
        RCu[id] = advect_scalar(u, wu, wv, ww);
    }
    else
        RCu[id] = _DF(0.0);

    if (bl.DimY)
    {
        real_t wu = bl.DimX ? _DF(0.25) * (U(i, j, k) + U(i, jp, k) + U(im, j, k) + U(im, jp, k)) : _DF(0.0);
        real_t wv = V(i, j, k);
        real_t ww = bl.DimZ ? _DF(0.25) * (W(i, j, k) + W(i, jp, k) + W(i, j, km) + W(i, jp, km)) : _DF(0.0);
        RCv[id] = advect_scalar(v, wu, wv, ww);
    }
    else
        RCv[id] = _DF(0.0);

    if (bl.DimZ)
    {
        real_t wu = bl.DimX ? _DF(0.25) * (U(i, j, k) + U(i, j, kp) + U(im, j, k) + U(im, j, kp)) : _DF(0.0);
        real_t wv = bl.DimY ? _DF(0.25) * (V(i, j, k) + V(i, j, kp) + V(i, jm, k) + V(i, jm, kp)) : _DF(0.0);
        real_t ww = W(i, j, k);
        RCw[id] = advect_scalar(w, wu, wv, ww);
    }
    else
        RCw[id] = _DF(0.0);
}

// =======================================================
// 3. Momentum Diffusion + Gravity + Body Force Kernel
//    Exact port of ConservICLS delta_diff + NS_grav
// =======================================================
inline void IncompMomDiffGravKernel(int i, int j, int k, Block bl, IncompParams prm,
                                    const real_t *u, const real_t *v, const real_t *w,
                                    const real_t *miu,
                                    const real_t *rho_u, const real_t *rho_v, const real_t *rho_w,
                                    real_t *du_new, real_t *dv_new, real_t *dw_new)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    int ip = bl.DimX ? (i + 1) : i;
    int im = bl.DimX ? (i - 1) : i;
    int jp = bl.DimY ? (j + 1) : j;
    int jm = bl.DimY ? (j - 1) : j;
    int kp = bl.DimZ ? (k + 1) : k;
    int km = bl.DimZ ? (k - 1) : k;

    auto U = [&](int ii, int jj, int kk) -> real_t { return u[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto V = [&](int ii, int jj, int kk) -> real_t { return v[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto W = [&](int ii, int jj, int kk) -> real_t { return w[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };
    auto M = [&](int ii, int jj, int kk) -> real_t { return miu[incomp_idx(ii, jj, kk, Xmax, Ymax)]; };

    real_t mc = M(i, j, k);

    // X-component diffusion + gravity + body force
    if (bl.DimX)
    {
        real_t uc = U(i, j, k);
        real_t dudxp = (U(ip, j, k) - uc) * bl._dx;
        real_t dudxm = (uc - U(im, j, k)) * bl._dx;
        real_t rd = _DF(2.0) * (dudxp * M(ip, j, k) - dudxm * mc) * bl._dx;

        if (bl.DimY)
        {
            real_t dudyp = (U(i, jp, k) - uc) * bl._dy;
            real_t dudym = (uc - U(i, jm, k)) * bl._dy;
            real_t dvdxp = (V(ip, j, k) - V(i, j, k)) * bl._dx;
            real_t dvdxm = (V(ip, jm, k) - V(i, jm, k)) * bl._dx;
            real_t ma1 = _DF(0.25) * (mc + M(i, jm, k) + M(ip, jm, k) + M(ip, j, k));
            real_t ma2 = _DF(0.25) * (mc + M(i, jp, k) + M(ip, jp, k) + M(ip, j, k));
            rd += ((dudyp + dvdxp) * ma2 - (dudym + dvdxm) * ma1) * bl._dy;
        }
        if (bl.DimZ)
        {
            real_t dudzp = (U(i, j, kp) - uc) * bl._dz;
            real_t dudzm = (uc - U(i, j, km)) * bl._dz;
            real_t dwdxp = (W(ip, j, k) - W(i, j, k)) * bl._dx;
            real_t dwdxm = (W(ip, j, km) - W(i, j, km)) * bl._dx;
            real_t ma3 = _DF(0.25) * (mc + M(i, j, km) + M(ip, j, km) + M(ip, j, k));
            real_t ma4 = _DF(0.25) * (mc + M(i, j, kp) + M(ip, j, kp) + M(ip, j, k));
            rd += ((dudzp + dwdxp) * ma4 - (dudzm + dwdxm) * ma3) * bl._dz;
        }
        real_t rgu = prm.iFr * (_DF(1.0) - prm.rho_avr / rho_u[id]) * prm.g_unit[0] +
                     prm.body_force[0] / rho_u[id];
        du_new[id] += prm.visc * (rd / rho_u[id]) + rgu;
    }

    // Y-component diffusion + gravity + body force
    if (bl.DimY)
    {
        real_t vc = V(i, j, k);
        real_t dvdyp = (V(i, jp, k) - vc) * bl._dy;
        real_t dvdym = (vc - V(i, jm, k)) * bl._dy;
        real_t rd = _DF(2.0) * (dvdyp * M(i, jp, k) - dvdym * mc) * bl._dy;

        if (bl.DimX)
        {
            real_t dvdxp = (V(ip, j, k) - vc) * bl._dx;
            real_t dvdxm = (vc - V(im, j, k)) * bl._dx;
            real_t dudyp = (U(i, jp, k) - U(i, j, k)) * bl._dy;
            real_t dudym = (U(im, jp, k) - U(im, j, k)) * bl._dy;
            real_t ma2 = _DF(0.25) * (mc + M(i, jp, k) + M(ip, jp, k) + M(ip, j, k));
            real_t ma5 = _DF(0.25) * (mc + M(i, jp, k) + M(im, jp, k) + M(im, j, k));
            rd += ((dvdxp + dudyp) * ma2 - (dvdxm + dudym) * ma5) * bl._dx;
        }
        if (bl.DimZ)
        {
            real_t dvdzp = (V(i, j, kp) - vc) * bl._dz;
            real_t dvdzm = (vc - V(i, j, km)) * bl._dz;
            real_t dwdyp = (W(i, jp, k) - W(i, j, k)) * bl._dy;
            real_t dwdym = (W(i, jp, km) - W(i, j, km)) * bl._dy;
            real_t ma6 = _DF(0.25) * (mc + M(i, j, km) + M(i, jp, km) + M(i, jp, k));
            real_t ma7 = _DF(0.25) * (mc + M(i, j, kp) + M(i, jp, kp) + M(i, jp, k));
            rd += ((dvdzp + dwdyp) * ma7 - (dvdzm + dwdym) * ma6) * bl._dz;
        }
        real_t rgv = prm.iFr * (_DF(1.0) - prm.rho_avr / rho_v[id]) * prm.g_unit[1] +
                     prm.body_force[1] / rho_v[id];
        dv_new[id] += prm.visc * (rd / rho_v[id]) + rgv;
    }

    // Z-component diffusion + gravity + body force
    if (bl.DimZ)
    {
        real_t wc = W(i, j, k);
        real_t dwdzp = (W(i, j, kp) - wc) * bl._dz;
        real_t dwdzm = (wc - W(i, j, km)) * bl._dz;
        real_t rd = _DF(2.0) * (dwdzp * M(i, j, kp) - dwdzm * mc) * bl._dz;

        if (bl.DimX)
        {
            real_t dwdxp = (W(ip, j, k) - wc) * bl._dx;
            real_t dwdxm = (wc - W(im, j, k)) * bl._dx;
            real_t dudzp = (U(i, j, kp) - U(i, j, k)) * bl._dz;
            real_t dudzm = (U(im, j, kp) - U(im, j, k)) * bl._dz;
            real_t ma4 = _DF(0.25) * (mc + M(i, j, kp) + M(ip, j, kp) + M(ip, j, k));
            real_t ma8 = _DF(0.25) * (mc + M(i, j, kp) + M(im, j, kp) + M(im, j, k));
            rd += ((dwdxp + dudzp) * ma4 - (dwdxm + dudzm) * ma8) * bl._dx;
        }
        if (bl.DimY)
        {
            real_t dwdyp = (W(i, jp, k) - wc) * bl._dy;
            real_t dwdym = (wc - W(i, jm, k)) * bl._dy;
            real_t dvdzp = (V(i, j, kp) - V(i, j, k)) * bl._dz;
            real_t dvdzm = (V(i, jm, kp) - V(i, jm, k)) * bl._dz;
            real_t ma7 = _DF(0.25) * (mc + M(i, j, kp) + M(i, jp, kp) + M(i, jp, k));
            real_t ma9 = _DF(0.25) * (mc + M(i, j, kp) + M(i, jm, kp) + M(i, jm, k));
            rd += ((dwdyp + dvdzp) * ma7 - (dwdym + dvdzm) * ma9) * bl._dy;
        }
        real_t rgw = prm.iFr * prm.g_unit[2] + prm.body_force[2] / rho_w[id];
        dw_new[id] += prm.visc * (rd / rho_w[id]) + rgw;
    }
}

// =======================================================
// 4. AB2 Predictor (u -> u**) & Dodd-Ferrante Pressure Split (u** -> u*)
// =======================================================
inline void IncompAB2Star2Kernel(int i, int j, int k, Block bl,
                                 real_t dt, real_t ab1, real_t ab2_c,
                                 const real_t *u, const real_t *v, const real_t *w,
                                 const real_t *du_new, const real_t *dv_new, const real_t *dw_new,
                                 real_t *du_old, real_t *dv_old, real_t *dw_old,
                                 real_t *u2, real_t *v2, real_t *w2)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t dux = du_new[id], duy = dv_new[id], duz = dw_new[id];
    u2[id] = bl.DimX ? (u[id] + dt * (ab1 * dux + ab2_c * du_old[id])) : _DF(0.0);
    v2[id] = bl.DimY ? (v[id] + dt * (ab1 * duy + ab2_c * dv_old[id])) : _DF(0.0);
    w2[id] = bl.DimZ ? (w[id] + dt * (ab1 * duz + ab2_c * dw_old[id])) : _DF(0.0);

    du_old[id] = dux;
    dv_old[id] = duy;
    dw_old[id] = duz;
}

inline void IncompApplyPhatKernel(int i, int j, int k, Block bl, real_t dt, real_t inv_rho0,
                                  const real_t *u2, const real_t *v2, const real_t *w2,
                                  const real_t *p_hat,
                                  const real_t *rho_u, const real_t *rho_v, const real_t *rho_w,
                                  real_t *u_star, real_t *v_star, real_t *w_star)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t pc = p_hat[id];

    if (bl.DimX)
    {
        real_t dpdx = (p_hat[incomp_idx(i + 1, j, k, Xmax, Ymax)] - pc) * bl._dx;
        u_star[id] = u2[id] - dt * (_DF(1.0) / rho_u[id] - inv_rho0) * dpdx;
    }
    else
        u_star[id] = _DF(0.0);

    if (bl.DimY)
    {
        real_t dpdy = (p_hat[incomp_idx(i, j + 1, k, Xmax, Ymax)] - pc) * bl._dy;
        v_star[id] = v2[id] - dt * (_DF(1.0) / rho_v[id] - inv_rho0) * dpdy;
    }
    else
        v_star[id] = _DF(0.0);

    if (bl.DimZ)
    {
        real_t dpdz = (p_hat[incomp_idx(i, j, k + 1, Xmax, Ymax)] - pc) * bl._dz;
        w_star[id] = w2[id] - dt * (_DF(1.0) / rho_w[id] - inv_rho0) * dpdz;
    }
    else
        w_star[id] = _DF(0.0);
}

// =======================================================
// 5. Poisson RHS (fillps) & Velocity Correction (correc)
// =======================================================
inline void IncompFillPsKernel(int i, int j, int k, Block bl, real_t coef,
                               const real_t *u_star, const real_t *v_star, const real_t *w_star,
                               real_t *p_rhs)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t div = _DF(0.0);
    if (bl.DimX)
        div += (u_star[id] - u_star[incomp_idx(i - 1, j, k, Xmax, Ymax)]) * bl._dx;
    if (bl.DimY)
        div += (v_star[id] - v_star[incomp_idx(i, j - 1, k, Xmax, Ymax)]) * bl._dy;
    if (bl.DimZ)
        div += (w_star[id] - w_star[incomp_idx(i, j, k - 1, Xmax, Ymax)]) * bl._dz;
    p_rhs[id] = coef * div;
}

inline void IncompCorrecKernel(int i, int j, int k, Block bl, real_t dt_over_rho0,
                               const real_t *u_star, const real_t *v_star, const real_t *w_star,
                               const real_t *p,
                               real_t *u, real_t *v, real_t *w)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t pc = p[id];
    if (bl.DimX)
        u[id] = u_star[id] - dt_over_rho0 * bl._dx * (p[incomp_idx(i + 1, j, k, Xmax, Ymax)] - pc);
    else
        u[id] = _DF(0.0);
    if (bl.DimY)
        v[id] = v_star[id] - dt_over_rho0 * bl._dy * (p[incomp_idx(i, j + 1, k, Xmax, Ymax)] - pc);
    else
        v[id] = _DF(0.0);
    if (bl.DimZ)
        w[id] = w_star[id] - dt_over_rho0 * bl._dz * (p[incomp_idx(i, j, k + 1, Xmax, Ymax)] - pc);
    else
        w[id] = _DF(0.0);
}

// =======================================================
// 6. Cell-Center Interpolation for XFluids VTI/PLT Output
// =======================================================
inline void IncompAvgVelCenterKernel(int i, int j, int k, Block bl,
                                     const real_t *u, const real_t *v, const real_t *w,
                                     const real_t *p, const real_t *rho,
                                     real_t *uc, real_t *vc, real_t *wc,
                                     real_t *pc, real_t *rhoc)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    uc[id] = bl.DimX ? _DF(0.5) * (u[id] + u[incomp_idx(i - 1, j, k, Xmax, Ymax)]) : _DF(0.0);
    vc[id] = bl.DimY ? _DF(0.5) * (v[id] + v[incomp_idx(i, j - 1, k, Xmax, Ymax)]) : _DF(0.0);
    wc[id] = bl.DimZ ? _DF(0.5) * (w[id] + w[incomp_idx(i, j, k - 1, Xmax, Ymax)]) : _DF(0.0);
    pc[id] = p[id];
    rhoc[id] = rho[id];
}

// =======================================================
// 7. Staggered MAC Physical Boundary Condition Kernels
//    (Applied per axis along global domain boundaries;
//     internal MPI faces are exchanged before physical BCs.)
// =======================================================
inline void IncompApplyBCUVWX(int g, int j, int k, Block bl, IncompParams prm,
                              BConditions bc_lo, BConditions bc_hi,
                              bool do_lo, bool do_hi,
                              real_t *u, real_t *v, real_t *w)
{
    MARCO_DOMAIN_GHOST();
    if (g >= Bwidth_X || j >= Ymax || k >= Zmax)
        return;

    // Lower X boundary (ghost indices i = 0 .. Bwidth_X - 1; face i = Bwidth_X - 1 lies on x = xmin)
    if (do_lo)
    {
        int i_gh = Bwidth_X - 1 - g; // g=0 -> Bwidth_X-1 (boundary face), g=1 -> Bwidth_X-2, ...
        int i_in = Bwidth_X + g;     // mirrored interior cell
        int id_g = incomp_idx(i_gh, j, k, Xmax, Ymax);
        int id_m = incomp_idx(i_in, j, k, Xmax, Ymax);

        if (bc_lo == Periodic)
        {
            int id_src = incomp_idx(i_gh + X_inner, j, k, Xmax, Ymax);
            u[id_g] = u[id_src];
            v[id_g] = v[id_src];
            w[id_g] = w[id_src];
        }
        else if (bc_lo == nslipWall || bc_lo == viscWall)
        {
            if (g == 0)
                u[id_g] = _DF(0.0); // no-penetration right on face x = xmin
            else
                u[id_g] = -u[incomp_idx(Bwidth_X + g - 1, j, k, Xmax, Ymax)];
            v[id_g] = _DF(2.0) * prm.wall_vel[XMIN][1] - v[id_m];
            w[id_g] = _DF(2.0) * prm.wall_vel[XMIN][2] - w[id_m];
        }
        else if (bc_lo == slipWall || bc_lo == Symmetry)
        {
            if (g == 0)
                u[id_g] = _DF(0.0);
            else
                u[id_g] = -u[incomp_idx(Bwidth_X + g - 1, j, k, Xmax, Ymax)];
            v[id_g] = v[id_m];
            w[id_g] = w[id_m];
        }
        else if (bc_lo == Inflow)
        {
            u[id_g] = prm.wall_vel[XMIN][0];
            v[id_g] = _DF(2.0) * prm.wall_vel[XMIN][1] - v[id_m];
            w[id_g] = _DF(2.0) * prm.wall_vel[XMIN][2] - w[id_m];
        }
        else if (bc_lo == Outflow)
        {
            int id_0 = incomp_idx(Bwidth_X, j, k, Xmax, Ymax);
            u[id_g] = u[id_0];
            v[id_g] = v[id_0];
            w[id_g] = w[id_0];
        }
    }

    // Upper X boundary (face i = Bwidth_X + X_inner - 1 lies on x = xmax; ghosts i = Bwidth_X + X_inner .. Xmax - 1)
    if (do_hi)
    {
        int i_face = Bwidth_X + X_inner - 1;
        int i_gh = Bwidth_X + X_inner + g;
        int i_in = i_face - g;
        int id_g = incomp_idx(i_gh, j, k, Xmax, Ymax);
        int id_m = incomp_idx(i_in, j, k, Xmax, Ymax);

        if (bc_hi == Periodic)
        {
            int id_src = incomp_idx(i_gh - X_inner, j, k, Xmax, Ymax);
            u[id_g] = u[id_src];
            v[id_g] = v[id_src];
            w[id_g] = w[id_src];
        }
        else if (bc_hi == nslipWall || bc_hi == viscWall)
        {
            if (g == 0)
                u[incomp_idx(i_face, j, k, Xmax, Ymax)] = _DF(0.0);
            u[id_g] = -u[incomp_idx(i_face - 1 - g, j, k, Xmax, Ymax)];
            v[id_g] = _DF(2.0) * prm.wall_vel[XMAX][1] - v[id_m];
            w[id_g] = _DF(2.0) * prm.wall_vel[XMAX][2] - w[id_m];
        }
        else if (bc_hi == slipWall || bc_hi == Symmetry)
        {
            if (g == 0)
                u[incomp_idx(i_face, j, k, Xmax, Ymax)] = _DF(0.0);
            u[id_g] = -u[incomp_idx(i_face - 1 - g, j, k, Xmax, Ymax)];
            v[id_g] = v[id_m];
            w[id_g] = w[id_m];
        }
        else if (bc_hi == Inflow)
        {
            if (g == 0)
                u[incomp_idx(i_face, j, k, Xmax, Ymax)] = prm.wall_vel[XMAX][0];
            u[id_g] = prm.wall_vel[XMAX][0];
            v[id_g] = _DF(2.0) * prm.wall_vel[XMAX][1] - v[id_m];
            w[id_g] = _DF(2.0) * prm.wall_vel[XMAX][2] - w[id_m];
        }
        else if (bc_hi == Outflow)
        {
            int id_f = incomp_idx(i_face, j, k, Xmax, Ymax);
            int id_fm = incomp_idx(i_face - 1, j, k, Xmax, Ymax);
            u[id_g] = _DF(2.0) * u[id_f] - u[id_fm];
            v[id_g] = v[id_f];
            w[id_g] = w[id_f];
        }
    }
}

inline void IncompApplyBCUVWY(int i, int g, int k, Block bl, IncompParams prm,
                              BConditions bc_lo, BConditions bc_hi,
                              bool do_lo, bool do_hi,
                              real_t *u, real_t *v, real_t *w)
{
    MARCO_DOMAIN_GHOST();
    if (i >= Xmax || g >= Bwidth_Y || k >= Zmax)
        return;

    if (do_lo)
    {
        int j_gh = Bwidth_Y - 1 - g;
        int j_in = Bwidth_Y + g;
        int id_g = incomp_idx(i, j_gh, k, Xmax, Ymax);
        int id_m = incomp_idx(i, j_in, k, Xmax, Ymax);

        if (bc_lo == Periodic)
        {
            int id_src = incomp_idx(i, j_gh + Y_inner, k, Xmax, Ymax);
            u[id_g] = u[id_src];
            v[id_g] = v[id_src];
            w[id_g] = w[id_src];
        }
        else if (bc_lo == nslipWall || bc_lo == viscWall)
        {
            u[id_g] = _DF(2.0) * prm.wall_vel[YMIN][0] - u[id_m];
            if (g == 0)
                v[id_g] = _DF(0.0);
            else
                v[id_g] = -v[incomp_idx(i, Bwidth_Y + g - 1, k, Xmax, Ymax)];
            w[id_g] = _DF(2.0) * prm.wall_vel[YMIN][2] - w[id_m];
        }
        else if (bc_lo == slipWall || bc_lo == Symmetry)
        {
            u[id_g] = u[id_m];
            if (g == 0)
                v[id_g] = _DF(0.0);
            else
                v[id_g] = -v[incomp_idx(i, Bwidth_Y + g - 1, k, Xmax, Ymax)];
            w[id_g] = w[id_m];
        }
        else if (bc_lo == Inflow)
        {
            u[id_g] = _DF(2.0) * prm.wall_vel[YMIN][0] - u[id_m];
            v[id_g] = prm.wall_vel[YMIN][1];
            w[id_g] = _DF(2.0) * prm.wall_vel[YMIN][2] - w[id_m];
        }
        else if (bc_lo == Outflow)
        {
            int id_0 = incomp_idx(i, Bwidth_Y, k, Xmax, Ymax);
            u[id_g] = u[id_0];
            v[id_g] = v[id_0];
            w[id_g] = w[id_0];
        }
    }

    if (do_hi)
    {
        int j_face = Bwidth_Y + Y_inner - 1;
        int j_gh = Bwidth_Y + Y_inner + g;
        int j_in = j_face - g;
        int id_g = incomp_idx(i, j_gh, k, Xmax, Ymax);
        int id_m = incomp_idx(i, j_in, k, Xmax, Ymax);

        if (bc_hi == Periodic)
        {
            int id_src = incomp_idx(i, j_gh - Y_inner, k, Xmax, Ymax);
            u[id_g] = u[id_src];
            v[id_g] = v[id_src];
            w[id_g] = w[id_src];
        }
        else if (bc_hi == nslipWall || bc_hi == viscWall)
        {
            u[id_g] = _DF(2.0) * prm.wall_vel[YMAX][0] - u[id_m];
            if (g == 0)
                v[incomp_idx(i, j_face, k, Xmax, Ymax)] = _DF(0.0);
            v[id_g] = -v[incomp_idx(i, j_face - 1 - g, k, Xmax, Ymax)];
            w[id_g] = _DF(2.0) * prm.wall_vel[YMAX][2] - w[id_m];
        }
        else if (bc_hi == slipWall || bc_hi == Symmetry)
        {
            u[id_g] = u[id_m];
            if (g == 0)
                v[incomp_idx(i, j_face, k, Xmax, Ymax)] = _DF(0.0);
            v[id_g] = -v[incomp_idx(i, j_face - 1 - g, k, Xmax, Ymax)];
            w[id_g] = w[id_m];
        }
        else if (bc_hi == Inflow)
        {
            u[id_g] = _DF(2.0) * prm.wall_vel[YMAX][0] - u[id_m];
            if (g == 0)
                v[incomp_idx(i, j_face, k, Xmax, Ymax)] = prm.wall_vel[YMAX][1];
            v[id_g] = prm.wall_vel[YMAX][1];
            w[id_g] = _DF(2.0) * prm.wall_vel[YMAX][2] - w[id_m];
        }
        else if (bc_hi == Outflow)
        {
            int id_f = incomp_idx(i, j_face, k, Xmax, Ymax);
            int id_fm = incomp_idx(i, j_face - 1, k, Xmax, Ymax);
            u[id_g] = u[id_f];
            v[id_g] = _DF(2.0) * v[id_f] - v[id_fm];
            w[id_g] = w[id_f];
        }
    }
}

inline void IncompApplyBCUVWZ(int i, int j, int g, Block bl, IncompParams prm,
                              BConditions bc_lo, BConditions bc_hi,
                              bool do_lo, bool do_hi,
                              real_t *u, real_t *v, real_t *w)
{
    MARCO_DOMAIN_GHOST();
    if (i >= Xmax || j >= Ymax || g >= Bwidth_Z)
        return;

    if (do_lo)
    {
        int k_gh = Bwidth_Z - 1 - g;
        int k_in = Bwidth_Z + g;
        int id_g = incomp_idx(i, j, k_gh, Xmax, Ymax);
        int id_m = incomp_idx(i, j, k_in, Xmax, Ymax);

        if (bc_lo == Periodic)
        {
            int id_src = incomp_idx(i, j, k_gh + Z_inner, Xmax, Ymax);
            u[id_g] = u[id_src];
            v[id_g] = v[id_src];
            w[id_g] = w[id_src];
        }
        else if (bc_lo == nslipWall || bc_lo == viscWall)
        {
            u[id_g] = _DF(2.0) * prm.wall_vel[ZMIN][0] - u[id_m];
            v[id_g] = _DF(2.0) * prm.wall_vel[ZMIN][1] - v[id_m];
            if (g == 0)
                w[id_g] = _DF(0.0);
            else
                w[id_g] = -w[incomp_idx(i, j, Bwidth_Z + g - 1, Xmax, Ymax)];
        }
        else if (bc_lo == slipWall || bc_lo == Symmetry)
        {
            u[id_g] = u[id_m];
            v[id_g] = v[id_m];
            if (g == 0)
                w[id_g] = _DF(0.0);
            else
                w[id_g] = -w[incomp_idx(i, j, Bwidth_Z + g - 1, Xmax, Ymax)];
        }
        else if (bc_lo == Inflow)
        {
            u[id_g] = _DF(2.0) * prm.wall_vel[ZMIN][0] - u[id_m];
            v[id_g] = _DF(2.0) * prm.wall_vel[ZMIN][1] - v[id_m];
            w[id_g] = prm.wall_vel[ZMIN][2];
        }
        else if (bc_lo == Outflow)
        {
            int id_0 = incomp_idx(i, j, Bwidth_Z, Xmax, Ymax);
            u[id_g] = u[id_0];
            v[id_g] = v[id_0];
            w[id_g] = w[id_0];
        }
    }

    if (do_hi)
    {
        int k_face = Bwidth_Z + Z_inner - 1;
        int k_gh = Bwidth_Z + Z_inner + g;
        int k_in = k_face - g;
        int id_g = incomp_idx(i, j, k_gh, Xmax, Ymax);
        int id_m = incomp_idx(i, j, k_in, Xmax, Ymax);

        if (bc_hi == Periodic)
        {
            int id_src = incomp_idx(i, j, k_gh - Z_inner, Xmax, Ymax);
            u[id_g] = u[id_src];
            v[id_g] = v[id_src];
            w[id_g] = w[id_src];
        }
        else if (bc_hi == nslipWall || bc_hi == viscWall)
        {
            u[id_g] = _DF(2.0) * prm.wall_vel[ZMAX][0] - u[id_m];
            v[id_g] = _DF(2.0) * prm.wall_vel[ZMAX][1] - v[id_m];
            if (g == 0)
                w[incomp_idx(i, j, k_face, Xmax, Ymax)] = _DF(0.0);
            w[id_g] = -w[incomp_idx(i, j, k_face - 1 - g, Xmax, Ymax)];
        }
        else if (bc_hi == slipWall || bc_hi == Symmetry)
        {
            u[id_g] = u[id_m];
            v[id_g] = v[id_m];
            if (g == 0)
                w[incomp_idx(i, j, k_face, Xmax, Ymax)] = _DF(0.0);
            w[id_g] = -w[incomp_idx(i, j, k_face - 1 - g, Xmax, Ymax)];
        }
        else if (bc_hi == Inflow)
        {
            u[id_g] = _DF(2.0) * prm.wall_vel[ZMAX][0] - u[id_m];
            v[id_g] = _DF(2.0) * prm.wall_vel[ZMAX][1] - v[id_m];
            if (g == 0)
                w[incomp_idx(i, j, k_face, Xmax, Ymax)] = prm.wall_vel[ZMAX][2];
            w[id_g] = prm.wall_vel[ZMAX][2];
        }
        else if (bc_hi == Outflow)
        {
            int id_f = incomp_idx(i, j, k_face, Xmax, Ymax);
            int id_fm = incomp_idx(i, j, k_face - 1, Xmax, Ymax);
            u[id_g] = u[id_f];
            v[id_g] = v[id_f];
            w[id_g] = _DF(2.0) * w[id_f] - w[id_fm];
        }
    }
}

// Pressure ghost-cell BCs (Periodic / Homogeneous Neumann / Homogeneous Dirichlet at Outflow)
inline void IncompApplyBCPX(int g, int j, int k, Block bl,
                            BConditions bc_lo, BConditions bc_hi,
                            bool do_lo, bool do_hi, real_t *p)
{
    MARCO_DOMAIN_GHOST();
    if (g >= Bwidth_X || j >= Ymax || k >= Zmax)
        return;

    if (do_lo)
    {
        int i_gh = Bwidth_X - 1 - g;
        int i_in = Bwidth_X + g;
        int id_g = incomp_idx(i_gh, j, k, Xmax, Ymax);
        if (bc_lo == Periodic)
            p[id_g] = p[incomp_idx(i_gh + X_inner, j, k, Xmax, Ymax)];
        else if (bc_lo == Outflow)
            p[id_g] = -p[incomp_idx(i_in, j, k, Xmax, Ymax)];
        else
            p[id_g] = p[incomp_idx(i_in, j, k, Xmax, Ymax)];
    }
    if (do_hi)
    {
        int i_face = Bwidth_X + X_inner - 1;
        int i_gh = Bwidth_X + X_inner + g;
        int i_in = i_face - g;
        int id_g = incomp_idx(i_gh, j, k, Xmax, Ymax);
        if (bc_hi == Periodic)
            p[id_g] = p[incomp_idx(i_gh - X_inner, j, k, Xmax, Ymax)];
        else if (bc_hi == Outflow)
            p[id_g] = -p[incomp_idx(i_in, j, k, Xmax, Ymax)];
        else
            p[id_g] = p[incomp_idx(i_in, j, k, Xmax, Ymax)];
    }
}

inline void IncompApplyBCPY(int i, int g, int k, Block bl,
                            BConditions bc_lo, BConditions bc_hi,
                            bool do_lo, bool do_hi, real_t *p)
{
    MARCO_DOMAIN_GHOST();
    if (i >= Xmax || g >= Bwidth_Y || k >= Zmax)
        return;

    if (do_lo)
    {
        int j_gh = Bwidth_Y - 1 - g;
        int j_in = Bwidth_Y + g;
        int id_g = incomp_idx(i, j_gh, k, Xmax, Ymax);
        if (bc_lo == Periodic)
            p[id_g] = p[incomp_idx(i, j_gh + Y_inner, k, Xmax, Ymax)];
        else if (bc_lo == Outflow)
            p[id_g] = -p[incomp_idx(i, j_in, k, Xmax, Ymax)];
        else
            p[id_g] = p[incomp_idx(i, j_in, k, Xmax, Ymax)];
    }
    if (do_hi)
    {
        int j_face = Bwidth_Y + Y_inner - 1;
        int j_gh = Bwidth_Y + Y_inner + g;
        int j_in = j_face - g;
        int id_g = incomp_idx(i, j_gh, k, Xmax, Ymax);
        if (bc_hi == Periodic)
            p[id_g] = p[incomp_idx(i, j_gh - Y_inner, k, Xmax, Ymax)];
        else if (bc_hi == Outflow)
            p[id_g] = -p[incomp_idx(i, j_in, k, Xmax, Ymax)];
        else
            p[id_g] = p[incomp_idx(i, j_in, k, Xmax, Ymax)];
    }
}

inline void IncompApplyBCPZ(int i, int j, int g, Block bl,
                            BConditions bc_lo, BConditions bc_hi,
                            bool do_lo, bool do_hi, real_t *p)
{
    MARCO_DOMAIN_GHOST();
    if (i >= Xmax || j >= Ymax || g >= Bwidth_Z)
        return;

    if (do_lo)
    {
        int k_gh = Bwidth_Z - 1 - g;
        int k_in = Bwidth_Z + g;
        int id_g = incomp_idx(i, j, k_gh, Xmax, Ymax);
        if (bc_lo == Periodic)
            p[id_g] = p[incomp_idx(i, j, k_gh + Z_inner, Xmax, Ymax)];
        else if (bc_lo == Outflow)
            p[id_g] = -p[incomp_idx(i, j, k_in, Xmax, Ymax)];
        else
            p[id_g] = p[incomp_idx(i, j, k_in, Xmax, Ymax)];
    }
    if (do_hi)
    {
        int k_face = Bwidth_Z + Z_inner - 1;
        int k_gh = Bwidth_Z + Z_inner + g;
        int k_in = k_face - g;
        int id_g = incomp_idx(i, j, k_gh, Xmax, Ymax);
        if (bc_hi == Periodic)
            p[id_g] = p[incomp_idx(i, j, k_gh - Z_inner, Xmax, Ymax)];
        else if (bc_hi == Outflow)
            p[id_g] = -p[incomp_idx(i, j, k_in, Xmax, Ymax)];
        else
            p[id_g] = p[incomp_idx(i, j, k_in, Xmax, Ymax)];
    }
}
