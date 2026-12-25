#pragma once

#include "Multiphase_setup.h"
#include "single-phase/Incomp_kernels.hpp"

// =======================================================
//  SYCL Device Kernels for Two-Phase ICLS & N-Phase HRLS
//  Direct port of ConservICLS-Nphase (levelset.f90,
//  interface.f90, hyperPDE.f90, hrls.f90) in XFluids style.
// =======================================================

inline real_t mp_H_smooth(real_t phi, real_t eps_h)
{
    if (phi < -eps_h)
        return _DF(0.0);
    if (phi > eps_h)
        return _DF(1.0);
    return _DF(0.5) * (_DF(1.0) + phi / eps_h + sycl::sin(pi * phi / eps_h) / pi);
}

inline real_t mp_D_smooth(real_t phi, real_t eps_h)
{
    if (sycl::fabs(phi) <= eps_h)
        return _DF(0.5) * (_DF(1.0) + sycl::cos(pi * phi / eps_h)) / eps_h;
    return _DF(0.0);
}

// 5th-order Jiang-Shu HJ-WENO5 left/right derivatives from 7-point stencil f[0..6] (s = -3..3)
inline void mp_weno5_pm(const real_t f[7], real_t inv_h, real_t &dfm, real_t &dfp)
{
    real_t d[6];
    for (int m = 0; m < 6; ++m)
        d[m] = (f[m + 1] - f[m]) * inv_h;

    auto eval_one = [](real_t v1, real_t v2, real_t v3, real_t v4, real_t v5) -> real_t {
        real_t m2 = sycl::fmax(sycl::fmax(sycl::fmax(v1 * v1, v2 * v2), sycl::fmax(v3 * v3, v4 * v4)), v5 * v5);
        real_t epsw = _DF(1.0e-6) * m2 + _DF(1.0e-30);
        real_t t1a = v1 - _DF(2.0) * v2 + v3;
        real_t t1b = v1 - _DF(4.0) * v2 + _DF(3.0) * v3;
        real_t s1 = (_DF(13.0) / _DF(12.0)) * t1a * t1a + _DF(0.25) * t1b * t1b;

        real_t t2a = v2 - _DF(2.0) * v3 + v4;
        real_t t2b = v2 - v4;
        real_t s2 = (_DF(13.0) / _DF(12.0)) * t2a * t2a + _DF(0.25) * t2b * t2b;

        real_t t3a = v3 - _DF(2.0) * v4 + v5;
        real_t t3b = _DF(3.0) * v3 - _DF(4.0) * v4 + v5;
        real_t s3 = (_DF(13.0) / _DF(12.0)) * t3a * t3a + _DF(0.25) * t3b * t3b;

        real_t a1 = _DF(0.1) / ((epsw + s1) * (epsw + s1));
        real_t a2 = _DF(0.6) / ((epsw + s2) * (epsw + s2));
        real_t a3 = _DF(0.3) / ((epsw + s3) * (epsw + s3));
        real_t inv_a = _DF(1.0) / (a1 + a2 + a3);

        real_t q1 = (_DF(1.0) / _DF(3.0)) * v1 - (_DF(7.0) / _DF(6.0)) * v2 + (_DF(11.0) / _DF(6.0)) * v3;
        real_t q2 = (-_DF(1.0) / _DF(6.0)) * v2 + (_DF(5.0) / _DF(6.0)) * v3 + (_DF(1.0) / _DF(3.0)) * v4;
        real_t q3 = (_DF(1.0) / _DF(3.0)) * v3 + (_DF(5.0) / _DF(6.0)) * v4 - (_DF(1.0) / _DF(6.0)) * v5;

        return (a1 * q1 + a2 * q2 + a3 * q3) * inv_a;
    };

    // Left-biased D^- uses d[0..4] (i-3..i+2); Right-biased D^+ uses d[5..1] reversed
    dfm = eval_one(d[0], d[1], d[2], d[3], d[4]);
    dfp = eval_one(d[5], d[4], d[3], d[2], d[1]);
}

inline real_t mp_C_op(real_t phi_val, int chi_val, int r_phase)
{
    return (chi_val == r_phase) ? phi_val : -phi_val;
}

// Local Euclidean signed distance C_op_tj near triple junctions (exact hrls.f90)
inline real_t mp_C_op_tj(const real_t *phi_in, const int *chi_in,
                         int ip, int jp, int kp, int r_phase,
                         Block bl, real_t nb2, bool wet_mode)
{
    int id0 = incomp_idx(ip, jp, kp, bl.Xmax, bl.Ymax);
    if (chi_in[id0] == r_phase)
        return phi_in[id0];
    if (r_phase == 1 && wet_mode)
        return -phi_in[id0];

    int rad = 3;
    int ilo = bl.DimX ? sycl::max(0, ip - rad) : ip;
    int ihi = bl.DimX ? sycl::min(bl.Xmax - 1, ip + rad) : ip;
    int jlo = bl.DimY ? sycl::max(0, jp - rad) : jp;
    int jhi = bl.DimY ? sycl::min(bl.Ymax - 1, jp + rad) : jp;
    int klo = bl.DimZ ? sycl::max(0, kp - rad) : kp;
    int khi = bl.DimZ ? sycl::min(bl.Zmax - 1, kp + rad) : kp;

    real_t dmin = nb2;
    bool found = false;
    for (int k2 = klo; k2 <= khi; ++k2)
    {
        real_t ddz = bl.DimZ ? real_t(kp - k2) * bl.dz : _DF(0.0);
        for (int j2 = jlo; j2 <= jhi; ++j2)
        {
            real_t ddy = bl.DimY ? real_t(jp - j2) * bl.dy : _DF(0.0);
            for (int i2 = ilo; i2 <= ihi; ++i2)
            {
                int id2 = incomp_idx(i2, j2, k2, bl.Xmax, bl.Ymax);
                if (chi_in[id2] == r_phase)
                {
                    real_t ddx = bl.DimX ? real_t(ip - i2) * bl.dx : _DF(0.0);
                    real_t dval = sycl::sqrt(ddx * ddx + ddy * ddy + ddz * ddz) - phi_in[id2];
                    if (dval < dmin)
                    {
                        dmin = dval;
                        found = true;
                    }
                }
            }
        }
    }
    return found ? -sycl::fmax(_DF(0.0), dmin) : -nb2;
}

inline void mp_get_local_phases(const int *chi_arr, int i, int j, int k, Block bl,
                                int &nloc, int xloc[27])
{
    nloc = 1;
    xloc[0] = chi_arr[incomp_idx(i, j, k, bl.Xmax, bl.Ymax)];

    int ilo = bl.DimX ? (i - 1) : i, ihi = bl.DimX ? (i + 1) : i;
    int jlo = bl.DimY ? (j - 1) : j, jhi = bl.DimY ? (j + 1) : j;
    int klo = bl.DimZ ? (k - 1) : k, khi = bl.DimZ ? (k + 1) : k;

    for (int kk = klo; kk <= khi; ++kk)
        for (int jj = jlo; jj <= jhi; ++jj)
            for (int ii = ilo; ii <= ihi; ++ii)
            {
                int cval = chi_arr[incomp_idx(ii, jj, kk, bl.Xmax, bl.Ymax)];
                bool found = false;
                for (int m = 0; m < nloc; ++m)
                    if (xloc[m] == cval)
                    {
                        found = true;
                        break;
                    }
                if (!found && nloc < 27)
                    xloc[nloc++] = cval;
            }
}

inline void mp_get_local_phases_union(const int *chi_a, const int *chi_b, int i, int j, int k, Block bl,
                                      int &nloc, int xloc[27])
{
    mp_get_local_phases(chi_a, i, j, k, bl, nloc, xloc);

    int ilo = bl.DimX ? (i - 1) : i, ihi = bl.DimX ? (i + 1) : i;
    int jlo = bl.DimY ? (j - 1) : j, jhi = bl.DimY ? (j + 1) : j;
    int klo = bl.DimZ ? (k - 1) : k, khi = bl.DimZ ? (k + 1) : k;

    for (int kk = klo; kk <= khi; ++kk)
        for (int jj = jlo; jj <= jhi; ++jj)
            for (int ii = ilo; ii <= ihi; ++ii)
            {
                int cval = chi_b[incomp_idx(ii, jj, kk, bl.Xmax, bl.Ymax)];
                bool found = false;
                for (int m = 0; m < nloc; ++m)
                    if (xloc[m] == cval)
                    {
                        found = true;
                        break;
                    }
                if (!found && nloc < 27)
                    xloc[nloc++] = cval;
            }
}

inline bool mp_has_tj_nearby(const real_t *phi_in, const int *chi_in, int i, int j, int k,
                             Block bl, real_t h_ref, bool wet_mode)
{
    int id0 = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
    if (phi_in[id0] > _DF(3.5) * h_ref)
        return false;

    int c1 = chi_in[id0], c2 = -1, d1 = (wet_mode && c1 >= 2) ? c1 : -1;
    int ilo = bl.DimX ? sycl::max(0, i - 3) : i, ihi = bl.DimX ? sycl::min(bl.Xmax - 1, i + 3) : i;
    int jlo = bl.DimY ? sycl::max(0, j - 3) : j, jhi = bl.DimY ? sycl::min(bl.Ymax - 1, j + 3) : j;
    int klo = bl.DimZ ? sycl::max(0, k - 3) : k, khi = bl.DimZ ? sycl::min(bl.Zmax - 1, k + 3) : k;

    for (int kk = klo; kk <= khi; ++kk)
        for (int jj = jlo; jj <= jhi; ++jj)
            for (int ii = ilo; ii <= ihi; ++ii)
            {
                int c = chi_in[incomp_idx(ii, jj, kk, bl.Xmax, bl.Ymax)];
                if (wet_mode && c >= 2)
                {
                    if (d1 == -1)
                        d1 = c;
                    else if (c != d1)
                        return true;
                }
                if (c != c1)
                {
                    if (c2 == -1)
                        c2 = c;
                    else if (c != c2)
                        return true;
                }
            }
    return false;
}

inline real_t mp_alpha_get(const int *alpha_id, const real_t *alpha_val, size_t ntot, int id, int m)
{
    for (int s = 0; s < kNSlotAlpha; ++s)
    {
        int id_s = alpha_id[size_t(s) * ntot + size_t(id)];
        if (id_s <= 0)
            return _DF(0.0);
        if (id_s == m)
            return alpha_val[size_t(s) * ntot + size_t(id)];
    }
    return _DF(0.0);
}

inline void mp_alpha_set1(int *alpha_id, real_t *alpha_val, size_t ntot, int id, int m1)
{
    alpha_id[size_t(id)] = m1;
    alpha_val[size_t(id)] = _DF(1.0);
    for (int s = 1; s < kNSlotAlpha; ++s)
    {
        alpha_id[size_t(s) * ntot + size_t(id)] = 0;
        alpha_val[size_t(s) * ntot + size_t(id)] = _DF(0.0);
    }
}

inline void mp_alpha_set2(int *alpha_id, real_t *alpha_val, size_t ntot,
                          int id, int m1, real_t v1, int m2, real_t v2)
{
    alpha_id[size_t(id)] = m1;
    alpha_val[size_t(id)] = v1;
    alpha_id[ntot + size_t(id)] = m2;
    alpha_val[ntot + size_t(id)] = v2;
    for (int s = 2; s < kNSlotAlpha; ++s)
    {
        alpha_id[size_t(s) * ntot + size_t(id)] = 0;
        alpha_val[size_t(s) * ntot + size_t(id)] = _DF(0.0);
    }
}

// =======================================================
// 1. Initialization Kernels (Two-phase ICLS & N-phase HRLS)
// =======================================================
inline void MPInitKernel(int i, int j, int k, Block bl,
                         MultiphaseMode mode, MultiphaseInitCase init_case,
                         int n_shapes, const MPShape *shapes,
                         real_t layer_pos, real_t layer_amp,
                         real_t nb2, real_t *phi, int *chi)
{
    MARCO_DOMAIN_GHOST();
    if (i >= Xmax || j >= Ymax || k >= Zmax)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t xc = bl.DimX ? (real_t(i - Bwidth_X + bl.myMpiPos_x * X_inner) + _DF(0.5)) * bl.dx + bl.Domain_xmin : _DF(0.0);
    real_t yc = bl.DimY ? (real_t(j - Bwidth_Y + bl.myMpiPos_y * Y_inner) + _DF(0.5)) * bl.dy + bl.Domain_ymin : _DF(0.0);
    real_t zc = bl.DimZ ? (real_t(k - Bwidth_Z + bl.myMpiPos_z * Z_inner) + _DF(0.5)) * bl.dz + bl.Domain_zmin : _DF(0.0);

    auto shape_dist = [&](const MPShape &sh) -> real_t {
        // Signed distance to ellipsoid/circle/sphere (>0 outside, <0 inside)
        real_t d2 = _DF(0.0);
        real_t r_ref = _DF(1.0e30);
        if (bl.DimX)
        {
            real_t q = (xc - sh.cx) / sh.rx;
            d2 += q * q;
            r_ref = sycl::fmin(r_ref, sh.rx);
        }
        if (bl.DimY)
        {
            real_t q = (yc - sh.cy) / sh.ry;
            d2 += q * q;
            r_ref = sycl::fmin(r_ref, sh.ry);
        }
        if (bl.DimZ)
        {
            real_t q = (zc - sh.cz) / sh.rz;
            d2 += q * q;
            r_ref = sycl::fmin(r_ref, sh.rz);
        }
        // Exact Euclidean distance for circles/spheres (rx == ry == rz)
        real_t s = sycl::sqrt(d2);
        return (s - _DF(1.0)) * r_ref;
    };

    if (mode == MP_ICLS)
    {
        real_t d_val = nb2;
        if (init_case == MP_INIT_LAYER)
        {
            // Horizontal interface: phi > 0 above layer_pos (phase 1), phi < 0 below (phase 2)
            real_t coord_v = bl.DimZ ? zc : yc;
            real_t coord_h = bl.DimX ? xc : yc;
            real_t lh = bl.DimX ? bl.Domain_length : bl.Domain_width;
            real_t h_int = layer_pos + layer_amp * sycl::cos(_DF(2.0) * pi * coord_h / lh);
            d_val = coord_v - h_int;
        }
        else
        {
            // Union of droplets/bubbles (phi < 0 inside phase 2, phi > 0 outside phase 1)
            for (int s = 0; s < n_shapes; ++s)
            {
                real_t ds = shape_dist(shapes[s]);
                d_val = sycl::fmin(d_val, ds);
            }
        }
        phi[id] = sycl::fmax(-nb2, sycl::fmin(nb2, d_val));
        if (chi)
            chi[id] = (d_val >= _DF(0.0)) ? 1 : 2;
        return;
    }

    // N-phase HRLS initialization: unsigned phi_g >= 0, chi_g in 1..N
    if (init_case == MP_INIT_TRIPLE_LENS)
    {
        // Classic 3-phase liquid lens (phase 1: upper fluid, phase 2: lower fluid, phase 3: lens droplet)
        real_t coord_v = bl.DimZ ? zc : yc;
        real_t d_lens = (n_shapes > 0) ? -shape_dist(shapes[0]) : -nb2; // >0 inside lens (phase 3)
        real_t d_upper = sycl::fmin(coord_v - layer_pos, -d_lens);      // phase 1
        real_t d_lower = sycl::fmin(layer_pos - coord_v, -d_lens);      // phase 2

        real_t dvals[3] = {d_upper, d_lower, d_lens};
        int best_r = 1;
        real_t best_v = dvals[0], second_v = -_DF(1.0e30);
        for (int m = 1; m < 3; ++m)
        {
            if (dvals[m] > best_v)
            {
                second_v = best_v;
                best_v = dvals[m];
                best_r = m + 1;
            }
            else if (dvals[m] > second_v)
            {
                second_v = dvals[m];
            }
        }
        chi[id] = best_r;
        phi[id] = sycl::fmin(nb2, sycl::fmax(_DF(0.0), _DF(0.5) * (best_v - second_v)));
    }
    else
    {
        // General N-phase droplets/bubbles immersed in continuous phase 1
        real_t best_in = -_DF(1.0e30);
        real_t second_in = -_DF(1.0e30);
        int best_phase = 1;
        for (int s = 0; s < n_shapes; ++s)
        {
            real_t din = -shape_dist(shapes[s]); // >0 inside shape
            if (din > best_in)
            {
                second_in = best_in;
                best_in = din;
                best_phase = shapes[s].phase;
            }
            else if (din > second_in)
            {
                second_in = din;
            }
        }
        if (best_in <= _DF(0.0))
        {
            chi[id] = 1;
            phi[id] = sycl::fmin(nb2, -best_in);
        }
        else
        {
            chi[id] = best_phase;
            real_t d_comp = sycl::fmax(-best_in, second_in);
            phi[id] = sycl::fmin(nb2, sycl::fmax(_DF(0.0), _DF(0.5) * (best_in - d_comp)));
        }
    }
}

// =======================================================
// 2. Analytic Serpentine Velocity Field (Pure Advection Benchmark)
// =======================================================
inline void MPSerpentineVelKernel(int i, int j, int k, Block bl, real_t time, real_t period,
                                  bool is_3d, real_t *u_cc, real_t *v_cc, real_t *w_cc)
{
    MARCO_DOMAIN_GHOST();
    if (i >= Xmax || j >= Ymax || k >= Zmax)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t xc = bl.DimX ? (real_t(i - Bwidth_X + bl.myMpiPos_x * X_inner) + _DF(0.5)) * bl.dx + bl.Domain_xmin : _DF(0.0);
    real_t yc = bl.DimY ? (real_t(j - Bwidth_Y + bl.myMpiPos_y * Y_inner) + _DF(0.5)) * bl.dy + bl.Domain_ymin : _DF(0.0);
    real_t zc = bl.DimZ ? (real_t(k - Bwidth_Z + bl.myMpiPos_z * Z_inner) + _DF(0.5)) * bl.dz + bl.Domain_zmin : _DF(0.0);

    real_t ct = sycl::cos(pi * time / period);
    if (!is_3d)
    {
        // Classic 2D Rider-Kothe single-vortex deformation in [0,1]^2
        real_t x = (xc - bl.Domain_xmin) / bl.Domain_length;
        real_t y = (yc - bl.Domain_ymin) / bl.Domain_width;
        real_t sx = sycl::sin(pi * x);
        real_t sy = sycl::sin(pi * y);
        u_cc[id] = -_DF(2.0) * sx * sx * sycl::sin(_DF(2.0) * pi * y) * ct;
        v_cc[id] = _DF(2.0) * sy * sy * sycl::sin(_DF(2.0) * pi * x) * ct;
        w_cc[id] = _DF(0.0);
    }
    else
    {
        // LeVeque 3D deformation vortex in [0,1]^3
        real_t x = (xc - bl.Domain_xmin) / bl.Domain_length;
        real_t y = (yc - bl.Domain_ymin) / bl.Domain_width;
        real_t z = (zc - bl.Domain_zmin) / bl.Domain_height;
        real_t sx = sycl::sin(pi * x), sy = sycl::sin(pi * y), sz = sycl::sin(pi * z);
        u_cc[id] = _DF(2.0) * sx * sx * sycl::sin(_DF(2.0) * pi * y) * sycl::sin(_DF(2.0) * pi * z) * ct;
        v_cc[id] = -sycl::sin(_DF(2.0) * pi * x) * sy * sy * sycl::sin(_DF(2.0) * pi * z) * ct;
        w_cc[id] = -sycl::sin(_DF(2.0) * pi * x) * sycl::sin(_DF(2.0) * pi * y) * sz * sz * ct;
    }
}

// =======================================================
// 3. Two-Phase ICLS Advection & Reinitialization (WENO5 + SSP-RK3)
// =======================================================
inline void ICLSAdvectRHSKernel(int i, int j, int k, Block bl, real_t nb2,
                                const real_t *u_cc, const real_t *v_cc, const real_t *w_cc,
                                const real_t *phi, real_t *rhs)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    if (sycl::fabs(phi[id]) >= nb2)
    {
        rhs[id] = _DF(0.0);
        return;
    }

    real_t f[7], dfm, dfp;
    real_t res = _DF(0.0);

    if (bl.DimX)
    {
        real_t uc = u_cc[id];
        if (uc != _DF(0.0))
        {
            for (int s = -3; s <= 3; ++s)
                f[s + 3] = phi[incomp_idx(i + s, j, k, Xmax, Ymax)];
            mp_weno5_pm(f, bl._dx, dfm, dfp);
            res -= uc * ((uc > _DF(0.0)) ? dfm : dfp);
        }
    }
    if (bl.DimY)
    {
        real_t vc = v_cc[id];
        if (vc != _DF(0.0))
        {
            for (int s = -3; s <= 3; ++s)
                f[s + 3] = phi[incomp_idx(i, j + s, k, Xmax, Ymax)];
            mp_weno5_pm(f, bl._dy, dfm, dfp);
            res -= vc * ((vc > _DF(0.0)) ? dfm : dfp);
        }
    }
    if (bl.DimZ)
    {
        real_t wc = w_cc[id];
        if (wc != _DF(0.0))
        {
            for (int s = -3; s <= 3; ++s)
                f[s + 3] = phi[incomp_idx(i, j, k + s, Xmax, Ymax)];
            mp_weno5_pm(f, bl._dz, dfm, dfp);
            res -= wc * ((wc > _DF(0.0)) ? dfm : dfp);
        }
    }
    rhs[id] = res;
}

inline void ICLSReinitRHSKernel(int i, int j, int k, Block bl, real_t nb2,
                                const real_t *sgn, const real_t *phi, real_t *rhs)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    if (sycl::fabs(phi[id]) >= nb2)
    {
        rhs[id] = _DF(0.0);
        return;
    }

    real_t s0 = sgn[id];
    real_t f[7], dfm, dfp;
    real_t gx = _DF(0.0), gy = _DF(0.0), gz = _DF(0.0);

    auto godunov_sq = [&](real_t a, real_t b) -> real_t {
        if (s0 > _DF(0.0))
        {
            real_t ap = sycl::fmax(a, _DF(0.0));
            real_t bm = sycl::fmin(b, _DF(0.0));
            return sycl::fmax(ap * ap, bm * bm);
        }
        else
        {
            real_t am = sycl::fmin(a, _DF(0.0));
            real_t bp = sycl::fmax(b, _DF(0.0));
            return sycl::fmax(am * am, bp * bp);
        }
    };

    if (bl.DimX)
    {
        for (int s = -3; s <= 3; ++s)
            f[s + 3] = phi[incomp_idx(i + s, j, k, Xmax, Ymax)];
        mp_weno5_pm(f, bl._dx, dfm, dfp);
        gx = godunov_sq(dfm, dfp);
    }
    if (bl.DimY)
    {
        for (int s = -3; s <= 3; ++s)
            f[s + 3] = phi[incomp_idx(i, j + s, k, Xmax, Ymax)];
        mp_weno5_pm(f, bl._dy, dfm, dfp);
        gy = godunov_sq(dfm, dfp);
    }
    if (bl.DimZ)
    {
        for (int s = -3; s <= 3; ++s)
            f[s + 3] = phi[incomp_idx(i, j, k + s, Xmax, Ymax)];
        mp_weno5_pm(f, bl._dz, dfm, dfp);
        gz = godunov_sq(dfm, dfp);
    }
    rhs[id] = s0 * (_DF(1.0) - sycl::sqrt(gx + gy + gz));
}

// =======================================================
// 4. N-Phase HRLS Advection & Reinitialization (WENO5 + SSP-RK3)
// =======================================================
inline real_t hrls_eval_adv_rhs(const real_t *phi_in, const int *chi_in,
                                int i, int j, int k, int r_phase,
                                real_t u, real_t v, real_t w,
                                bool near_tj, Block bl, real_t nb2, bool wet_mode)
{
    real_t f[7], dfm, dfp, rhs = _DF(0.0);

    if (bl.DimX && u != _DF(0.0))
    {
        for (int s = -3; s <= 3; ++s)
        {
            if (near_tj)
                f[s + 3] = mp_C_op_tj(phi_in, chi_in, i + s, j, k, r_phase, bl, nb2, wet_mode);
            else
            {
                int idx = incomp_idx(i + s, j, k, bl.Xmax, bl.Ymax);
                f[s + 3] = mp_C_op(phi_in[idx], chi_in[idx], r_phase);
            }
        }
        mp_weno5_pm(f, bl._dx, dfm, dfp);
        rhs -= u * ((u > _DF(0.0)) ? dfm : dfp);
    }
    if (bl.DimY && v != _DF(0.0))
    {
        for (int s = -3; s <= 3; ++s)
        {
            if (near_tj)
                f[s + 3] = mp_C_op_tj(phi_in, chi_in, i, j + s, k, r_phase, bl, nb2, wet_mode);
            else
            {
                int idx = incomp_idx(i, j + s, k, bl.Xmax, bl.Ymax);
                f[s + 3] = mp_C_op(phi_in[idx], chi_in[idx], r_phase);
            }
        }
        mp_weno5_pm(f, bl._dy, dfm, dfp);
        rhs -= v * ((v > _DF(0.0)) ? dfm : dfp);
    }
    if (bl.DimZ && w != _DF(0.0))
    {
        for (int s = -3; s <= 3; ++s)
        {
            if (near_tj)
                f[s + 3] = mp_C_op_tj(phi_in, chi_in, i, j, k + s, r_phase, bl, nb2, wet_mode);
            else
            {
                int idx = incomp_idx(i, j, k + s, bl.Xmax, bl.Ymax);
                f[s + 3] = mp_C_op(phi_in[idx], chi_in[idx], r_phase);
            }
        }
        mp_weno5_pm(f, bl._dz, dfm, dfp);
        rhs -= w * ((w > _DF(0.0)) ? dfm : dfp);
    }
    return rhs;
}

// Unified SSP-RK3 stage kernel for N-phase HRLS:
//   p_new = c0 * p0 + c1 * (ps + dt * rhs)
//   Stage 1: c0=0, c1=1 (phi_s == phi_0)
//   Stage 2: c0=3/4, c1=1/4 (phi_s == phi_1)
//   Stage 3: c0=1/3, c1=2/3 (phi_s == phi_2)
inline void HRLSAdvectStageKernel(int i, int j, int k, Block bl,
                                  real_t dt, real_t c0, real_t c1,
                                  real_t nb2, real_t h_ref, bool wet_mode, bool is_stage1,
                                  const real_t *u_cc, const real_t *v_cc, const real_t *w_cc,
                                  const real_t *phi_0, const int *chi_0,
                                  const real_t *phi_s, const int *chi_s,
                                  real_t *phi_out, int *chi_out)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);

    // Fast skip well outside narrow band
    if (phi_0[id] >= nb2 && phi_s[id] >= nb2)
    {
        int c_ref = chi_s[id];
        bool all_far = true;
        int ilo = bl.DimX ? (i - 1) : i, ihi = bl.DimX ? (i + 1) : i;
        int jlo = bl.DimY ? (j - 1) : j, jhi = bl.DimY ? (j + 1) : j;
        int klo = bl.DimZ ? (k - 1) : k, khi = bl.DimZ ? (k + 1) : k;
        for (int kk = klo; kk <= khi && all_far; ++kk)
            for (int jj = jlo; jj <= jhi && all_far; ++jj)
                for (int ii = ilo; ii <= ihi; ++ii)
                {
                    int nid = incomp_idx(ii, jj, kk, Xmax, Ymax);
                    if (phi_s[nid] < nb2 || chi_s[nid] != c_ref || chi_0[nid] != c_ref)
                    {
                        all_far = false;
                        break;
                    }
                }
        if (all_far)
        {
            phi_out[id] = nb2;
            chi_out[id] = c_ref;
            return;
        }
    }

    int nloc = 0;
    int xloc[27];
    if (is_stage1)
        mp_get_local_phases(chi_0, i, j, k, bl, nloc, xloc);
    else
        mp_get_local_phases_union(chi_s, chi_0, i, j, k, bl, nloc, xloc);

    real_t uc = u_cc[id], vc = v_cc[id], wc = w_cc[id];
    bool two_disp = (wet_mode && nloc == 2 && xloc[0] >= 2 && xloc[1] >= 2);
    bool near_tj = mp_has_tj_nearby(phi_s, chi_s, i, j, k, bl, h_ref, wet_mode);

    if (nloc == 1)
    {
        real_t rhs = hrls_eval_adv_rhs(phi_s, chi_s, i, j, k, xloc[0], uc, vc, wc, near_tj, bl, nb2, wet_mode);
        real_t p_new = c0 * phi_0[id] + c1 * (phi_s[id] + dt * rhs);
        phi_out[id] = sycl::fmin(sycl::fmax(p_new, _DF(0.0)), nb2);
        chi_out[id] = xloc[0];
    }
    else if (nloc == 2 && !two_disp)
    {
        real_t p0 = mp_C_op(phi_0[id], chi_0[id], xloc[0]);
        real_t ps = mp_C_op(phi_s[id], chi_s[id], xloc[0]);
        real_t rhs = hrls_eval_adv_rhs(phi_s, chi_s, i, j, k, xloc[0], uc, vc, wc, near_tj, bl, nb2, wet_mode);
        real_t p_new = c0 * p0 + c1 * (ps + dt * rhs);
        if (p_new >= _DF(0.0))
        {
            phi_out[id] = sycl::fmin(p_new, nb2);
            chi_out[id] = xloc[0];
        }
        else
        {
            phi_out[id] = sycl::fmin(-p_new, nb2);
            chi_out[id] = xloc[1];
        }
    }
    else if (wet_mode)
    {
        real_t best_val = -_DF(1.0e30), second_val = -_DF(1.0e30);
        int best_r = 1;
        for (int m = 0; m < nloc; ++m)
        {
            if (xloc[m] >= 2)
            {
                real_t p0 = mp_C_op_tj(phi_0, chi_0, i, j, k, xloc[m], bl, nb2, wet_mode);
                real_t ps = mp_C_op_tj(phi_s, chi_s, i, j, k, xloc[m], bl, nb2, wet_mode);
                real_t rhs = hrls_eval_adv_rhs(phi_s, chi_s, i, j, k, xloc[m], uc, vc, wc, near_tj, bl, nb2, wet_mode);
                real_t p_new = c0 * p0 + c1 * (ps + dt * rhs);
                if (p_new > best_val)
                {
                    second_val = best_val;
                    best_val = p_new;
                    best_r = xloc[m];
                }
                else if (p_new > second_val)
                    second_val = p_new;
            }
        }
        if (best_val <= _DF(0.0))
        {
            chi_out[id] = 1;
            phi_out[id] = sycl::fmin(-best_val, nb2);
        }
        else
        {
            chi_out[id] = best_r;
            phi_out[id] = sycl::fmin(sycl::fmax(_DF(0.5) * (best_val - sycl::fmax(-best_val, second_val)), _DF(0.0)), nb2);
        }
    }
    else
    {
        real_t best_val = -_DF(1.0e30), second_val = -_DF(1.0e30);
        int best_r = xloc[0];
        for (int m = 0; m < nloc; ++m)
        {
            real_t p0 = mp_C_op_tj(phi_0, chi_0, i, j, k, xloc[m], bl, nb2, wet_mode);
            real_t ps = mp_C_op_tj(phi_s, chi_s, i, j, k, xloc[m], bl, nb2, wet_mode);
            real_t rhs = hrls_eval_adv_rhs(phi_s, chi_s, i, j, k, xloc[m], uc, vc, wc, near_tj, bl, nb2, wet_mode);
            real_t p_new = c0 * p0 + c1 * (ps + dt * rhs);
            if (p_new > best_val)
            {
                second_val = best_val;
                best_val = p_new;
                best_r = xloc[m];
            }
            else if (p_new > second_val)
                second_val = p_new;
        }
        phi_out[id] = sycl::fmin(sycl::fmax(_DF(0.5) * (best_val - second_val), _DF(0.0)), nb2);
        chi_out[id] = best_r;
    }
}

inline void HRLSReinitRHSKernel(int i, int j, int k, Block bl, real_t nb2, real_t h_ref, bool wet_mode,
                                const real_t *sgn, const real_t *phi_in, const int *chi_in,
                                real_t *rhs)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    if (phi_in[id] >= nb2)
    {
        rhs[id] = _DF(0.0);
        return;
    }

    int c0 = chi_in[id];
    bool near_tj = mp_has_tj_nearby(phi_in, chi_in, i, j, k, bl, h_ref, wet_mode);
    real_t f[7], dfm, dfp;
    real_t gx = _DF(0.0), gy = _DF(0.0), gz = _DF(0.0);

    if (bl.DimX)
    {
        for (int s = -3; s <= 3; ++s)
        {
            if (near_tj)
                f[s + 3] = mp_C_op_tj(phi_in, chi_in, i + s, j, k, c0, bl, nb2, wet_mode);
            else
            {
                int idx = incomp_idx(i + s, j, k, Xmax, Ymax);
                f[s + 3] = mp_C_op(phi_in[idx], chi_in[idx], c0);
            }
        }
        mp_weno5_pm(f, bl._dx, dfm, dfp);
        real_t am = sycl::fmax(dfm, _DF(0.0)), bp = sycl::fmin(dfp, _DF(0.0));
        gx = sycl::fmax(am * am, bp * bp);
    }
    if (bl.DimY)
    {
        for (int s = -3; s <= 3; ++s)
        {
            if (near_tj)
                f[s + 3] = mp_C_op_tj(phi_in, chi_in, i, j + s, k, c0, bl, nb2, wet_mode);
            else
            {
                int idx = incomp_idx(i, j + s, k, Xmax, Ymax);
                f[s + 3] = mp_C_op(phi_in[idx], chi_in[idx], c0);
            }
        }
        mp_weno5_pm(f, bl._dy, dfm, dfp);
        real_t am = sycl::fmax(dfm, _DF(0.0)), bp = sycl::fmin(dfp, _DF(0.0));
        gy = sycl::fmax(am * am, bp * bp);
    }
    if (bl.DimZ)
    {
        for (int s = -3; s <= 3; ++s)
        {
            if (near_tj)
                f[s + 3] = mp_C_op_tj(phi_in, chi_in, i, j, k + s, c0, bl, nb2, wet_mode);
            else
            {
                int idx = incomp_idx(i, j, k + s, Xmax, Ymax);
                f[s + 3] = mp_C_op(phi_in[idx], chi_in[idx], c0);
            }
        }
        mp_weno5_pm(f, bl._dz, dfm, dfp);
        real_t am = sycl::fmax(dfm, _DF(0.0)), bp = sycl::fmin(dfp, _DF(0.0));
        gz = sycl::fmax(am * am, bp * bp);
    }
    rhs[id] = sgn[id] * (_DF(1.0) - sycl::sqrt(gx + gy + gz));
}

// =======================================================
// 5. HRLS Nearest Competing Phase Propagation (chi_nb)
// =======================================================
inline void HRLSBuildNbPass0Kernel(int i, int j, int k, Block bl, real_t nb2, bool wet_mode,
                                   const real_t *phi, const int *chi, int *chi_nb)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    int c0 = chi[id];
    if (wet_mode && c0 >= 2)
    {
        chi_nb[id] = (phi[id] < nb2) ? 1 : 0;
        return;
    }

    int ilo = bl.DimX ? (i - 1) : i, ihi = bl.DimX ? (i + 1) : i;
    int jlo = bl.DimY ? (j - 1) : j, jhi = bl.DimY ? (j + 1) : j;
    int klo = bl.DimZ ? (k - 1) : k, khi = bl.DimZ ? (k + 1) : k;

    int best_c = 0;
    real_t best_d = _DF(1.0e30);
    for (int kk = klo; kk <= khi; ++kk)
        for (int jj = jlo; jj <= jhi; ++jj)
            for (int ii = ilo; ii <= ihi; ++ii)
            {
                int nid = incomp_idx(ii, jj, kk, Xmax, Ymax);
                if (chi[nid] != c0 && phi[nid] < best_d)
                {
                    best_d = phi[nid];
                    best_c = chi[nid];
                }
            }
    chi_nb[id] = best_c;
}

inline void HRLSBuildNbPropKernel(int i, int j, int k, Block bl, real_t nb2,
                                  const real_t *phi, const int *chi,
                                  const int *chi_nb_in, int *chi_nb_out)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    int cur = chi_nb_in[id];
    chi_nb_out[id] = cur;
    if (cur > 0 || phi[id] >= nb2)
        return;

    int c0 = chi[id];
    int ilo = bl.DimX ? (i - 1) : i, ihi = bl.DimX ? (i + 1) : i;
    int jlo = bl.DimY ? (j - 1) : j, jhi = bl.DimY ? (j + 1) : j;
    int klo = bl.DimZ ? (k - 1) : k, khi = bl.DimZ ? (k + 1) : k;

    int best_c = 0;
    real_t best_d = phi[id] + _DF(1.0e-12);
    for (int kk = klo; kk <= khi; ++kk)
        for (int jj = jlo; jj <= jhi; ++jj)
            for (int ii = ilo; ii <= ihi; ++ii)
            {
                int nid = incomp_idx(ii, jj, kk, Xmax, Ymax);
                if (chi[nid] == c0 && chi_nb_in[nid] > 0 && phi[nid] < best_d)
                {
                    best_d = phi[nid];
                    best_c = chi_nb_in[nid];
                }
            }
    if (best_c > 0)
        chi_nb_out[id] = best_c;
}

// =======================================================
// 6. Surface Tension Kernels: Balanced-Force CSF & N-Phase CSS
// =======================================================
inline void MPUnitNormalKernel(int i, int j, int k, Block bl, const real_t *f_field,
                               real_t *nx_c, real_t *ny_c, real_t *nz_c)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t gx = bl.DimX ? _DF(0.5) * bl._dx * (f_field[incomp_idx(i + 1, j, k, Xmax, Ymax)] - f_field[incomp_idx(i - 1, j, k, Xmax, Ymax)]) : _DF(0.0);
    real_t gy = bl.DimY ? _DF(0.5) * bl._dy * (f_field[incomp_idx(i, j + 1, k, Xmax, Ymax)] - f_field[incomp_idx(i, j - 1, k, Xmax, Ymax)]) : _DF(0.0);
    real_t gz = bl.DimZ ? _DF(0.5) * bl._dz * (f_field[incomp_idx(i, j, k + 1, Xmax, Ymax)] - f_field[incomp_idx(i, j, k - 1, Xmax, Ymax)]) : _DF(0.0);
    real_t gnorm = sycl::sqrt(gx * gx + gy * gy + gz * gz);
    if (gnorm > _DF(1.0e-8))
    {
        nx_c[id] = gx / gnorm;
        ny_c[id] = gy / gnorm;
        nz_c[id] = gz / gnorm;
    }
    else
    {
        nx_c[id] = _DF(0.0);
        ny_c[id] = _DF(0.0);
        nz_c[id] = _DF(0.0);
    }
}

inline void MPCurvatureKernel(int i, int j, int k, Block bl, real_t max_kappa,
                              const real_t *nx_c, const real_t *ny_c, const real_t *nz_c,
                              real_t *curv)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t gx = bl.DimX ? _DF(0.5) * bl._dx * (nx_c[incomp_idx(i + 1, j, k, Xmax, Ymax)] - nx_c[incomp_idx(i - 1, j, k, Xmax, Ymax)]) : _DF(0.0);
    real_t gy = bl.DimY ? _DF(0.5) * bl._dy * (ny_c[incomp_idx(i, j + 1, k, Xmax, Ymax)] - ny_c[incomp_idx(i, j - 1, k, Xmax, Ymax)]) : _DF(0.0);
    real_t gz = bl.DimZ ? _DF(0.5) * bl._dz * (nz_c[incomp_idx(i, j, k + 1, Xmax, Ymax)] - nz_c[incomp_idx(i, j, k - 1, Xmax, Ymax)]) : _DF(0.0);
    real_t kap = -(gx + gy + gz);
    kap = sycl::fmax(-max_kappa, sycl::fmin(max_kappa, kap));
    if (sycl::fabs(kap) < _DF(1.0e-9))
        kap = _DF(0.0);
    curv[id] = kap;
}

inline void MPCSFAccumKernel(int i, int j, int k, Block bl, real_t gamma_m,
                             const real_t *a_ph, const real_t *curv,
                             const real_t *rho_u, const real_t *rho_v, const real_t *rho_w,
                             real_t *surfx, real_t *surfy, real_t *surfz)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t ac = a_ph[id], kc = curv[id];

    if (bl.DimX)
    {
        int idp = incomp_idx(i + 1, j, k, Xmax, Ymax);
        real_t da = (a_ph[idp] - ac) * bl._dx;
        if (sycl::fabs(da) > _DF(1.0e-12))
            surfx[id] += (gamma_m / rho_u[id]) * _DF(0.5) * (kc + curv[idp]) * da;
    }
    if (bl.DimY)
    {
        int idp = incomp_idx(i, j + 1, k, Xmax, Ymax);
        real_t da = (a_ph[idp] - ac) * bl._dy;
        if (sycl::fabs(da) > _DF(1.0e-12))
            surfy[id] += (gamma_m / rho_v[id]) * _DF(0.5) * (kc + curv[idp]) * da;
    }
    if (bl.DimZ)
    {
        int idp = incomp_idx(i, j, k + 1, Xmax, Ymax);
        real_t da = (a_ph[idp] - ac) * bl._dz;
        if (sycl::fabs(da) > _DF(1.0e-12))
            surfz[id] += (gamma_m / rho_w[id]) * _DF(0.5) * (kc + curv[idp]) * da;
    }
}

inline void MPCSSTensorKernel(int i, int j, int k, Block bl, real_t gam,
                              const real_t *a_ph,
                              real_t *Txx, real_t *Tyy, real_t *Tzz,
                              real_t *Txy, real_t *Txz, real_t *Tyz)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t gx = bl.DimX ? _DF(0.5) * bl._dx * (a_ph[incomp_idx(i + 1, j, k, Xmax, Ymax)] - a_ph[incomp_idx(i - 1, j, k, Xmax, Ymax)]) : _DF(0.0);
    real_t gy = bl.DimY ? _DF(0.5) * bl._dy * (a_ph[incomp_idx(i, j + 1, k, Xmax, Ymax)] - a_ph[incomp_idx(i, j - 1, k, Xmax, Ymax)]) : _DF(0.0);
    real_t gz = bl.DimZ ? _DF(0.5) * bl._dz * (a_ph[incomp_idx(i, j, k + 1, Xmax, Ymax)] - a_ph[incomp_idx(i, j, k - 1, Xmax, Ymax)]) : _DF(0.0);
    real_t gnorm = sycl::sqrt(gx * gx + gy * gy + gz * gz);

    if (gnorm > _DF(1.0e-8))
    {
        real_t inv_g = gam / gnorm;
        Txx[id] = inv_g * (gy * gy + gz * gz);
        Tyy[id] = inv_g * (gx * gx + gz * gz);
        Tzz[id] = inv_g * (gx * gx + gy * gy);
        Txy[id] = -inv_g * (gx * gy);
        Txz[id] = -inv_g * (gx * gz);
        Tyz[id] = -inv_g * (gy * gz);
    }
    else
    {
        Txx[id] = _DF(0.0);
        Tyy[id] = _DF(0.0);
        Tzz[id] = _DF(0.0);
        Txy[id] = _DF(0.0);
        Txz[id] = _DF(0.0);
        Tyz[id] = _DF(0.0);
    }
}

inline void MPCSSAccumKernel(int i, int j, int k, Block bl,
                             const real_t *Txx, const real_t *Tyy, const real_t *Tzz,
                             const real_t *Txy, const real_t *Txz, const real_t *Tyz,
                             const real_t *rho_u, const real_t *rho_v, const real_t *rho_w,
                             real_t *surfx, real_t *surfy, real_t *surfz)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    int ip = bl.DimX ? (i + 1) : i, im = bl.DimX ? (i - 1) : i;
    int jp = bl.DimY ? (j + 1) : j, jm = bl.DimY ? (j - 1) : j;
    int kp = bl.DimZ ? (k + 1) : k, km = bl.DimZ ? (k - 1) : k;

    if (bl.DimX)
    {
        real_t fx = (Txx[incomp_idx(ip, j, k, Xmax, Ymax)] - Txx[id]) * bl._dx;
        if (bl.DimY)
            fx += _DF(0.25) * bl._dy *
                  (Txy[incomp_idx(i, jp, k, Xmax, Ymax)] + Txy[incomp_idx(ip, jp, k, Xmax, Ymax)] -
                   Txy[incomp_idx(i, jm, k, Xmax, Ymax)] - Txy[incomp_idx(ip, jm, k, Xmax, Ymax)]);
        if (bl.DimZ)
            fx += _DF(0.25) * bl._dz *
                  (Txz[incomp_idx(i, j, kp, Xmax, Ymax)] + Txz[incomp_idx(ip, j, kp, Xmax, Ymax)] -
                   Txz[incomp_idx(i, j, km, Xmax, Ymax)] - Txz[incomp_idx(ip, j, km, Xmax, Ymax)]);
        surfx[id] += fx / sycl::fmax(rho_u[id], _DF(1.0e-12));
    }
    if (bl.DimY)
    {
        real_t fy = (Tyy[incomp_idx(i, jp, k, Xmax, Ymax)] - Tyy[id]) * bl._dy;
        if (bl.DimX)
            fy += _DF(0.25) * bl._dx *
                  (Txy[incomp_idx(ip, j, k, Xmax, Ymax)] + Txy[incomp_idx(ip, jp, k, Xmax, Ymax)] -
                   Txy[incomp_idx(im, j, k, Xmax, Ymax)] - Txy[incomp_idx(im, jp, k, Xmax, Ymax)]);
        if (bl.DimZ)
            fy += _DF(0.25) * bl._dz *
                  (Tyz[incomp_idx(i, j, kp, Xmax, Ymax)] + Tyz[incomp_idx(i, jp, kp, Xmax, Ymax)] -
                   Tyz[incomp_idx(i, j, km, Xmax, Ymax)] - Tyz[incomp_idx(i, jp, km, Xmax, Ymax)]);
        surfy[id] += fy / sycl::fmax(rho_v[id], _DF(1.0e-12));
    }
    if (bl.DimZ)
    {
        real_t fz = (Tzz[incomp_idx(i, j, kp, Xmax, Ymax)] - Tzz[id]) * bl._dz;
        if (bl.DimX)
            fz += _DF(0.25) * bl._dx *
                  (Txz[incomp_idx(ip, j, k, Xmax, Ymax)] + Txz[incomp_idx(ip, j, kp, Xmax, Ymax)] -
                   Txz[incomp_idx(im, j, k, Xmax, Ymax)] - Txz[incomp_idx(im, j, kp, Xmax, Ymax)]);
        if (bl.DimY)
            fz += _DF(0.25) * bl._dy *
                  (Tyz[incomp_idx(i, jp, k, Xmax, Ymax)] + Tyz[incomp_idx(i, jp, kp, Xmax, Ymax)] -
                   Tyz[incomp_idx(i, jm, k, Xmax, Ymax)] - Tyz[incomp_idx(i, jm, kp, Xmax, Ymax)]);
        surfz[id] += fz / sycl::fmax(rho_w[id], _DF(1.0e-12));
    }
}

// =======================================================
// 7. Face Densities & Surface Tension AB2 Accumulation
// =======================================================
inline void MPFaceDensityKernel(int i, int j, int k, Block bl, const real_t *rho,
                                real_t *rho_u, real_t *rho_v, real_t *rho_w)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    real_t rc = rho[id];
    rho_u[id] = bl.DimX ? _DF(0.5) * (rc + rho[incomp_idx(i + 1, j, k, Xmax, Ymax)]) : rc;
    rho_v[id] = bl.DimY ? _DF(0.5) * (rc + rho[incomp_idx(i, j + 1, k, Xmax, Ymax)]) : rc;
    rho_w[id] = bl.DimZ ? _DF(0.5) * (rc + rho[incomp_idx(i, j, k + 1, Xmax, Ymax)]) : rc;
}

inline void MPAddSurfAB2Kernel(int i, int j, int k, Block bl, real_t dt, real_t ab1, real_t ab2_c,
                               const real_t *surfx, const real_t *surfy, const real_t *surfz,
                               real_t *surfx_old, real_t *surfy_old, real_t *surfz_old,
                               real_t *u2, real_t *v2, real_t *w2)
{
    MARCO_DOMAIN_GHOST();
    if (i < Bwidth_X || i >= X_inner + Bwidth_X ||
        j < Bwidth_Y || j >= Y_inner + Bwidth_Y ||
        k < Bwidth_Z || k >= Z_inner + Bwidth_Z)
        return;

    int id = incomp_idx(i, j, k, Xmax, Ymax);
    if (bl.DimX)
    {
        real_t fx = surfx[id];
        u2[id] += dt * (ab1 * fx + ab2_c * surfx_old[id]);
        surfx_old[id] = fx;
    }
    if (bl.DimY)
    {
        real_t fy = surfy[id];
        v2[id] += dt * (ab1 * fy + ab2_c * surfy_old[id]);
        surfy_old[id] = fy;
    }
    if (bl.DimZ)
    {
        real_t fz = surfz[id];
        w2[id] += dt * (ab1 * fz + ab2_c * surfz_old[id]);
        surfz_old[id] = fz;
    }
}
