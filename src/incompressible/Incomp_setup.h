#pragma once

#include <array>
#include <string>

#include "include/global_setup.h"

// =======================================================
//  Incompressible Solver Configuration & MAC Data Structs
//  Algorithm derived from ConservICLS-Nphase (Dodd & Ferrante
//  pressure-splitting projection + AB2 + staggered MAC grid)
//  styled to match XFluids conventions.
// =======================================================

enum IncompConvScheme
{
    INCOMP_CNTR2 = 0, // 2nd-order conservative central difference (ConservICLS CNTR2_conv)
    INCOMP_UPW2B = 1, // 50% donor-cell + 50% central blended (ConservICLS UPW2B_conv)
    INCOMP_WENO5 = 2  // 5th-order WENO on staggered MAC grid (ConservICLS WENO5_conv)
};

enum IncompInitCase
{
    INCOMP_INIT_ZERO = 0,
    INCOMP_INIT_TGV2D = 1,
    INCOMP_INIT_TGV3D = 2,
    INCOMP_INIT_POISEUILLE = 3,
    INCOMP_INIT_COUETTE = 4,
    INCOMP_INIT_CAVITY = 5,
    INCOMP_INIT_UNIFORM = 6
};

struct IncompParams
{
    // Physical & non-dimensional parameters (matching ConservICLS param.f90)
    real_t Re = _DF(100.0);
    real_t visc = _DF(0.01); // 1 / Re
    real_t rho0 = _DF(1.0);  // Reference/minimum density for Dodd & Ferrante FFT split
    real_t rho1 = _DF(1.0);  // Single-phase (or reference phase) density
    real_t miu1 = _DF(1.0);  // Single-phase (or reference phase) dynamic viscosity ratio
    real_t rho_avr = _DF(1.0);
    real_t iFr = _DF(0.0); // Inverse Froude number (gravity strength)
    real_t g_unit[3] = {_DF(0.0), _DF(0.0), _DF(0.0)};
    real_t body_force[3] = {_DF(0.0), _DF(0.0), _DF(0.0)};

    // Time integration & projection parameters
    bool adapt_dt = true;
    real_t fixed_dt = _DF(1.0e-3);
    real_t dt_min = _DF(1.0e-7);
    real_t dt_max = _DF(1.0e-1);
    real_t cfl_max = _DF(0.35);
    int n_piter = 1; // 1: single-pass Dodd & Ferrante; >1: contractive Picard/Dodd-Ferrante
    IncompConvScheme conv_scheme = INCOMP_CNTR2;
    IncompInitCase init_case = INCOMP_INIT_TGV2D;

    // Boundary velocity values for walls / inflows:
    // wall_vel[face][comp], face in {XMIN, XMAX, YMIN, YMAX, ZMIN, ZMAX}, comp in {u, v, w}
    real_t wall_vel[6][3] = {
        {_DF(0.0), _DF(0.0), _DF(0.0)},
        {_DF(0.0), _DF(0.0), _DF(0.0)},
        {_DF(0.0), _DF(0.0), _DF(0.0)},
        {_DF(0.0), _DF(0.0), _DF(0.0)},
        {_DF(0.0), _DF(0.0), _DF(0.0)},
        {_DF(0.0), _DF(0.0), _DF(0.0)}};

    // Diagnostics & verification
    int chkdiv_interval = 100;
    bool check_analytical = false;
    bool use_const_poiseuille = false; // Auto body_force_x = 12*visc*u_bulk/H^2 (or along Y)
    int poiseuille_dir = 0;            // 0: flow along X (walls in Z or Y), 1: flow along Y (walls in Z)
    real_t u_bulk = _DF(1.0);
    bool init_analytical_steady = false; // Start Poiseuille/Couette from analytical steady profile
};

struct IncompFlowData
{
    // Staggered MAC face velocities (living at i+1/2, j+1/2, k+1/2 respectively)
    real_t *u = nullptr, *v = nullptr, *w = nullptr;
    // Intermediate velocities u*, u**
    real_t *u_star = nullptr, *v_star = nullptr, *w_star = nullptr;
    real_t *u2 = nullptr, *v2 = nullptr, *w2 = nullptr;
    // Momentum RHS at current & previous step (AB2)
    real_t *du_new = nullptr, *dv_new = nullptr, *dw_new = nullptr;
    real_t *du_old = nullptr, *dv_old = nullptr, *dw_old = nullptr;

    // Cell-centered pressure fields for Dodd & Ferrante projection
    real_t *p = nullptr;      // Current step pressure & Poisson RHS/solution in-place buffer
    real_t *p_new = nullptr;  // p^n
    real_t *p_old = nullptr;  // p^{n-1}
    real_t *p_hat = nullptr;  // Extrapolated/iterated pressure \hat{p}

    // Variable material properties (ready for Phase 2 multiphase ICLS/HRLS!)
    real_t *rho = nullptr;   // Cell-centered density
    real_t *miu = nullptr;   // Cell-centered dynamic viscosity
    real_t *rho_u = nullptr; // Face-centered density at u-face
    real_t *rho_v = nullptr; // Face-centered density at v-face
    real_t *rho_w = nullptr; // Face-centered density at w-face

    // Optional surface tension body force hooks (Phase 2 multiphase)
    real_t *surfx = nullptr, *surfy = nullptr, *surfz = nullptr;
};
