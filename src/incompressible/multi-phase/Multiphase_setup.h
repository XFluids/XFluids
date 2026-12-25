#pragma once

#include <array>
#include <string>
#include <vector>

#include "include/global_setup.h"

// =======================================================
//  Multiphase Incompressible Configuration & Data Structs
//  Ports ConservICLS-Nphase:
//   - Two-phase Conservative Level-Set (ICLS + CSF/CSS)
//   - N-phase HRLS (Pan et al. CPC 2018; Song 2025)
//     with distance-preserving Newton conservative mass
//     correction and pairwise surface tension (CSF / CSS).
// =======================================================

enum MultiphaseMode
{
    MP_NONE = 0,
    MP_ICLS = 1, // Two-phase Conservative Level-Set (signed phi)
    MP_HRLS = 2  // N-phase Regional Level-Set (unsigned phi_g >= 0, chi_g in 1..N)
};

enum SurfaceTensionMethod
{
    ST_NONE = 0,
    ST_CSF = 1, // Continuum Surface Force (Brackbill 1992 / N-phase csf_hrls)
    ST_CSS = 2  // Continuum Surface Stress (Lafaurie 1994 / N-phase css_hrls)
};

enum MultiphaseInitCase
{
    MP_INIT_DROPLET = 0,       // Single or multiple droplets/bubbles from JSON list
    MP_INIT_TRIPLE_LENS = 1,   // 3-phase liquid lens at horizontal interface (Neumann balance)
    MP_INIT_SERPENTINE_2D = 2, // Pure-advection 2D serpentine deformation vortex
    MP_INIT_SERPENTINE_3D = 3, // Pure-advection 3D deformation vortex
    MP_INIT_LAYER = 4          // Horizontal stratified layers (e.g. Rayleigh-Taylor / shear)
};

// Fixed-size geometry descriptor copyable directly into SYCL kernels
constexpr int kMaxMPShapes = 32;
constexpr int kMaxMPPhases = 32;
constexpr int kNSlotAlpha = 4;

struct MPShape
{
    int phase = 2; // 1-based phase ID (2..N)
    real_t cx = _DF(0.5), cy = _DF(0.5), cz = _DF(0.5);
    real_t rx = _DF(0.2), ry = _DF(0.2), rz = _DF(0.2);
};

struct MultiphaseParams
{
    MultiphaseMode mode = MP_NONE;
    SurfaceTensionMethod st_method = ST_CSF;
    MultiphaseInitCase init_case = MP_INIT_DROPLET;

    bool solve_ns = true; // false -> pure level-set/HRLS kinematic advection test
    bool re_initialization = true;
    bool conservative_ls = true;
    int reinit_step = 5;
    int reinit_iter_max = 5;
    int inflate_step = 5;

    int nphase = 2;
    real_t We = _DF(1.0); // Two-phase Weber number (used in ICLS or default invWe_pair)
    real_t narrow_band_cells = _DF(6.0);
    real_t eps_h_cells = _DF(1.5); // Heaviside/Dirac half-width in grid cells

    // Per-phase density & viscosity (1-based index stored at [m-1] for m=1..nphase)
    real_t rho_phase[kMaxMPPhases];
    real_t miu_phase[kMaxMPPhases];
    // Pairwise inverse Weber matrix invWe_pair[(a-1)*kMaxMPPhases + (b-1)] = 1 / We_{ab}
    real_t invWe_pair[kMaxMPPhases * kMaxMPPhases];
    // Decomposed phase-specific tensions gamma_m[m-1]
    real_t gamma_m[kMaxMPPhases];
    bool wetted_dispersed = false;

    // Initial geometric shapes (droplets / bubbles / lenses)
    int n_shapes = 0;
    MPShape shapes[kMaxMPShapes];
    real_t layer_pos = _DF(0.5);  // Interface height for triple_lens / layer
    real_t layer_amp = _DF(0.0);  // Sinusoidal perturbation amplitude for layer
    real_t serpentine_T = _DF(4.0); // Period T for serpentine vortex test

    bool check_laplace = false; // Compute static droplet Laplace pressure jump diagnostic

    MultiphaseParams()
    {
        for (int i = 0; i < kMaxMPPhases; ++i)
        {
            rho_phase[i] = _DF(1.0);
            miu_phase[i] = _DF(1.0);
            gamma_m[i] = _DF(0.0);
            for (int j = 0; j < kMaxMPPhases; ++j)
                invWe_pair[i * kMaxMPPhases + j] = _DF(0.0);
        }
    }
};

struct MultiphaseData
{
    // Primary level-set fields:
    //   ICLS: signed distance phi (-NB2 .. +NB2, phi > 0 in phase 1, phi < 0 in phase 2)
    //   HRLS: unsigned distance phi_g (0 .. NB2) + integer phase label chi_g (1..N) + nearest opposite phase chi_nb
    real_t *phi = nullptr;
    real_t *phi_1 = nullptr, *phi_2 = nullptr, *phi_3 = nullptr;
    real_t *rhs = nullptr, *sgn = nullptr;

    int *chi = nullptr;
    int *chi_1 = nullptr, *chi_2 = nullptr, *chi_3 = nullptr;
    int *chi_nb = nullptr, *chi_nb_tmp = nullptr;

    // O(1)-per-cell sparse volume fractions for N-phase HRLS (nslot_alpha = 4)
    // Layout: slot * ntot + id
    int *alpha_id = nullptr;
    real_t *alpha_val = nullptr;

    // Two-phase Heaviside / single-phase scratch volume fraction & curvature / CSS stress tensor
    real_t *heav = nullptr;   // In ICLS: H(phi); in HRLS: active phase alpha_m scratch
    real_t *curv = nullptr;   // Curvature kappa
    real_t *nx_c = nullptr, *ny_c = nullptr, *nz_c = nullptr;
    real_t *Txx = nullptr, *Tyy = nullptr, *Tzz = nullptr;
    real_t *Txy = nullptr, *Txz = nullptr, *Tyz = nullptr;

    // Surface tension force history for AB2 coupling (surfx/y/z live in IncompFlowData)
    real_t *surfx_old = nullptr, *surfy_old = nullptr, *surfz_old = nullptr;

    // Device copies of per-phase properties, shifts & initial shapes (avoids CUDA 4KB kernel arg limit)
    real_t *d_eps = nullptr;
    real_t *d_rho_phase = nullptr;
    real_t *d_miu_phase = nullptr;
    MPShape *d_shapes = nullptr;
};
