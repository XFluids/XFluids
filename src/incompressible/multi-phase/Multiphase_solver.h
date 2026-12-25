#pragma once

#include <array>
#include <functional>
#include <vector>

#include "Multiphase_setup.h"
#include "read_ini/setupini.h"

class MultiphaseSolver
{
public:
    using ScalarBCHandler = std::function<void(sycl::queue &, real_t *)>;

    MultiphaseSolver(Setup &setup);
    ~MultiphaseSolver();

    bool Enabled() const { return mp_.mode != MP_NONE; }
    bool SolveNS() const { return mp_.solve_ns; }
    const MultiphaseParams &Params() const { return mp_; }
    MultiphaseData &Data() { return d_; }

    real_t Rho0() const { return rho0_; }
    real_t RhoAvr() const { return rho_avr_; }
    real_t MaxInvWe() const { return max_inv_we_; }
    real_t MaxNuRatio() const { return max_nu_ratio_; }

    void AllocateMemory(sycl::queue &q);
    void InitialCondition(sycl::queue &q, const ScalarBCHandler &bc_scalar,
                          real_t *d_rho, real_t *d_miu,
                          real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w);

    // Advance level-set / HRLS one step and update rho, miu, rho_u/v/w
    void StepLevelSet(sycl::queue &q, int istep, real_t dt, real_t time,
                      const ScalarBCHandler &bc_scalar,
                      const real_t *d_u_cc, const real_t *d_v_cc, const real_t *d_w_cc,
                      real_t *d_rho, real_t *d_miu,
                      real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w);

    // Set analytic serpentine velocity for pure kinematic advection tests (solve_ns == false)
    void SetAnalyticVelocity(sycl::queue &q, real_t time,
                             real_t *d_u_cc, real_t *d_v_cc, real_t *d_w_cc);

    // Compute surface tension acceleration (surfx, surfy, surfz) on MAC faces
    void ComputeSurfaceTension(sycl::queue &q, const ScalarBCHandler &bc_scalar,
                               const real_t *d_rho_u, const real_t *d_rho_v, const real_t *d_rho_w,
                               real_t *d_surfx, real_t *d_surfy, real_t *d_surfz);

    // Accumulate surface tension into u2, v2, w2 with variable-dt AB2
    void AddSurfaceTensionAB2(sycl::queue &q, real_t dt, real_t ab1, real_t ab2_c,
                              const real_t *d_surfx, const real_t *d_surfy, const real_t *d_surfz,
                              real_t *d_u2, real_t *d_v2, real_t *d_w2);

    // Sync phi & chi to XFluids FlowData for VTI/PVTI visualization
    void SyncToFlowData(sycl::queue &q, FlowData &d_fstate);

    // Log per-phase volume conservation, distance property |grad phi|-1, and optional Laplace jump
    void CheckDiagnostics(sycl::queue &q, int istep, real_t time, const real_t *d_p);
    void PrintSummary() const;

private:
    void ReadParamsFromJson();
    void ComputePhaseTensions();

    void BoundaryConditionInt(sycl::queue &q, int *arr);
    void ExchangeHaloIntAxis(sycl::queue &q, Direction dir, int *arr);

    // Two-phase ICLS pipeline
    void ICLSAdvect(sycl::queue &q, real_t dt, const ScalarBCHandler &bc_scalar,
                    const real_t *d_u_cc, const real_t *d_v_cc, const real_t *d_w_cc);
    void ICLSReinit(sycl::queue &q, const ScalarBCHandler &bc_scalar);
    void ICLSConservativeCorrection(sycl::queue &q, int istep, const ScalarBCHandler &bc_scalar);
    void ICLSUpdateMaterials(sycl::queue &q, const ScalarBCHandler &bc_scalar,
                             real_t *d_rho, real_t *d_miu,
                             real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w);

    // N-phase HRLS pipeline
    void HRLSAdvect(sycl::queue &q, real_t dt, const ScalarBCHandler &bc_scalar,
                    const real_t *d_u_cc, const real_t *d_v_cc, const real_t *d_w_cc);
    void HRLSReinit(sycl::queue &q, const ScalarBCHandler &bc_scalar);
    void HRLSBuildNbPhases(sycl::queue &q);
    void HRLSConservativeCorrection(sycl::queue &q, int istep, const ScalarBCHandler &bc_scalar);
    void HRLSUpdateMaterials(sycl::queue &q, bool rebuild_nb, const ScalarBCHandler &bc_scalar,
                             real_t *d_rho, real_t *d_miu,
                             real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w);

    void ComputeFaceDensities(sycl::queue &q, const real_t *d_rho,
                              real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w);

    Setup &Ss_;
    Block bl_;
    MultiphaseParams mp_;
    MultiphaseData d_;

    int rank_ = 0;
    int nranks_ = 1;
    bool allocated_ = false;
    sycl::queue q_;

    real_t h_ref_ = _DF(1.0);
    real_t nb2_ = _DF(0.0);
    real_t eps_h_ = _DF(0.0);
    real_t rho0_ = _DF(1.0);
    real_t rho_avr_ = _DF(1.0);
    real_t max_inv_we_ = _DF(0.0);
    real_t max_nu_ratio_ = _DF(1.0);

    std::vector<double> init_vol_n_;
    std::vector<double> vol_n_;

    // Shared reduction scratch
    real_t *s_red_ = nullptr; // [4]

    // Host scratch for exact deterministic N-phase Newton mass correction
    std::vector<real_t> h_phi_;
    std::vector<int> h_chi_, h_chi_nb_;

#ifdef USE_MPI
    struct IntHaloBuf
    {
        size_t cap = 0;
        int *d_send_lo = nullptr, *d_send_hi = nullptr;
        int *d_recv_lo = nullptr, *d_recv_hi = nullptr;
#ifndef AWARE_MPI
        int *h_send_lo = nullptr, *h_send_hi = nullptr;
        int *h_recv_lo = nullptr, *h_recv_hi = nullptr;
#endif
    };
    IntHaloBuf int_halo_[3];
#endif

    double t_ls_ = 0.0;
    double t_st_ = 0.0;
    int n_ls_steps_ = 0;
    double mem_mb_ = 0.0;
};
