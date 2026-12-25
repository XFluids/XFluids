#pragma once

#include <memory>
#include <string>

#include "Incomp_setup.h"
#include "multi-phase/Multiphase_solver.h"
#include "read_ini/setupini.h"

#include <poissonx/poissonx.hpp>

class IncompSolver
{
public:
    IncompSolver(Setup &setup);
    ~IncompSolver();

    void AllocateMemory(sycl::queue &q);
    void InitialCondition(sycl::queue &q);
    void BoundaryConditionUVW(sycl::queue &q, real_t *u, real_t *v, real_t *w);
    void BoundaryConditionP(sycl::queue &q, real_t *p);
    void BoundaryConditionScalar(sycl::queue &q, real_t *f);

    real_t ComputeTimeStep(sycl::queue &q, int iter, real_t dt_prev);
    void Step(sycl::queue &q, int iter, real_t dt, real_t dt_old, real_t time);
    void SyncToFlowData(sycl::queue &q, FlowData &d_fstate);

    void CheckDivergence(sycl::queue &q, int iter, real_t &div_max, real_t &div_tot);
    void CheckMultiphaseDiagnostics(sycl::queue &q, int iter, real_t time);
    void CheckAnalyticalError(sycl::queue &q, real_t time);
    void PrintSummary() const;

    bool MultiphaseEnabled() const { return mp_ && mp_->Enabled(); }
    const IncompParams &Params() const { return prm_; }
    IncompFlowData &Data() { return d_; }

private:
    void ReadParamsFromJson();
    void InitPoissonSolver(sycl::queue &q);
    void ExchangeHaloAxis(sycl::queue &q, Direction dir, int ncomp,
                          real_t *f0, real_t *f1, real_t *f2);
    void SubtractMeanPressure(sycl::queue &q, real_t *p);

    Setup &Ss_;
    Block bl_;
    IncompParams prm_;
    IncompFlowData d_;

    int rank_ = 0;
    int nranks_ = 1;
    bool is_singular_ = false;
    bool allocated_ = false;
    sycl::queue q_;

    // GPU reduction scratch scalars (malloc_shared)
    real_t *s_red_ = nullptr; // [4]: div_max, div_tot, vel_max/cfl, p_sum

    // Cell-centered velocity buffers for level-set advection (allocated when multiphase enabled)
    real_t *d_ucc_ = nullptr, *d_vcc_ = nullptr, *d_wcc_ = nullptr;
    std::unique_ptr<MultiphaseSolver> mp_;

    // Lightweight per-axis MPI halo buffers (allocated only if USE_MPI && m_axis > 1)
#ifdef USE_MPI
    struct AxisHaloBuf
    {
        size_t cap = 0;
        real_t *d_send_lo = nullptr, *d_send_hi = nullptr;
        real_t *d_recv_lo = nullptr, *d_recv_hi = nullptr;
#ifndef AWARE_MPI
        real_t *h_send_lo = nullptr, *h_send_hi = nullptr;
        real_t *h_recv_lo = nullptr, *h_recv_hi = nullptr;
#endif
    };
    AxisHaloBuf halo_buf_[3];
#endif

    // libPoissonX solver instance
#ifdef USE_MPI
    std::unique_ptr<poissonx::DistributedPoissonSolver<real_t>> dist_poisson_;
#else
    std::unique_ptr<poissonx::PoissonSolver<real_t>> poisson_;
#endif

    // Performance timers (seconds)
    double t_ab2_ = 0.0;
    double t_poisson_ = 0.0;
    double t_correc_ = 0.0;
    double t_bc_ = 0.0;
    int n_steps_done_ = 0;
    double mem_mb_ = 0.0;
};
