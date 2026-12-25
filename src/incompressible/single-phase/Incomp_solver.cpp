#include "Incomp_solver.h"
#include "Incomp_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace
{
inline size_t round_up_sz(size_t n, size_t m)
{
    return ((n + m - 1) / m) * m;
}

inline poissonx::AxisBC map_axis_bc(bool active, BConditions b_lo, BConditions b_hi)
{
    if (!active)
        return {poissonx::BC::Periodic, poissonx::BC::Periodic};
    if (b_lo == Periodic || b_hi == Periodic)
        return {poissonx::BC::Periodic, poissonx::BC::Periodic};
    poissonx::BC lo = (b_lo == Outflow) ? poissonx::BC::Dirichlet : poissonx::BC::Neumann;
    poissonx::BC hi = (b_hi == Outflow) ? poissonx::BC::Dirichlet : poissonx::BC::Neumann;
    return {lo, hi};
}
} // namespace

IncompSolver::IncompSolver(Setup &setup)
    : Ss_(setup), bl_(setup.BlSz), q_(setup.q)
{
#ifdef USE_MPI
    rank_ = Ss_.mpiTrans->myRank;
    nranks_ = Ss_.mpiTrans->nProcs;
#else
    rank_ = 0;
    nranks_ = 1;
#endif
    ReadParamsFromJson();
    mp_ = std::make_unique<MultiphaseSolver>(Ss_);
    if (mp_->Enabled())
    {
        prm_.rho0 = mp_->Rho0();
        prm_.rho_avr = mp_->RhoAvr();
    }
}

IncompSolver::~IncompSolver()
{
    if (!allocated_)
        return;

    mp_.reset();

    auto safe_free = [&](real_t *&ptr) {
        if (ptr)
        {
            sycl::free(ptr, q_);
            ptr = nullptr;
        }
    };

#ifdef USE_MPI
    dist_poisson_.reset();
    for (int a = 0; a < 3; ++a)
    {
        safe_free(halo_buf_[a].d_send_lo);
        safe_free(halo_buf_[a].d_send_hi);
        safe_free(halo_buf_[a].d_recv_lo);
        safe_free(halo_buf_[a].d_recv_hi);
#ifndef AWARE_MPI
        safe_free(halo_buf_[a].h_send_lo);
        safe_free(halo_buf_[a].h_send_hi);
        safe_free(halo_buf_[a].h_recv_lo);
        safe_free(halo_buf_[a].h_recv_hi);
#endif
    }
#else
    poisson_.reset();
#endif

    safe_free(s_red_);
    safe_free(d_wcc_);
    safe_free(d_vcc_);
    safe_free(d_ucc_);
    safe_free(d_.surfx);
    safe_free(d_.surfy);
    safe_free(d_.surfz);
    safe_free(d_.rho_w);
    safe_free(d_.rho_v);
    safe_free(d_.rho_u);
    safe_free(d_.miu);
    safe_free(d_.rho);
    safe_free(d_.p_hat);
    safe_free(d_.p_old);
    safe_free(d_.p_new);
    safe_free(d_.p);
    safe_free(d_.dw_old);
    safe_free(d_.dv_old);
    safe_free(d_.du_old);
    safe_free(d_.dw_new);
    safe_free(d_.dv_new);
    safe_free(d_.du_new);
    safe_free(d_.w2);
    safe_free(d_.v2);
    safe_free(d_.u2);
    safe_free(d_.w_star);
    safe_free(d_.v_star);
    safe_free(d_.u_star);
    safe_free(d_.w);
    safe_free(d_.v);
    safe_free(d_.u);
    allocated_ = false;
}

void IncompSolver::ReadParamsFromJson()
{
    prm_.cfl_max = bl_.CFLnumber;

    if (j_conf.contains("incompressible") && j_conf.at("incompressible").is_object())
    {
        const auto &ji = j_conf.at("incompressible");
        prm_.Re = ji.value("Re", double(prm_.Re));
        prm_.visc = _DF(1.0) / prm_.Re;
        prm_.rho1 = ji.value("rho1", double(prm_.rho1));
        prm_.rho0 = ji.value("rho0", double(prm_.rho1));
        prm_.miu1 = ji.value("miu1", double(prm_.miu1));
        prm_.rho_avr = ji.value("rho_avr", double(prm_.rho1));
        prm_.iFr = ji.value("iFr", double(prm_.iFr));

        auto gvec = ji.value("g_unit", std::vector<real_t>{_DF(0.0), _DF(0.0), _DF(0.0)});
        for (int a = 0; a < 3 && a < int(gvec.size()); ++a)
            prm_.g_unit[a] = gvec[a];

        auto fvec = ji.value("body_force", std::vector<real_t>{_DF(0.0), _DF(0.0), _DF(0.0)});
        for (int a = 0; a < 3 && a < int(fvec.size()); ++a)
            prm_.body_force[a] = fvec[a];

        prm_.adapt_dt = ji.value("adapt_dt", prm_.adapt_dt);
        prm_.fixed_dt = ji.value("fixed_dt", double(prm_.fixed_dt));
        prm_.dt_min = ji.value("dt_min", double(prm_.dt_min));
        prm_.dt_max = ji.value("dt_max", double(prm_.dt_max));
        prm_.cfl_max = ji.value("cfl_max", double(prm_.cfl_max));
        prm_.n_piter = ji.value("n_piter", prm_.n_piter);
        prm_.chkdiv_interval = ji.value("chkdiv_interval", prm_.chkdiv_interval);
        prm_.check_analytical = ji.value("check_analytical", prm_.check_analytical);
        prm_.use_const_poiseuille = ji.value("use_const_poiseuille", prm_.use_const_poiseuille);
        prm_.poiseuille_dir = ji.value("poiseuille_dir", prm_.poiseuille_dir);
        prm_.u_bulk = ji.value("u_bulk", double(prm_.u_bulk));
        prm_.init_analytical_steady = ji.value("init_analytical_steady", prm_.init_analytical_steady);

        std::string conv = ji.value("conv_scheme", std::string("CNTR2"));
        if (conv == "UPW2B")
            prm_.conv_scheme = INCOMP_UPW2B;
        else if (conv == "WENO5")
            prm_.conv_scheme = INCOMP_WENO5;
        else
            prm_.conv_scheme = INCOMP_CNTR2;

        std::string ic = ji.value("init_case", std::string("tgv2d"));
        if (ic == "zero")
            prm_.init_case = INCOMP_INIT_ZERO;
        else if (ic == "tgv2d")
            prm_.init_case = INCOMP_INIT_TGV2D;
        else if (ic == "tgv3d")
            prm_.init_case = INCOMP_INIT_TGV3D;
        else if (ic == "poiseuille")
            prm_.init_case = INCOMP_INIT_POISEUILLE;
        else if (ic == "couette")
            prm_.init_case = INCOMP_INIT_COUETTE;
        else if (ic == "cavity")
            prm_.init_case = INCOMP_INIT_CAVITY;
        else if (ic == "uniform")
            prm_.init_case = INCOMP_INIT_UNIFORM;

        const char *face_keys[6] = {
            "wall_vel_xmin", "wall_vel_xmax",
            "wall_vel_ymin", "wall_vel_ymax",
            "wall_vel_zmin", "wall_vel_zmax"};
        for (int f = 0; f < 6; ++f)
        {
            if (ji.contains(face_keys[f]))
            {
                auto wv = ji.at(face_keys[f]).get<std::vector<real_t>>();
                for (int c = 0; c < 3 && c < int(wv.size()); ++c)
                    prm_.wall_vel[f][c] = wv[c];
            }
        }
    }

    // Automatic Poiseuille pressure-gradient body force: F = 12 * nu * u_bulk / H^2
    if (prm_.use_const_poiseuille)
    {
        real_t H = bl_.DimZ ? bl_.Domain_height : (prm_.poiseuille_dir == 0 ? bl_.Domain_width : bl_.Domain_length);
        real_t force = _DF(12.0) * prm_.visc * prm_.miu1 * prm_.u_bulk / (H * H);
        prm_.body_force[prm_.poiseuille_dir] = force;
    }
}

void IncompSolver::InitPoissonSolver(sycl::queue &q)
{
    poissonx::SolverConfig cfg;
    cfg.n = {bl_.mx * bl_.X_inner, bl_.my * bl_.Y_inner, bl_.mz * bl_.Z_inner};
    cfg.l = {double(bl_.Domain_length), double(bl_.Domain_width), double(bl_.Domain_height)};
    cfg.bc[0] = map_axis_bc(bl_.DimX, Ss_.Boundarys[XMIN], Ss_.Boundarys[XMAX]);
    cfg.bc[1] = map_axis_bc(bl_.DimY, Ss_.Boundarys[YMIN], Ss_.Boundarys[YMAX]);
    cfg.bc[2] = map_axis_bc(bl_.DimZ, Ss_.Boundarys[ZMIN], Ss_.Boundarys[ZMAX]);
    cfg.layout = poissonx::Layout::XFastest;
    cfg.halo = {bl_.Bwidth_X, bl_.Bwidth_Y, bl_.Bwidth_Z};
    cfg.pin_singular_mode = -1; // auto-detect singular (all Periodic/Neumann)

#ifdef USE_MPI
    poissonx::DistributedSolverConfig dcfg;
    dcfg.base = cfg;
    dcfg.comm = Ss_.mpiTrans->communicator->getComm();
    dcfg.block_grid = {bl_.mx, bl_.my, bl_.mz};
    dcfg.block_coords = {bl_.myMpiPos_x, bl_.myMpiPos_y, bl_.myMpiPos_z};
#ifdef AWARE_MPI
    dcfg.aware_mpi = true;
#else
    dcfg.aware_mpi = false;
#endif
    dist_poisson_ = std::make_unique<poissonx::DistributedPoissonSolver<real_t>>(q, dcfg);
    is_singular_ = dist_poisson_->info().is_singular;
    mem_mb_ += double(dist_poisson_->info().workspace_bytes) / (1024.0 * 1024.0);

    if (rank_ == 0)
    {
        const auto &pi = dist_poisson_->pencil();
        const auto si = dist_poisson_->info();
        std::cout << "[IncompSolver] libPoissonX Distributed: " << si.backend_name
                  << " | global=(" << cfg.n[0] << "," << cfg.n[1] << "," << cfg.n[2] << ")"
                  << " | block_grid=(" << bl_.mx << "," << bl_.my << "," << bl_.mz << ")"
                  << " | 3d_block_comm=" << (pi.uses_3d_block_comm ? "ON" : "OFF(zero-copy)")
                  << " | BC=(" << cfg.bc[0].code() << "," << cfg.bc[1].code() << "," << cfg.bc[2].code() << ")"
                  << " | singular=" << (is_singular_ ? "yes" : "no") << std::endl;
    }
#else
    poisson_ = std::make_unique<poissonx::PoissonSolver<real_t>>(q, cfg);
    is_singular_ = poisson_->info().is_singular;
    mem_mb_ += double(poisson_->info().workspace_bytes) / (1024.0 * 1024.0);

    std::cout << "[IncompSolver] libPoissonX Single-Rank: " << poisson_->info().backend_name
              << " | grid=(" << cfg.n[0] << "," << cfg.n[1] << "," << cfg.n[2] << ")"
              << " | halo=(" << cfg.halo[0] << "," << cfg.halo[1] << "," << cfg.halo[2] << ")"
              << " | BC=(" << cfg.bc[0].code() << "," << cfg.bc[1].code() << "," << cfg.bc[2].code() << ")"
              << " | singular=" << (is_singular_ ? "yes" : "no") << std::endl;
#endif
}

void IncompSolver::AllocateMemory(sycl::queue &q)
{
    q_ = q;
    bl_ = Ss_.BlSz;

    // Validate ghost width for chosen convection scheme
    const int min_bw = (prm_.conv_scheme == INCOMP_WENO5) ? 3 : 1;
    if ((bl_.DimX && bl_.Bwidth_X < min_bw) ||
        (bl_.DimY && bl_.Bwidth_Y < min_bw) ||
        (bl_.DimZ && bl_.Bwidth_Z < min_bw))
    {
        throw std::invalid_argument(
            "IncompSolver: Ghost_width must be >= 1 (CNTR2/UPW2B) or >= 3 (WENO5) on all active axes");
    }

    const size_t ntot = size_t(bl_.Xmax) * size_t(bl_.Ymax) * size_t(bl_.Zmax);
    const size_t bytes = ntot * sizeof(real_t);

    auto alloc_zero = [&](real_t *&ptr) {
        ptr = sycl::malloc_device<real_t>(ntot, q);
        if (!ptr)
            throw std::bad_alloc();
        q.memset(ptr, 0, bytes);
        mem_mb_ += double(bytes) / (1024.0 * 1024.0);
    };

    alloc_zero(d_.u);
    alloc_zero(d_.v);
    alloc_zero(d_.w);
    alloc_zero(d_.u_star);
    alloc_zero(d_.v_star);
    alloc_zero(d_.w_star);
    alloc_zero(d_.u2);
    alloc_zero(d_.v2);
    alloc_zero(d_.w2);
    alloc_zero(d_.du_new);
    alloc_zero(d_.dv_new);
    alloc_zero(d_.dw_new);
    alloc_zero(d_.du_old);
    alloc_zero(d_.dv_old);
    alloc_zero(d_.dw_old);

    alloc_zero(d_.p);
    alloc_zero(d_.p_new);
    alloc_zero(d_.p_old);
    alloc_zero(d_.p_hat);

    alloc_zero(d_.rho);
    alloc_zero(d_.miu);
    alloc_zero(d_.rho_u);
    alloc_zero(d_.rho_v);
    alloc_zero(d_.rho_w);

    if (mp_ && mp_->Enabled())
    {
        alloc_zero(d_.surfx);
        alloc_zero(d_.surfy);
        alloc_zero(d_.surfz);
        alloc_zero(d_ucc_);
        alloc_zero(d_vcc_);
        alloc_zero(d_wcc_);
        mp_->AllocateMemory(q);
    }

    s_red_ = sycl::malloc_shared<real_t>(4, q);
    for (int i = 0; i < 4; ++i)
        s_red_[i] = _DF(0.0);

#ifdef USE_MPI
    // Allocate lightweight 3-component halo buffers only for directions actually split across ranks
    const size_t axis_sz[3] = {
        (bl_.DimX && bl_.mx > 1) ? size_t(bl_.Bwidth_X) * size_t(bl_.Ymax) * size_t(bl_.Zmax) * 3 : 0,
        (bl_.DimY && bl_.my > 1) ? size_t(bl_.Xmax) * size_t(bl_.Bwidth_Y) * size_t(bl_.Zmax) * 3 : 0,
        (bl_.DimZ && bl_.mz > 1) ? size_t(bl_.Xmax) * size_t(bl_.Ymax) * size_t(bl_.Bwidth_Z) * 3 : 0};
    for (int a = 0; a < 3; ++a)
    {
        if (axis_sz[a] > 0)
        {
            halo_buf_[a].cap = axis_sz[a];
            halo_buf_[a].d_send_lo = sycl::malloc_device<real_t>(axis_sz[a], q);
            halo_buf_[a].d_send_hi = sycl::malloc_device<real_t>(axis_sz[a], q);
            halo_buf_[a].d_recv_lo = sycl::malloc_device<real_t>(axis_sz[a], q);
            halo_buf_[a].d_recv_hi = sycl::malloc_device<real_t>(axis_sz[a], q);
            mem_mb_ += 4.0 * double(axis_sz[a] * sizeof(real_t)) / (1024.0 * 1024.0);
#ifndef AWARE_MPI
            halo_buf_[a].h_send_lo = sycl::malloc_host<real_t>(axis_sz[a], q);
            halo_buf_[a].h_send_hi = sycl::malloc_host<real_t>(axis_sz[a], q);
            halo_buf_[a].h_recv_lo = sycl::malloc_host<real_t>(axis_sz[a], q);
            halo_buf_[a].h_recv_hi = sycl::malloc_host<real_t>(axis_sz[a], q);
#endif
        }
    }
#endif

    q.wait();
    InitPoissonSolver(q);
    allocated_ = true;

    if (rank_ == 0)
    {
        std::cout << "[IncompSolver] Device Memory (MAC fields + libPoissonX workspace): "
                  << std::fixed << std::setprecision(2) << mem_mb_ << " MB" << std::defaultfloat << std::endl;
    }
}

void IncompSolver::InitialCondition(sycl::queue &q)
{
    Block bl = bl_;
    IncompParams prm = prm_;
    IncompFlowData fd = d_;

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_rng = sycl::range<3>(round_up_sz(bl.Xmax, l_rng[0]),
                                round_up_sz(bl.Ymax, l_rng[1]),
                                round_up_sz(bl.Zmax, l_rng[2]));

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_rng, l_rng), [=](sycl::nd_item<3> idx) {
             IncompInitKernel(idx.get_global_id(0), idx.get_global_id(1), idx.get_global_id(2),
                              bl, prm,
                              fd.u, fd.v, fd.w,
                              fd.p, fd.p_new, fd.p_old,
                              fd.rho, fd.miu,
                              fd.rho_u, fd.rho_v, fd.rho_w);
         });
     }).wait();

    BoundaryConditionUVW(q, d_.u, d_.v, d_.w);
    BoundaryConditionP(q, d_.p);
    BoundaryConditionP(q, d_.p_new);
    BoundaryConditionP(q, d_.p_old);
    BoundaryConditionScalar(q, d_.rho);
    BoundaryConditionScalar(q, d_.miu);

    if (mp_ && mp_->Enabled())
    {
        auto bc_sc = [this](sycl::queue &qq, real_t *f) { this->BoundaryConditionScalar(qq, f); };
        mp_->InitialCondition(q, bc_sc, d_.rho, d_.miu, d_.rho_u, d_.rho_v, d_.rho_w);
        prm_.rho0 = mp_->Rho0();
        prm_.rho_avr = mp_->RhoAvr();
    }
}

void IncompSolver::ExchangeHaloAxis(sycl::queue &q, Direction dir, int ncomp,
                                    real_t *f0, real_t *f1, real_t *f2)
{
#ifdef USE_MPI
    const int axis = (dir == XDIR) ? 0 : (dir == YDIR ? 1 : 2);
    const int m_axis = (axis == 0) ? bl_.mx : (axis == 1 ? bl_.my : bl_.mz);
    if (m_axis <= 1)
        return;

    Block bl = bl_;
    auto &hb = halo_buf_[axis];
    MpiTrans *tr = Ss_.mpiTrans;

    const bool recv_lo = (tr->neighborsBC[2 * axis] == BC_COPY) || (Ss_.Boundarys[2 * axis] == Periodic);
    const bool recv_hi = (tr->neighborsBC[2 * axis + 1] == BC_COPY) || (Ss_.Boundarys[2 * axis + 1] == Periodic);

    size_t plane_elems = 0;
    if (axis == 0)
        plane_elems = size_t(bl.Bwidth_X) * size_t(bl.Ymax) * size_t(bl.Zmax);
    else if (axis == 1)
        plane_elems = size_t(bl.Xmax) * size_t(bl.Bwidth_Y) * size_t(bl.Zmax);
    else
        plane_elems = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Bwidth_Z);
    const size_t total_elems = plane_elems * size_t(ncomp);

    real_t *d_slo = hb.d_send_lo, *d_shi = hb.d_send_hi;
    real_t *d_rlo = hb.d_recv_lo, *d_rhi = hb.d_recv_hi;

    // 1. Pack interior border slabs into device send buffers
    if (axis == 0)
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Bwidth_X, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
                 int g = int(id3[0]), j = int(id3[1]), k = int(id3[2]);
                 size_t pos = (size_t(k) * size_t(bl.Ymax) + size_t(j)) * size_t(bl.Bwidth_X) + size_t(g);
                 int id_lo = incomp_idx(bl.Bwidth_X + g, j, k, bl.Xmax, bl.Ymax);
                 int id_hi = incomp_idx(bl.X_inner + g, j, k, bl.Xmax, bl.Ymax);
                 d_slo[pos] = f0[id_lo];
                 d_shi[pos] = f0[id_hi];
                 if (ncomp >= 2)
                 {
                     d_slo[plane_elems + pos] = f1[id_lo];
                     d_shi[plane_elems + pos] = f1[id_hi];
                 }
                 if (ncomp >= 3)
                 {
                     d_slo[2 * plane_elems + pos] = f2[id_lo];
                     d_shi[2 * plane_elems + pos] = f2[id_hi];
                 }
             });
         }).wait();
    }
    else if (axis == 1)
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Xmax, bl.Bwidth_Y, bl.Zmax), [=](sycl::id<3> id3) {
                 int i = int(id3[0]), g = int(id3[1]), k = int(id3[2]);
                 size_t pos = (size_t(k) * size_t(bl.Bwidth_Y) + size_t(g)) * size_t(bl.Xmax) + size_t(i);
                 int id_lo = incomp_idx(i, bl.Bwidth_Y + g, k, bl.Xmax, bl.Ymax);
                 int id_hi = incomp_idx(i, bl.Y_inner + g, k, bl.Xmax, bl.Ymax);
                 d_slo[pos] = f0[id_lo];
                 d_shi[pos] = f0[id_hi];
                 if (ncomp >= 2)
                 {
                     d_slo[plane_elems + pos] = f1[id_lo];
                     d_shi[plane_elems + pos] = f1[id_hi];
                 }
                 if (ncomp >= 3)
                 {
                     d_slo[2 * plane_elems + pos] = f2[id_lo];
                     d_shi[2 * plane_elems + pos] = f2[id_hi];
                 }
             });
         }).wait();
    }
    else
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Xmax, bl.Ymax, bl.Bwidth_Z), [=](sycl::id<3> id3) {
                 int i = int(id3[0]), j = int(id3[1]), g = int(id3[2]);
                 size_t pos = (size_t(g) * size_t(bl.Ymax) + size_t(j)) * size_t(bl.Xmax) + size_t(i);
                 int id_lo = incomp_idx(i, j, bl.Bwidth_Z + g, bl.Xmax, bl.Ymax);
                 int id_hi = incomp_idx(i, j, bl.Z_inner + g, bl.Xmax, bl.Ymax);
                 d_slo[pos] = f0[id_lo];
                 d_shi[pos] = f0[id_hi];
                 if (ncomp >= 2)
                 {
                     d_slo[plane_elems + pos] = f1[id_lo];
                     d_shi[plane_elems + pos] = f1[id_hi];
                 }
                 if (ncomp >= 3)
                 {
                     d_slo[2 * plane_elems + pos] = f2[id_lo];
                     d_shi[2 * plane_elems + pos] = f2[id_hi];
                 }
             });
         }).wait();
    }

    // 2. MPI Sendrecv (GPU-aware or pinned host staging)
#ifdef AWARE_MPI
    real_t *s_lo = d_slo, *s_hi = d_shi, *r_lo = d_rlo, *r_hi = d_rhi;
#else
    q.memcpy(hb.h_send_lo, d_slo, total_elems * sizeof(real_t));
    q.memcpy(hb.h_send_hi, d_shi, total_elems * sizeof(real_t));
    q.wait();
    real_t *s_lo = hb.h_send_lo, *s_hi = hb.h_send_hi, *r_lo = hb.h_recv_lo, *r_hi = hb.h_recv_hi;
#endif

    int nbr_lo = tr->neighborsRank[2 * axis];
    int nbr_hi = tr->neighborsRank[2 * axis + 1];
    tr->communicator->sendrecv(s_lo, int(total_elems), tr->data_type, nbr_lo, 100 + axis,
                               r_hi, int(total_elems), tr->data_type, nbr_hi, 100 + axis);
    tr->communicator->sendrecv(s_hi, int(total_elems), tr->data_type, nbr_hi, 200 + axis,
                               r_lo, int(total_elems), tr->data_type, nbr_lo, 200 + axis);

#ifndef AWARE_MPI
    if (recv_lo)
        q.memcpy(d_rlo, hb.h_recv_lo, total_elems * sizeof(real_t));
    if (recv_hi)
        q.memcpy(d_rhi, hb.h_recv_hi, total_elems * sizeof(real_t));
    q.wait();
#endif

    // 3. Unpack received ghost slabs into halo cells
    if (axis == 0)
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Bwidth_X, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
                 int g = int(id3[0]), j = int(id3[1]), k = int(id3[2]);
                 size_t pos = (size_t(k) * size_t(bl.Ymax) + size_t(j)) * size_t(bl.Bwidth_X) + size_t(g);
                 if (recv_lo)
                 {
                     int id_g = incomp_idx(g, j, k, bl.Xmax, bl.Ymax);
                     f0[id_g] = d_rlo[pos];
                     if (ncomp >= 2)
                         f1[id_g] = d_rlo[plane_elems + pos];
                     if (ncomp >= 3)
                         f2[id_g] = d_rlo[2 * plane_elems + pos];
                 }
                 if (recv_hi)
                 {
                     int id_g = incomp_idx(bl.Bwidth_X + bl.X_inner + g, j, k, bl.Xmax, bl.Ymax);
                     f0[id_g] = d_rhi[pos];
                     if (ncomp >= 2)
                         f1[id_g] = d_rhi[plane_elems + pos];
                     if (ncomp >= 3)
                         f2[id_g] = d_rhi[2 * plane_elems + pos];
                 }
             });
         }).wait();
    }
    else if (axis == 1)
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Xmax, bl.Bwidth_Y, bl.Zmax), [=](sycl::id<3> id3) {
                 int i = int(id3[0]), g = int(id3[1]), k = int(id3[2]);
                 size_t pos = (size_t(k) * size_t(bl.Bwidth_Y) + size_t(g)) * size_t(bl.Xmax) + size_t(i);
                 if (recv_lo)
                 {
                     int id_g = incomp_idx(i, g, k, bl.Xmax, bl.Ymax);
                     f0[id_g] = d_rlo[pos];
                     if (ncomp >= 2)
                         f1[id_g] = d_rlo[plane_elems + pos];
                     if (ncomp >= 3)
                         f2[id_g] = d_rlo[2 * plane_elems + pos];
                 }
                 if (recv_hi)
                 {
                     int id_g = incomp_idx(i, bl.Bwidth_Y + bl.Y_inner + g, k, bl.Xmax, bl.Ymax);
                     f0[id_g] = d_rhi[pos];
                     if (ncomp >= 2)
                         f1[id_g] = d_rhi[plane_elems + pos];
                     if (ncomp >= 3)
                         f2[id_g] = d_rhi[2 * plane_elems + pos];
                 }
             });
         }).wait();
    }
    else
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Xmax, bl.Ymax, bl.Bwidth_Z), [=](sycl::id<3> id3) {
                 int i = int(id3[0]), j = int(id3[1]), g = int(id3[2]);
                 size_t pos = (size_t(g) * size_t(bl.Ymax) + size_t(j)) * size_t(bl.Xmax) + size_t(i);
                 if (recv_lo)
                 {
                     int id_g = incomp_idx(i, j, g, bl.Xmax, bl.Ymax);
                     f0[id_g] = d_rlo[pos];
                     if (ncomp >= 2)
                         f1[id_g] = d_rlo[plane_elems + pos];
                     if (ncomp >= 3)
                         f2[id_g] = d_rlo[2 * plane_elems + pos];
                 }
                 if (recv_hi)
                 {
                     int id_g = incomp_idx(i, j, bl.Bwidth_Z + bl.Z_inner + g, bl.Xmax, bl.Ymax);
                     f0[id_g] = d_rhi[pos];
                     if (ncomp >= 2)
                         f1[id_g] = d_rhi[plane_elems + pos];
                     if (ncomp >= 3)
                         f2[id_g] = d_rhi[2 * plane_elems + pos];
                 }
             });
         }).wait();
    }
#else
    (void)q;
    (void)dir;
    (void)ncomp;
    (void)f0;
    (void)f1;
    (void)f2;
#endif
}

void IncompSolver::BoundaryConditionUVW(sycl::queue &q, real_t *u, real_t *v, real_t *w)
{
    auto t0 = std::chrono::high_resolution_clock::now();
    Block bl = bl_;
    IncompParams prm = prm_;

    // X-direction
    if (bl.DimX)
    {
        ExchangeHaloAxis(q, XDIR, 3, u, v, w);
        const BConditions bc_lo = Ss_.Boundarys[XMIN], bc_hi = Ss_.Boundarys[XMAX];
        const bool do_lo = (bl.mx == 1) || (bl.myMpiPos_x == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.mx == 1) || (bl.myMpiPos_x == bl.mx - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Bwidth_X, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
                     IncompApplyBCUVWX(int(id3[0]), int(id3[1]), int(id3[2]),
                                       bl, prm, bc_lo, bc_hi, do_lo, do_hi, u, v, w);
                 });
             }).wait();
        }
    }

    // Y-direction
    if (bl.DimY)
    {
        ExchangeHaloAxis(q, YDIR, 3, u, v, w);
        const BConditions bc_lo = Ss_.Boundarys[YMIN], bc_hi = Ss_.Boundarys[YMAX];
        const bool do_lo = (bl.my == 1) || (bl.myMpiPos_y == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.my == 1) || (bl.myMpiPos_y == bl.my - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Xmax, bl.Bwidth_Y, bl.Zmax), [=](sycl::id<3> id3) {
                     IncompApplyBCUVWY(int(id3[0]), int(id3[1]), int(id3[2]),
                                       bl, prm, bc_lo, bc_hi, do_lo, do_hi, u, v, w);
                 });
             }).wait();
        }
    }

    // Z-direction
    if (bl.DimZ)
    {
        ExchangeHaloAxis(q, ZDIR, 3, u, v, w);
        const BConditions bc_lo = Ss_.Boundarys[ZMIN], bc_hi = Ss_.Boundarys[ZMAX];
        const bool do_lo = (bl.mz == 1) || (bl.myMpiPos_z == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.mz == 1) || (bl.myMpiPos_z == bl.mz - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Xmax, bl.Ymax, bl.Bwidth_Z), [=](sycl::id<3> id3) {
                     IncompApplyBCUVWZ(int(id3[0]), int(id3[1]), int(id3[2]),
                                       bl, prm, bc_lo, bc_hi, do_lo, do_hi, u, v, w);
                 });
             }).wait();
        }
    }

    t_bc_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
}

void IncompSolver::BoundaryConditionP(sycl::queue &q, real_t *p)
{
    auto t0 = std::chrono::high_resolution_clock::now();
    Block bl = bl_;

    if (bl.DimX)
    {
        ExchangeHaloAxis(q, XDIR, 1, p, nullptr, nullptr);
        const BConditions bc_lo = Ss_.Boundarys[XMIN], bc_hi = Ss_.Boundarys[XMAX];
        const bool do_lo = (bl.mx == 1) || (bl.myMpiPos_x == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.mx == 1) || (bl.myMpiPos_x == bl.mx - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Bwidth_X, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
                     IncompApplyBCPX(int(id3[0]), int(id3[1]), int(id3[2]), bl, bc_lo, bc_hi, do_lo, do_hi, p);
                 });
             }).wait();
        }
    }
    if (bl.DimY)
    {
        ExchangeHaloAxis(q, YDIR, 1, p, nullptr, nullptr);
        const BConditions bc_lo = Ss_.Boundarys[YMIN], bc_hi = Ss_.Boundarys[YMAX];
        const bool do_lo = (bl.my == 1) || (bl.myMpiPos_y == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.my == 1) || (bl.myMpiPos_y == bl.my - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Xmax, bl.Bwidth_Y, bl.Zmax), [=](sycl::id<3> id3) {
                     IncompApplyBCPY(int(id3[0]), int(id3[1]), int(id3[2]), bl, bc_lo, bc_hi, do_lo, do_hi, p);
                 });
             }).wait();
        }
    }
    if (bl.DimZ)
    {
        ExchangeHaloAxis(q, ZDIR, 1, p, nullptr, nullptr);
        const BConditions bc_lo = Ss_.Boundarys[ZMIN], bc_hi = Ss_.Boundarys[ZMAX];
        const bool do_lo = (bl.mz == 1) || (bl.myMpiPos_z == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.mz == 1) || (bl.myMpiPos_z == bl.mz - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Xmax, bl.Ymax, bl.Bwidth_Z), [=](sycl::id<3> id3) {
                     IncompApplyBCPZ(int(id3[0]), int(id3[1]), int(id3[2]), bl, bc_lo, bc_hi, do_lo, do_hi, p);
                 });
             }).wait();
        }
    }

    t_bc_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
}

void IncompSolver::BoundaryConditionScalar(sycl::queue &q, real_t *f)
{
    Block bl = bl_;
    if (bl.DimX)
    {
        ExchangeHaloAxis(q, XDIR, 1, f, nullptr, nullptr);
        const BConditions bc_lo = (Ss_.Boundarys[XMIN] == Periodic) ? Periodic : Symmetry;
        const BConditions bc_hi = (Ss_.Boundarys[XMAX] == Periodic) ? Periodic : Symmetry;
        const bool do_lo = (bl.mx == 1) || (bl.myMpiPos_x == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.mx == 1) || (bl.myMpiPos_x == bl.mx - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Bwidth_X, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
                     IncompApplyBCPX(int(id3[0]), int(id3[1]), int(id3[2]), bl, bc_lo, bc_hi, do_lo, do_hi, f);
                 });
             }).wait();
        }
    }
    if (bl.DimY)
    {
        ExchangeHaloAxis(q, YDIR, 1, f, nullptr, nullptr);
        const BConditions bc_lo = (Ss_.Boundarys[YMIN] == Periodic) ? Periodic : Symmetry;
        const BConditions bc_hi = (Ss_.Boundarys[YMAX] == Periodic) ? Periodic : Symmetry;
        const bool do_lo = (bl.my == 1) || (bl.myMpiPos_y == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.my == 1) || (bl.myMpiPos_y == bl.my - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Xmax, bl.Bwidth_Y, bl.Zmax), [=](sycl::id<3> id3) {
                     IncompApplyBCPY(int(id3[0]), int(id3[1]), int(id3[2]), bl, bc_lo, bc_hi, do_lo, do_hi, f);
                 });
             }).wait();
        }
    }
    if (bl.DimZ)
    {
        ExchangeHaloAxis(q, ZDIR, 1, f, nullptr, nullptr);
        const BConditions bc_lo = (Ss_.Boundarys[ZMIN] == Periodic) ? Periodic : Symmetry;
        const BConditions bc_hi = (Ss_.Boundarys[ZMAX] == Periodic) ? Periodic : Symmetry;
        const bool do_lo = (bl.mz == 1) || (bl.myMpiPos_z == 0 && bc_lo != Periodic);
        const bool do_hi = (bl.mz == 1) || (bl.myMpiPos_z == bl.mz - 1 && bc_hi != Periodic);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Xmax, bl.Ymax, bl.Bwidth_Z), [=](sycl::id<3> id3) {
                     IncompApplyBCPZ(int(id3[0]), int(id3[1]), int(id3[2]), bl, bc_lo, bc_hi, do_lo, do_hi, f);
                 });
             }).wait();
        }
    }
}

void IncompSolver::SubtractMeanPressure(sycl::queue &q, real_t *p)
{
    Block bl = bl_;
    s_red_[3] = _DF(0.0);
    auto red_sum = sycl_reduction_plus(s_red_[3]);

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner), red_sum,
                        [=](sycl::id<3> id3, auto &sum) {
                            int i = int(id3[0]) + bl.Bwidth_X;
                            int j = int(id3[1]) + bl.Bwidth_Y;
                            int k = int(id3[2]) + bl.Bwidth_Z;
                            sum += p[incomp_idx(i, j, k, bl.Xmax, bl.Ymax)];
                        });
     }).wait();

    real_t p_sum = s_red_[3];
#ifdef USE_MPI
    real_t g_sum = _DF(0.0);
    Ss_.mpiTrans->communicator->allReduce(&p_sum, &g_sum, 1, Ss_.mpiTrans->data_type, mpiUtils::MpiComm::SUM);
    p_sum = g_sum;
#endif
    const double n_global = double(bl.mx * bl.X_inner) * double(bl.my * bl.Y_inner) * double(bl.mz * bl.Z_inner);
    const real_t mean_p = real_t(double(p_sum) / n_global);

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<3>(bl.Xmax, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
             int id = incomp_idx(int(id3[0]), int(id3[1]), int(id3[2]), bl.Xmax, bl.Ymax);
             p[id] -= mean_p;
         });
     }).wait();
}

real_t IncompSolver::ComputeTimeStep(sycl::queue &q, int iter, real_t dt_prev)
{
    if (!prm_.adapt_dt)
        return prm_.fixed_dt;

    Block bl = bl_;
    const real_t *u = d_.u, *v = d_.v, *w = d_.w;
    s_red_[2] = _DF(0.0);
    auto red_max = sycl_reduction_max(s_red_[2]);

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner), red_max,
                        [=](sycl::id<3> id3, auto &rmax) {
                            int i = int(id3[0]) + bl.Bwidth_X;
                            int j = int(id3[1]) + bl.Bwidth_Y;
                            int k = int(id3[2]) + bl.Bwidth_Z;
                            int id = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
                            real_t rate = _DF(0.0);
                            if (bl.DimX)
                                rate += sycl::fabs(u[id]) * bl._dx;
                            if (bl.DimY)
                                rate += sycl::fabs(v[id]) * bl._dy;
                            if (bl.DimZ)
                                rate += sycl::fabs(w[id]) * bl._dz;
                            rmax.combine(rate);
                        });
     }).wait();

    real_t cfl_rate = s_red_[2];
#ifdef USE_MPI
    real_t g_rate = _DF(0.0);
    Ss_.mpiTrans->communicator->allReduce(&cfl_rate, &g_rate, 1, Ss_.mpiTrans->data_type, mpiUtils::MpiComm::MAX);
    cfl_rate = g_rate;
#endif

    // Viscous stability restriction for explicit AB2 (ConservICLS chkdt.f90)
    real_t inv_h2 = _DF(0.0);
    if (bl.DimX)
        inv_h2 += _DF(2.0) * bl._dx * bl._dx;
    if (bl.DimY)
        inv_h2 += _DF(2.0) * bl._dy * bl._dy;
    if (bl.DimZ)
        inv_h2 += _DF(2.0) * bl._dz * bl._dz;
    real_t nu_max = (mp_ && mp_->Enabled() ? mp_->MaxNuRatio() : (prm_.miu1 / prm_.rho0)) * prm_.visc;
    real_t speed_visc = nu_max * inv_h2;

    real_t speed_surf = _DF(0.0);
    if (mp_ && mp_->Enabled() && mp_->MaxInvWe() > _DF(0.0))
    {
        real_t curv_max = (bl.DimX && bl.DimY && bl.DimZ) ? (_DF(2.0) / bl.dl) : (_DF(1.0) / bl.dl);
        speed_surf = std::sqrt(double(curv_max * mp_->MaxInvWe()) / (double(prm_.rho0) * double(bl.dl) * double(bl.dl)));
    }
    real_t speed_grav = (prm_.iFr > _DF(0.0)) ? std::sqrt(double(prm_.iFr) / double(bl.dl)) : _DF(0.0);

    real_t dt_visc = (speed_visc > _DF(1.0e-14)) ? (_DF(0.4) / speed_visc) : prm_.dt_max;
    real_t dt_conv = (cfl_rate > _DF(1.0e-12)) ? (prm_.cfl_max / cfl_rate) : prm_.dt_max;
    real_t dt_cap = (speed_surf > _DF(1.0e-14)) ? (_DF(0.35) / speed_surf) : prm_.dt_max;
    real_t dt_grav = (speed_grav > _DF(1.0e-14)) ? (_DF(0.4) / speed_grav) : prm_.dt_max;
    real_t dt_new = std::min({prm_.dt_max, dt_visc, dt_conv, dt_cap, dt_grav});
    dt_new = std::max(prm_.dt_min, dt_new);

    if (iter > 1 && dt_prev > _DF(0.0))
        dt_new = std::min(dt_new, _DF(1.05) * dt_prev);

    return dt_new;
}

void IncompSolver::Step(sycl::queue &q, int iter, real_t dt, real_t dt_old, real_t time)
{
    Block bl = bl_;
    IncompFlowData fd = d_;

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(round_up_sz(bl.X_inner, l_rng[0]),
                                  round_up_sz(bl.Y_inner, l_rng[1]),
                                  round_up_sz(bl.Z_inner, l_rng[2]));

    // =========================================================================
    // 0. Multiphase Level-Set / HRLS Advection, Reinit & Mass Correction
    //    (Matches ConservICLS main.f90 order: LS -> NS)
    // =========================================================================
    auto bc_sc = [this](sycl::queue &qq, real_t *f) { this->BoundaryConditionScalar(qq, f); };
    if (mp_ && mp_->Enabled())
    {
        if (!mp_->SolveNS())
        {
            mp_->SetAnalyticVelocity(q, time - _DF(0.5) * dt, d_ucc_, d_vcc_, d_wcc_);
            mp_->StepLevelSet(q, iter, dt, time, bc_sc,
                              d_ucc_, d_vcc_, d_wcc_,
                              fd.rho, fd.miu, fd.rho_u, fd.rho_v, fd.rho_w);
            prm_.rho_avr = mp_->RhoAvr();
            n_steps_done_++;
            return;
        }
        else
        {
            real_t *ucc = d_ucc_, *vcc = d_vcc_, *wcc = d_wcc_;
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                     int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
                     int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
                     int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
                     if (i >= bl.X_inner + bl.Bwidth_X || j >= bl.Y_inner + bl.Bwidth_Y || k >= bl.Z_inner + bl.Bwidth_Z)
                         return;
                     int id = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
                     ucc[id] = bl.DimX ? _DF(0.5) * (fd.u[id] + fd.u[incomp_idx(i - 1, j, k, bl.Xmax, bl.Ymax)]) : _DF(0.0);
                     vcc[id] = bl.DimY ? _DF(0.5) * (fd.v[id] + fd.v[incomp_idx(i, j - 1, k, bl.Xmax, bl.Ymax)]) : _DF(0.0);
                     wcc[id] = bl.DimZ ? _DF(0.5) * (fd.w[id] + fd.w[incomp_idx(i, j, k - 1, bl.Xmax, bl.Ymax)]) : _DF(0.0);
                 });
             }).wait();

            mp_->StepLevelSet(q, iter, dt, time, bc_sc,
                              d_ucc_, d_vcc_, d_wcc_,
                              fd.rho, fd.miu, fd.rho_u, fd.rho_v, fd.rho_w);
            prm_.rho_avr = mp_->RhoAvr();
        }
    }

    IncompParams prm = prm_;

    // =========================================================================
    // 1. Explicit AB2 Momentum Predictor u -> u** (ConservICLS ab2_star2)
    // =========================================================================
    auto t_ab0 = std::chrono::high_resolution_clock::now();

    // 1a. Convection
    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             if (prm.conv_scheme == INCOMP_CNTR2)
                 IncompMomConvCNTR2Kernel(i, j, k, bl, fd.u, fd.v, fd.w, fd.du_new, fd.dv_new, fd.dw_new);
             else if (prm.conv_scheme == INCOMP_UPW2B)
                 IncompMomConvUPW2BKernel(i, j, k, bl, fd.u, fd.v, fd.w, fd.du_new, fd.dv_new, fd.dw_new);
             else
                 IncompMomConvWENO5Kernel(i, j, k, bl, fd.u, fd.v, fd.w, fd.du_new, fd.dv_new, fd.dw_new);
         });
     }).wait();

    // 1b. Diffusion + Gravity + Body Force
    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             IncompMomDiffGravKernel(i, j, k, bl, prm,
                                     fd.u, fd.v, fd.w, fd.miu,
                                     fd.rho_u, fd.rho_v, fd.rho_w,
                                     fd.du_new, fd.dv_new, fd.dw_new);
         });
     }).wait();

    // 1c. Variable-dt AB2 update (Euler on first step)
    const real_t r_dt = (iter > 1 && dt_old > _DF(1.0e-30)) ? (dt / dt_old) : _DF(1.0);
    const real_t ab1 = (iter == 1) ? _DF(1.0) : (_DF(1.0) + _DF(0.5) * r_dt);
    const real_t ab2_c = (iter == 1) ? _DF(0.0) : (-_DF(0.5) * r_dt);

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             IncompAB2Star2Kernel(i, j, k, bl, dt, ab1, ab2_c,
                                  fd.u, fd.v, fd.w,
                                  fd.du_new, fd.dv_new, fd.dw_new,
                                  fd.du_old, fd.dv_old, fd.dw_old,
                                  fd.u2, fd.v2, fd.w2);
         });
     }).wait();

    // 1d. Multiphase surface tension (CSF / CSS) accumulated with AB2 (ConservICLS cont_surf_force)
    if (mp_ && mp_->Enabled())
    {
        mp_->ComputeSurfaceTension(q, bc_sc, fd.rho_u, fd.rho_v, fd.rho_w,
                                   fd.surfx, fd.surfy, fd.surfz);
        mp_->AddSurfaceTensionAB2(q, dt, ab1, ab2_c,
                                  fd.surfx, fd.surfy, fd.surfz,
                                  fd.u2, fd.v2, fd.w2);
    }

    t_ab2_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_ab0).count();

    // =========================================================================
    // 2. Dodd & Ferrante Pressure Splitting + libPoissonX Solve
    //    (Supports n_piter == 1 single-pass AND n_piter > 1 Picard loop)
    // =========================================================================
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);
    if (iter == 1)
    {
        q.memcpy(fd.p_hat, fd.p_new, ntot * sizeof(real_t)).wait();
    }
    else
    {
        const real_t c1 = _DF(1.0) + r_dt;
        const real_t c2 = -r_dt;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
                 size_t i = idx[0];
                 fd.p_hat[i] = c1 * fd.p_new[i] + c2 * fd.p_old[i];
             });
         }).wait();
    }
    BoundaryConditionP(q, fd.p_hat);

    const real_t inv_rho0 = _DF(1.0) / prm.rho0;
    const real_t coef_rhs = prm.rho0 / dt;

    for (int iter_p = 0; iter_p < prm.n_piter; ++iter_p)
    {
        // 2a. Apply Dodd & Ferrante split pressure term: u** -> u*
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                 int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
                 int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
                 int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
                 IncompApplyPhatKernel(i, j, k, bl, dt, inv_rho0,
                                       fd.u2, fd.v2, fd.w2, fd.p_hat,
                                       fd.rho_u, fd.rho_v, fd.rho_w,
                                       fd.u_star, fd.v_star, fd.w_star);
             });
         }).wait();

        // Enforce boundary velocities on u* (wall normal = 0, inflow, periodic/MPI halos)
        BoundaryConditionUVW(q, fd.u_star, fd.v_star, fd.w_star);

        // 2b. Fill Poisson RHS: p = (rho0 / dt) * div(u*)
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                 int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
                 int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
                 int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
                 IncompFillPsKernel(i, j, k, bl, coef_rhs,
                                    fd.u_star, fd.v_star, fd.w_star, fd.p);
             });
         }).wait();

        // 2c. Direct 3D Poisson Solve via libPoissonX IN-PLACE on fd.p!
        auto t_p0 = std::chrono::high_resolution_clock::now();
#ifdef USE_MPI
        dist_poisson_->solve(fd.p);
#else
        poisson_->solve(fd.p);
#endif
        t_poisson_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_p0).count();

        if (is_singular_)
            SubtractMeanPressure(q, fd.p);

        BoundaryConditionP(q, fd.p);

        if (iter_p + 1 < prm.n_piter)
            q.memcpy(fd.p_hat, fd.p, ntot * sizeof(real_t)).wait();
    }

    // =========================================================================
    // 3. Velocity Correction u* -> u^{n+1} (ConservICLS correc)
    // =========================================================================
    auto t_c0 = std::chrono::high_resolution_clock::now();
    const real_t dt_over_rho0 = dt * inv_rho0;

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             IncompCorrecKernel(i, j, k, bl, dt_over_rho0,
                                fd.u_star, fd.v_star, fd.w_star, fd.p,
                                fd.u, fd.v, fd.w);
         });
     }).wait();

    t_correc_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_c0).count();

    BoundaryConditionUVW(q, fd.u, fd.v, fd.w);

    // Rotate pressure history: p_old = p_new; p_new = p;
    q.memcpy(fd.p_old, fd.p_new, ntot * sizeof(real_t)).wait();
    q.memcpy(fd.p_new, fd.p, ntot * sizeof(real_t)).wait();

    n_steps_done_++;
}

void IncompSolver::SyncToFlowData(sycl::queue &q, FlowData &d_fstate)
{
    Block bl = bl_;
    IncompFlowData fd = d_;

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(round_up_sz(bl.X_inner, l_rng[0]),
                                  round_up_sz(bl.Y_inner, l_rng[1]),
                                  round_up_sz(bl.Z_inner, l_rng[2]));

    real_t *uc = d_fstate.u, *vc = d_fstate.v, *wc = d_fstate.w;
    real_t *pc = d_fstate.p, *rhoc = d_fstate.rho;

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             IncompAvgVelCenterKernel(i, j, k, bl,
                                      fd.u, fd.v, fd.w, fd.p, fd.rho,
                                      uc, vc, wc, pc, rhoc);
         });
     }).wait();

    if (mp_ && mp_->Enabled())
    {
        if (!mp_->SolveNS() && d_ucc_ && d_vcc_ && d_wcc_)
        {
            const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);
            q.memcpy(uc, d_ucc_, ntot * sizeof(real_t));
            q.memcpy(vc, d_vcc_, ntot * sizeof(real_t));
            q.memcpy(wc, d_wcc_, ntot * sizeof(real_t));
            q.wait();
        }
        mp_->SyncToFlowData(q, d_fstate);
    }
}

void IncompSolver::CheckMultiphaseDiagnostics(sycl::queue &q, int iter, real_t time)
{
    if (mp_ && mp_->Enabled())
        mp_->CheckDiagnostics(q, iter, time, d_.p);
}

void IncompSolver::CheckDivergence(sycl::queue &q, int iter, real_t &div_max, real_t &div_tot)
{
    Block bl = bl_;
    const real_t *u = d_.u, *v = d_.v, *w = d_.w;

    s_red_[0] = _DF(0.0);
    s_red_[1] = _DF(0.0);
    auto red_max = sycl_reduction_max(s_red_[0]);
    auto red_sum = sycl_reduction_plus(s_red_[1]);

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner), red_max, red_sum,
                        [=](sycl::id<3> id3, auto &rmax, auto &rsum) {
                            int i = int(id3[0]) + bl.Bwidth_X;
                            int j = int(id3[1]) + bl.Bwidth_Y;
                            int k = int(id3[2]) + bl.Bwidth_Z;
                            int id = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
                            real_t div = _DF(0.0);
                            if (bl.DimX)
                                div += (u[id] - u[incomp_idx(i - 1, j, k, bl.Xmax, bl.Ymax)]) * bl._dx;
                            if (bl.DimY)
                                div += (v[id] - v[incomp_idx(i, j - 1, k, bl.Xmax, bl.Ymax)]) * bl._dy;
                            if (bl.DimZ)
                                div += (w[id] - w[incomp_idx(i, j, k - 1, bl.Xmax, bl.Ymax)]) * bl._dz;
                            rsum += div;
                            rmax.combine(sycl::fabs(div));
                        });
     }).wait();

    div_max = s_red_[0];
    div_tot = s_red_[1];
#ifdef USE_MPI
    real_t g_max = _DF(0.0), g_tot = _DF(0.0);
    Ss_.mpiTrans->communicator->allReduce(&div_max, &g_max, 1, Ss_.mpiTrans->data_type, mpiUtils::MpiComm::MAX);
    Ss_.mpiTrans->communicator->allReduce(&div_tot, &g_tot, 1, Ss_.mpiTrans->data_type, mpiUtils::MpiComm::SUM);
    div_max = g_max;
    div_tot = g_tot;
#endif

    if (rank_ == 0)
    {
        std::cout << "[IncompSolver] Step=" << std::setw(7) << iter
                  << " | div_Linf=" << std::scientific << std::setprecision(4) << div_max
                  << " | div_Tot=" << div_tot << std::defaultfloat << std::endl;
    }
}

void IncompSolver::CheckAnalyticalError(sycl::queue &q, real_t time)
{
    if (!prm_.check_analytical)
        return;

    Block bl = bl_;
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);
    std::vector<real_t> hu(ntot), hv(ntot), hw(ntot), hp(ntot);
    q.memcpy(hu.data(), d_.u, ntot * sizeof(real_t));
    q.memcpy(hv.data(), d_.v, ntot * sizeof(real_t));
    q.memcpy(hw.data(), d_.w, ntot * sizeof(real_t));
    q.memcpy(hp.data(), d_.p, ntot * sizeof(real_t));
    q.wait();

    double loc_e2 = 0.0, loc_r2 = 0.0, loc_emax = 0.0;

    for (int k = bl.Bwidth_Z; k < bl.Bwidth_Z + bl.Z_inner; ++k)
    {
        for (int j = bl.Bwidth_Y; j < bl.Bwidth_Y + bl.Y_inner; ++j)
        {
            for (int i = bl.Bwidth_X; i < bl.Bwidth_X + bl.X_inner; ++i)
            {
                int id = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
                double xc = bl.DimX ? (double(i - bl.Bwidth_X + bl.myMpiPos_x * bl.X_inner) + 0.5) * double(bl.dx) + double(bl.Domain_xmin) : 0.0;
                double yc = bl.DimY ? (double(j - bl.Bwidth_Y + bl.myMpiPos_y * bl.Y_inner) + 0.5) * double(bl.dy) + double(bl.Domain_ymin) : 0.0;
                double zc = bl.DimZ ? (double(k - bl.Bwidth_Z + bl.myMpiPos_z * bl.Z_inner) + 0.5) * double(bl.dz) + double(bl.Domain_zmin) : 0.0;
                double xu = xc + 0.5 * double(bl.dx);
                double yv = yc + 0.5 * double(bl.dy);

                if (prm_.init_case == INCOMP_INIT_TGV2D && bl.DimX && bl.DimY)
                {
                    double kx = 2.0 * double(pi) / double(bl.Domain_length);
                    double ky = 2.0 * double(pi) / double(bl.Domain_width);
                    double decay = std::exp(-(kx * kx + ky * ky) * double(prm_.visc) * double(time));
                    double u_ex = -std::cos(kx * (xu - double(bl.Domain_xmin))) * std::sin(ky * (yc - double(bl.Domain_ymin))) * decay;
                    double v_ex = std::sin(kx * (xc - double(bl.Domain_xmin))) * std::cos(ky * (yv - double(bl.Domain_ymin))) * decay;
                    double eu = double(hu[id]) - u_ex;
                    double ev = double(hv[id]) - v_ex;
                    loc_e2 += eu * eu + ev * ev;
                    loc_r2 += u_ex * u_ex + v_ex * v_ex;
                    loc_emax = std::max({loc_emax, std::fabs(eu), std::fabs(ev)});
                }
                else if (prm_.init_case == INCOMP_INIT_POISEUILLE)
                {
                    double eta = bl.DimZ ? (zc - double(bl.Domain_zmin)) / double(bl.Domain_height)
                                         : (yc - double(bl.Domain_ymin)) / double(bl.Domain_width);
                    double u_ex = 6.0 * double(prm_.u_bulk) * eta * (1.0 - eta);
                    double u_num = (prm_.poiseuille_dir == 0) ? double(hu[id]) : double(hv[id]);
                    double eu = u_num - u_ex;
                    loc_e2 += eu * eu;
                    loc_r2 += u_ex * u_ex;
                    loc_emax = std::max(loc_emax, std::fabs(eu));
                }
                else if (prm_.init_case == INCOMP_INIT_COUETTE)
                {
                    double eta = bl.DimZ ? (zc - double(bl.Domain_zmin)) / double(bl.Domain_height)
                                         : (yc - double(bl.Domain_ymin)) / double(bl.Domain_width);
                    double ulo = bl.DimZ ? double(prm_.wall_vel[ZMIN][0]) : double(prm_.wall_vel[YMIN][0]);
                    double uhi = bl.DimZ ? double(prm_.wall_vel[ZMAX][0]) : double(prm_.wall_vel[YMAX][0]);
                    double u_ex = ulo + (uhi - ulo) * eta;
                    double eu = double(hu[id]) - u_ex;
                    loc_e2 += eu * eu;
                    loc_r2 += u_ex * u_ex;
                    loc_emax = std::max(loc_emax, std::fabs(eu));
                }
            }
        }
    }

    double g_e2 = loc_e2, g_r2 = loc_r2, g_emax = loc_emax;
#ifdef USE_MPI
    Ss_.mpiTrans->communicator->allReduce(&loc_e2, &g_e2, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
    Ss_.mpiTrans->communicator->allReduce(&loc_r2, &g_r2, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
    Ss_.mpiTrans->communicator->allReduce(&loc_emax, &g_emax, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::MAX);
#endif
    double rel_l2 = (g_r2 > 1.0e-30) ? std::sqrt(g_e2 / g_r2) : std::sqrt(g_e2);

    if (rank_ == 0)
    {
        std::cout << "[IncompSolver] Analytical Verification (t=" << std::fixed << std::setprecision(6) << time
                  << "): rel_L2=" << std::scientific << std::setprecision(4) << rel_l2
                  << " | Linf=" << g_emax << std::defaultfloat << std::endl;
    }
}

void IncompSolver::PrintSummary() const
{
    if (rank_ != 0)
        return;

    const double total = t_ab2_ + t_poisson_ + t_correc_ + t_bc_;
    const double ms_step = (n_steps_done_ > 0) ? (1000.0 * total / n_steps_done_) : 0.0;
    const double ms_pois = (n_steps_done_ > 0) ? (1000.0 * t_poisson_ / n_steps_done_) : 0.0;
    std::cout << "<--------------------------------------------------->\n"
              << "[IncompSolver] Summary (" << n_steps_done_ << " steps, " << nranks_ << " rank(s)):\n"
              << "  AB2 Momentum (s) : " << std::fixed << std::setprecision(4) << t_ab2_ << "\n"
              << "  libPoissonX  (s) : " << t_poisson_ << "  (" << std::setprecision(3) << ms_pois << " ms/step)\n"
              << "  Correc       (s) : " << std::setprecision(4) << t_correc_ << "\n"
              << "  BC + Halo    (s) : " << t_bc_ << "\n"
              << "  Total        (s) : " << total << "  (" << std::setprecision(3) << ms_step << " ms/step)\n"
              << "<--------------------------------------------------->\n"
              << std::defaultfloat;
    if (mp_ && mp_->Enabled())
        mp_->PrintSummary();
}
