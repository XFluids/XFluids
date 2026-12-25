#include "Multiphase_solver.h"
#include "Multiphase_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace
{
inline size_t mp_round_up(size_t n, size_t m)
{
    return ((n + m - 1) / m) * m;
}

// Small dense linear system solver Ax = b (Gaussian elimination with partial pivoting)
// Eliminates LAPACK dependency for (N-1)x(N-1) N-phase mass-correction Jacobian.
bool solve_dense_linear(int n, std::vector<double> &A, std::vector<double> &b)
{
    for (int col = 0; col < n; ++col)
    {
        int piv = col;
        double max_v = std::fabs(A[col * n + col]);
        for (int r = col + 1; r < n; ++r)
        {
            double v = std::fabs(A[r * n + col]);
            if (v > max_v)
            {
                max_v = v;
                piv = r;
            }
        }
        if (max_v < 1.0e-15)
            return false;
        if (piv != col)
        {
            for (int c = col; c < n; ++c)
                std::swap(A[col * n + c], A[piv * n + c]);
            std::swap(b[col], b[piv]);
        }
        double inv_diag = 1.0 / A[col * n + col];
        for (int r = col + 1; r < n; ++r)
        {
            double f = A[r * n + col] * inv_diag;
            if (f == 0.0)
                continue;
            for (int c = col + 1; c < n; ++c)
                A[r * n + c] -= f * A[col * n + c];
            b[r] -= f * b[col];
        }
    }
    for (int r = n - 1; r >= 0; --r)
    {
        double sum = b[r];
        for (int c = r + 1; c < n; ++c)
            sum -= A[r * n + c] * b[c];
        b[r] = sum / A[r * n + r];
    }
    return true;
}
} // namespace

MultiphaseSolver::MultiphaseSolver(Setup &setup)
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
    if (Enabled())
        ComputePhaseTensions();
}

MultiphaseSolver::~MultiphaseSolver()
{
    if (!allocated_)
        return;

    auto safe_free_r = [&](real_t *&ptr) {
        if (ptr)
        {
            sycl::free(ptr, q_);
            ptr = nullptr;
        }
    };
    auto safe_free_i = [&](int *&ptr) {
        if (ptr)
        {
            sycl::free(ptr, q_);
            ptr = nullptr;
        }
    };

#ifdef USE_MPI
    for (int a = 0; a < 3; ++a)
    {
        safe_free_i(int_halo_[a].d_send_lo);
        safe_free_i(int_halo_[a].d_send_hi);
        safe_free_i(int_halo_[a].d_recv_lo);
        safe_free_i(int_halo_[a].d_recv_hi);
#ifndef AWARE_MPI
        safe_free_i(int_halo_[a].h_send_lo);
        safe_free_i(int_halo_[a].h_send_hi);
        safe_free_i(int_halo_[a].h_recv_lo);
        safe_free_i(int_halo_[a].h_recv_hi);
#endif
    }
#endif

    safe_free_r(s_red_);
    if (d_.d_shapes)
    {
        sycl::free(d_.d_shapes, q_);
        d_.d_shapes = nullptr;
    }
    safe_free_r(d_.d_miu_phase);
    safe_free_r(d_.d_rho_phase);
    safe_free_r(d_.d_eps);
    safe_free_r(d_.surfx_old);
    safe_free_r(d_.surfy_old);
    safe_free_r(d_.surfz_old);
    safe_free_r(d_.Tyz);
    safe_free_r(d_.Txz);
    safe_free_r(d_.Txy);
    safe_free_r(d_.Tzz);
    safe_free_r(d_.Tyy);
    safe_free_r(d_.Txx);
    safe_free_r(d_.nz_c);
    safe_free_r(d_.ny_c);
    safe_free_r(d_.nx_c);
    safe_free_r(d_.curv);
    safe_free_r(d_.heav);
    safe_free_r(d_.alpha_val);
    safe_free_i(d_.alpha_id);
    safe_free_i(d_.chi_nb_tmp);
    safe_free_i(d_.chi_nb);
    safe_free_i(d_.chi_3);
    safe_free_i(d_.chi_2);
    safe_free_i(d_.chi_1);
    safe_free_i(d_.chi);
    safe_free_r(d_.sgn);
    safe_free_r(d_.rhs);
    safe_free_r(d_.phi_3);
    safe_free_r(d_.phi_2);
    safe_free_r(d_.phi_1);
    safe_free_r(d_.phi);
    allocated_ = false;
}

void MultiphaseSolver::ReadParamsFromJson()
{
    if (!j_conf.contains("multiphase") || !j_conf.at("multiphase").is_object())
        return;

    const auto &jm = j_conf.at("multiphase");
    std::string mode_s = jm.value("mode", std::string("none"));
    if (mode_s == "icls" || mode_s == "ICLS")
        mp_.mode = MP_ICLS;
    else if (mode_s == "hrls" || mode_s == "HRLS")
        mp_.mode = MP_HRLS;
    else
        mp_.mode = MP_NONE;

    if (mp_.mode == MP_NONE)
        return;

    std::string st_s = jm.value("surface_tension", std::string("CSF"));
    if (st_s == "CSS" || st_s == "css")
        mp_.st_method = ST_CSS;
    else if (st_s == "NONE" || st_s == "none")
        mp_.st_method = ST_NONE;
    else
        mp_.st_method = ST_CSF;

    std::string ic_s = jm.value("init_case", std::string("droplet"));
    if (ic_s == "triple_lens")
        mp_.init_case = MP_INIT_TRIPLE_LENS;
    else if (ic_s == "serpentine_2d")
        mp_.init_case = MP_INIT_SERPENTINE_2D;
    else if (ic_s == "serpentine_3d")
        mp_.init_case = MP_INIT_SERPENTINE_3D;
    else if (ic_s == "layer")
        mp_.init_case = MP_INIT_LAYER;
    else
        mp_.init_case = MP_INIT_DROPLET;

    mp_.solve_ns = jm.value("solve_ns", true);
    mp_.re_initialization = jm.value("re_initialization", true);
    mp_.conservative_ls = jm.value("conservative_ls", true);
    mp_.reinit_step = jm.value("reinit_step", 5);
    mp_.reinit_iter_max = jm.value("reinit_iter_max", 5);
    mp_.inflate_step = jm.value("inflate_step", mp_.reinit_step);
    mp_.We = jm.value("We", 1.0);
    mp_.narrow_band_cells = jm.value("narrow_band_cells", 6.0);
    mp_.eps_h_cells = jm.value("eps_h_cells", 1.5);
    mp_.layer_pos = jm.value("layer_pos", 0.5);
    mp_.layer_amp = jm.value("layer_amp", 0.0);
    mp_.serpentine_T = jm.value("serpentine_T", 4.0);
    mp_.check_laplace = jm.value("check_laplace", false);

    mp_.nphase = (mp_.mode == MP_ICLS) ? 2 : jm.value("nphase", 3);
    if (mp_.nphase < 2 || mp_.nphase > kMaxMPPhases)
        throw std::invalid_argument("MultiphaseSolver: nphase must be in [2, 32]");

    // Phase densities & viscosities
    if (jm.contains("rho_phase"))
    {
        auto rv = jm.at("rho_phase").get<std::vector<real_t>>();
        for (int m = 0; m < mp_.nphase && m < int(rv.size()); ++m)
            mp_.rho_phase[m] = rv[m];
    }
    else
    {
        mp_.rho_phase[0] = jm.value("rho1", 1.0);
        mp_.rho_phase[1] = jm.value("rho2", 1.0);
    }

    if (jm.contains("miu_phase"))
    {
        auto mv = jm.at("miu_phase").get<std::vector<real_t>>();
        for (int m = 0; m < mp_.nphase && m < int(mv.size()); ++m)
            mp_.miu_phase[m] = mv[m];
    }
    else
    {
        mp_.miu_phase[0] = jm.value("miu1", 1.0);
        mp_.miu_phase[1] = jm.value("miu2", 1.0);
    }

    // Pairwise inverse Weber matrix
    if (jm.contains("invWe_pair"))
    {
        const auto &mat = jm.at("invWe_pair");
        if (mat.is_array() && !mat.empty() && mat[0].is_array())
        {
            for (int a = 0; a < mp_.nphase && a < int(mat.size()); ++a)
                for (int b = 0; b < mp_.nphase && b < int(mat[a].size()); ++b)
                    mp_.invWe_pair[a * kMaxMPPhases + b] = mat[a][b].get<real_t>();
        }
        else if (mat.is_array())
        {
            auto flat = mat.get<std::vector<real_t>>();
            for (int a = 0; a < mp_.nphase; ++a)
                for (int b = 0; b < mp_.nphase; ++b)
                    if (a * mp_.nphase + b < int(flat.size()))
                        mp_.invWe_pair[a * kMaxMPPhases + b] = flat[a * mp_.nphase + b];
        }
    }
    else
    {
        real_t inv_we = (mp_.We > _DF(1.0e-14)) ? (_DF(1.0) / mp_.We) : _DF(0.0);
        for (int a = 0; a < mp_.nphase; ++a)
            for (int b = 0; b < mp_.nphase; ++b)
                mp_.invWe_pair[a * kMaxMPPhases + b] = (a == b) ? _DF(0.0) : inv_we;
    }

    // Shapes list (droplets / bubbles / lenses)
    mp_.n_shapes = 0;
    if (jm.contains("shapes") && jm.at("shapes").is_array())
    {
        for (const auto &js : jm.at("shapes"))
        {
            if (mp_.n_shapes >= kMaxMPShapes)
                break;
            MPShape sh;
            sh.phase = js.value("phase", 2);
            auto c = js.value("center", std::vector<real_t>{_DF(0.5), _DF(0.5), _DF(0.5)});
            if (c.size() >= 1) sh.cx = c[0];
            if (c.size() >= 2) sh.cy = c[1];
            if (c.size() >= 3) sh.cz = c[2];
            if (js.contains("radius"))
            {
                if (js.at("radius").is_array())
                {
                    auto r = js.at("radius").get<std::vector<real_t>>();
                    if (r.size() >= 1) sh.rx = r[0];
                    if (r.size() >= 2) sh.ry = r[1];
                    if (r.size() >= 3) sh.rz = r[2];
                }
                else
                {
                    real_t r = js.at("radius").get<real_t>();
                    sh.rx = sh.ry = sh.rz = r;
                }
            }
            mp_.shapes[mp_.n_shapes++] = sh;
        }
    }
    if (mp_.n_shapes == 0 && (mp_.init_case == MP_INIT_DROPLET || mp_.init_case == MP_INIT_TRIPLE_LENS ||
                              mp_.init_case == MP_INIT_SERPENTINE_2D || mp_.init_case == MP_INIT_SERPENTINE_3D))
    {
        MPShape def;
        def.phase = (mp_.init_case == MP_INIT_TRIPLE_LENS) ? 3 : 2;
        def.cx = _DF(0.5);
        def.cy = _DF(0.5);
        def.cz = _DF(0.5);
        def.rx = def.ry = def.rz = _DF(0.2);
        mp_.shapes[mp_.n_shapes++] = def;
    }
}

void MultiphaseSolver::ComputePhaseTensions()
{
    rho0_ = mp_.rho_phase[0];
    max_nu_ratio_ = _DF(0.0);
    for (int m = 0; m < mp_.nphase; ++m)
    {
        rho0_ = std::min(rho0_, mp_.rho_phase[m]);
        max_nu_ratio_ = std::max(max_nu_ratio_, mp_.miu_phase[m] / mp_.rho_phase[m]);
    }
    rho_avr_ = mp_.rho_phase[0];

    max_inv_we_ = _DF(0.0);
    for (int a = 0; a < mp_.nphase; ++a)
        for (int b = 0; b < mp_.nphase; ++b)
            if (a != b)
                max_inv_we_ = std::max(max_inv_we_, mp_.invWe_pair[a * kMaxMPPhases + b]);

    // Wetted-dispersed check (Phase 1 continuous wetting film separating phases 2..N)
    if (mp_.nphase >= 3)
    {
        real_t s12 = mp_.invWe_pair[0 * kMaxMPPhases + 1];
        real_t s13 = mp_.invWe_pair[0 * kMaxMPPhases + 2];
        real_t s23 = mp_.invWe_pair[1 * kMaxMPPhases + 2];
        mp_.wetted_dispersed = (s23 >= s12 + s13 - _DF(1.0e-6)) && (s12 > _DF(0.0));
    }
    else
    {
        mp_.wetted_dispersed = false;
    }

    // Exact phase-specific tension decomposition gamma_m (matches hrls.f90)
    if (mp_.nphase == 2)
    {
        real_t s12 = mp_.invWe_pair[0 * kMaxMPPhases + 1];
        mp_.gamma_m[0] = _DF(0.5) * s12;
        mp_.gamma_m[1] = _DF(0.5) * s12;
    }
    else if (mp_.nphase == 3)
    {
        real_t s12 = mp_.invWe_pair[0 * kMaxMPPhases + 1];
        real_t s13 = mp_.invWe_pair[0 * kMaxMPPhases + 2];
        real_t s23 = mp_.invWe_pair[1 * kMaxMPPhases + 2];
        mp_.gamma_m[0] = _DF(0.5) * (s12 + s13 - s23);
        mp_.gamma_m[1] = _DF(0.5) * (s12 + s23 - s13);
        mp_.gamma_m[2] = _DF(0.5) * (s13 + s23 - s12);
    }
    else if (mp_.wetted_dispersed)
    {
        mp_.gamma_m[0] = _DF(0.0);
        for (int m = 1; m < mp_.nphase; ++m)
            mp_.gamma_m[m] = mp_.invWe_pair[0 * kMaxMPPhases + m];
    }
    else
    {
        real_t s_tot = _DF(0.0);
        for (int a = 0; a < mp_.nphase; ++a)
            for (int b = 0; b < mp_.nphase; ++b)
                if (a != b)
                    s_tot += mp_.invWe_pair[a * kMaxMPPhases + b];
        for (int m = 0; m < mp_.nphase; ++m)
        {
            real_t s_row = _DF(0.0);
            for (int b = 0; b < mp_.nphase; ++b)
                if (b != m)
                    s_row += mp_.invWe_pair[m * kMaxMPPhases + b];
            mp_.gamma_m[m] = (s_row - s_tot / (_DF(2.0) * real_t(mp_.nphase - 1))) / real_t(mp_.nphase - 2);
        }
    }
}

void MultiphaseSolver::AllocateMemory(sycl::queue &q)
{
    if (!Enabled())
        return;

    q_ = q;
    bl_ = Ss_.BlSz;

    // WENO5 advection & reinitialization require >= 3 ghost cells on all active axes
    if ((bl_.DimX && bl_.Bwidth_X < 3) ||
        (bl_.DimY && bl_.Bwidth_Y < 3) ||
        (bl_.DimZ && bl_.Bwidth_Z < 3))
    {
        throw std::invalid_argument(
            "MultiphaseSolver: Ghost_width must be >= 3 on all active axes for WENO5 ICLS/HRLS");
    }

    h_ref_ = bl_.dl;
    nb2_ = mp_.narrow_band_cells * h_ref_;
    eps_h_ = mp_.eps_h_cells * h_ref_;

    const size_t ntot = size_t(bl_.Xmax) * size_t(bl_.Ymax) * size_t(bl_.Zmax);
    const size_t bytes_r = ntot * sizeof(real_t);
    const size_t bytes_i = ntot * sizeof(int);

    auto alloc_r = [&](real_t *&ptr, size_t cnt = 0) {
        size_t n = (cnt == 0) ? ntot : cnt;
        ptr = sycl::malloc_device<real_t>(n, q);
        if (!ptr)
            throw std::bad_alloc();
        q.memset(ptr, 0, n * sizeof(real_t));
        mem_mb_ += double(n * sizeof(real_t)) / (1024.0 * 1024.0);
    };
    auto alloc_i = [&](int *&ptr, size_t cnt = 0) {
        size_t n = (cnt == 0) ? ntot : cnt;
        ptr = sycl::malloc_device<int>(n, q);
        if (!ptr)
            throw std::bad_alloc();
        q.memset(ptr, 0, n * sizeof(int));
        mem_mb_ += double(n * sizeof(int)) / (1024.0 * 1024.0);
    };

    alloc_r(d_.phi);
    alloc_r(d_.phi_1);
    alloc_r(d_.phi_2);
    alloc_r(d_.phi_3);
    alloc_r(d_.rhs);
    alloc_r(d_.sgn);
    alloc_i(d_.chi);

    if (mp_.mode == MP_HRLS)
    {
        alloc_i(d_.chi_1);
        alloc_i(d_.chi_2);
        alloc_i(d_.chi_3);
        alloc_i(d_.chi_nb);
        alloc_i(d_.chi_nb_tmp);
        alloc_i(d_.alpha_id, size_t(kNSlotAlpha) * ntot);
        alloc_r(d_.alpha_val, size_t(kNSlotAlpha) * ntot);
        alloc_r(d_.d_eps, kMaxMPPhases);
        h_phi_.resize(ntot);
        h_chi_.resize(ntot);
        h_chi_nb_.resize(ntot);
    }

    d_.d_rho_phase = sycl::malloc_device<real_t>(kMaxMPPhases, q);
    d_.d_miu_phase = sycl::malloc_device<real_t>(kMaxMPPhases, q);
    d_.d_shapes = sycl::malloc_device<MPShape>(kMaxMPShapes, q);
    if (!d_.d_rho_phase || !d_.d_miu_phase || !d_.d_shapes)
        throw std::bad_alloc();
    mem_mb_ += double(2 * kMaxMPPhases * sizeof(real_t) + kMaxMPShapes * sizeof(MPShape)) / (1024.0 * 1024.0);
    q.memcpy(d_.d_rho_phase, mp_.rho_phase, kMaxMPPhases * sizeof(real_t));
    q.memcpy(d_.d_miu_phase, mp_.miu_phase, kMaxMPPhases * sizeof(real_t));
    q.memcpy(d_.d_shapes, mp_.shapes, kMaxMPShapes * sizeof(MPShape));

    alloc_r(d_.heav);
    alloc_r(d_.curv);
    alloc_r(d_.nx_c);
    alloc_r(d_.ny_c);
    alloc_r(d_.nz_c);
    if (mp_.st_method == ST_CSS)
    {
        alloc_r(d_.Txx);
        alloc_r(d_.Tyy);
        alloc_r(d_.Tzz);
        alloc_r(d_.Txy);
        alloc_r(d_.Txz);
        alloc_r(d_.Tyz);
    }
    alloc_r(d_.surfx_old);
    alloc_r(d_.surfy_old);
    alloc_r(d_.surfz_old);

    s_red_ = sycl::malloc_shared<real_t>(4, q);
    for (int i = 0; i < 4; ++i)
        s_red_[i] = _DF(0.0);

    init_vol_n_.assign(mp_.nphase, 0.0);
    vol_n_.assign(mp_.nphase, 0.0);

#ifdef USE_MPI
    const size_t axis_sz[3] = {
        (bl_.DimX && bl_.mx > 1) ? size_t(bl_.Bwidth_X) * size_t(bl_.Ymax) * size_t(bl_.Zmax) : 0,
        (bl_.DimY && bl_.my > 1) ? size_t(bl_.Xmax) * size_t(bl_.Bwidth_Y) * size_t(bl_.Zmax) : 0,
        (bl_.DimZ && bl_.mz > 1) ? size_t(bl_.Xmax) * size_t(bl_.Ymax) * size_t(bl_.Bwidth_Z) : 0};
    for (int a = 0; a < 3; ++a)
    {
        if (axis_sz[a] > 0)
        {
            int_halo_[a].cap = axis_sz[a];
            int_halo_[a].d_send_lo = sycl::malloc_device<int>(axis_sz[a], q);
            int_halo_[a].d_send_hi = sycl::malloc_device<int>(axis_sz[a], q);
            int_halo_[a].d_recv_lo = sycl::malloc_device<int>(axis_sz[a], q);
            int_halo_[a].d_recv_hi = sycl::malloc_device<int>(axis_sz[a], q);
            mem_mb_ += 4.0 * double(axis_sz[a] * sizeof(int)) / (1024.0 * 1024.0);
#ifndef AWARE_MPI
            int_halo_[a].h_send_lo = sycl::malloc_host<int>(axis_sz[a], q);
            int_halo_[a].h_send_hi = sycl::malloc_host<int>(axis_sz[a], q);
            int_halo_[a].h_recv_lo = sycl::malloc_host<int>(axis_sz[a], q);
            int_halo_[a].h_recv_hi = sycl::malloc_host<int>(axis_sz[a], q);
#endif
        }
    }
#endif

    q.wait();
    allocated_ = true;

    if (rank_ == 0)
    {
        std::cout << "[MultiphaseSolver] Mode=" << (mp_.mode == MP_ICLS ? "ICLS (2-phase)" : "HRLS (N-phase)")
                  << " | nphase=" << mp_.nphase
                  << " | ST=" << (mp_.st_method == ST_CSS ? "CSS" : (mp_.st_method == ST_CSF ? "CSF" : "NONE"))
                  << " | rho0=" << rho0_
                  << " | reinit_step=" << mp_.reinit_step
                  << " | conservative=" << (mp_.conservative_ls ? "ON" : "OFF")
                  << " | mem=" << std::fixed << std::setprecision(2) << mem_mb_ << " MB"
                  << std::defaultfloat << std::endl;
    }
    (void)bytes_r;
    (void)bytes_i;
}

void MultiphaseSolver::ExchangeHaloIntAxis(sycl::queue &q, Direction dir, int *arr)
{
#ifdef USE_MPI
    const int axis = (dir == XDIR) ? 0 : (dir == YDIR ? 1 : 2);
    const int m_axis = (axis == 0) ? bl_.mx : (axis == 1 ? bl_.my : bl_.mz);
    if (m_axis <= 1)
        return;

    Block bl = bl_;
    auto &hb = int_halo_[axis];
    MpiTrans *tr = Ss_.mpiTrans;

    const bool recv_lo = (tr->neighborsBC[2 * axis] == BC_COPY) || (Ss_.Boundarys[2 * axis] == Periodic);
    const bool recv_hi = (tr->neighborsBC[2 * axis + 1] == BC_COPY) || (Ss_.Boundarys[2 * axis + 1] == Periodic);
    const size_t elems = hb.cap;

    int *d_slo = hb.d_send_lo, *d_shi = hb.d_send_hi;
    int *d_rlo = hb.d_recv_lo, *d_rhi = hb.d_recv_hi;

    if (axis == 0)
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Bwidth_X, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
                 int g = int(id3[0]), j = int(id3[1]), k = int(id3[2]);
                 size_t pos = (size_t(k) * size_t(bl.Ymax) + size_t(j)) * size_t(bl.Bwidth_X) + size_t(g);
                 d_slo[pos] = arr[incomp_idx(bl.Bwidth_X + g, j, k, bl.Xmax, bl.Ymax)];
                 d_shi[pos] = arr[incomp_idx(bl.X_inner + g, j, k, bl.Xmax, bl.Ymax)];
             });
         }).wait();
    }
    else if (axis == 1)
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Xmax, bl.Bwidth_Y, bl.Zmax), [=](sycl::id<3> id3) {
                 int i = int(id3[0]), g = int(id3[1]), k = int(id3[2]);
                 size_t pos = (size_t(k) * size_t(bl.Bwidth_Y) + size_t(g)) * size_t(bl.Xmax) + size_t(i);
                 d_slo[pos] = arr[incomp_idx(i, bl.Bwidth_Y + g, k, bl.Xmax, bl.Ymax)];
                 d_shi[pos] = arr[incomp_idx(i, bl.Y_inner + g, k, bl.Xmax, bl.Ymax)];
             });
         }).wait();
    }
    else
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Xmax, bl.Ymax, bl.Bwidth_Z), [=](sycl::id<3> id3) {
                 int i = int(id3[0]), j = int(id3[1]), g = int(id3[2]);
                 size_t pos = (size_t(g) * size_t(bl.Ymax) + size_t(j)) * size_t(bl.Xmax) + size_t(i);
                 d_slo[pos] = arr[incomp_idx(i, j, bl.Bwidth_Z + g, bl.Xmax, bl.Ymax)];
                 d_shi[pos] = arr[incomp_idx(i, j, bl.Z_inner + g, bl.Xmax, bl.Ymax)];
             });
         }).wait();
    }

#ifdef AWARE_MPI
    int *s_lo = d_slo, *s_hi = d_shi, *r_lo = d_rlo, *r_hi = d_rhi;
#else
    q.memcpy(hb.h_send_lo, d_slo, elems * sizeof(int));
    q.memcpy(hb.h_send_hi, d_shi, elems * sizeof(int));
    q.wait();
    int *s_lo = hb.h_send_lo, *s_hi = hb.h_send_hi, *r_lo = hb.h_recv_lo, *r_hi = hb.h_recv_hi;
#endif

    int nbr_lo = tr->neighborsRank[2 * axis];
    int nbr_hi = tr->neighborsRank[2 * axis + 1];
    tr->communicator->sendrecv(s_lo, int(elems), mpiUtils::MpiComm::INT, nbr_lo, 300 + axis,
                               r_hi, int(elems), mpiUtils::MpiComm::INT, nbr_hi, 300 + axis);
    tr->communicator->sendrecv(s_hi, int(elems), mpiUtils::MpiComm::INT, nbr_hi, 400 + axis,
                               r_lo, int(elems), mpiUtils::MpiComm::INT, nbr_lo, 400 + axis);

#ifndef AWARE_MPI
    if (recv_lo)
        q.memcpy(d_rlo, hb.h_recv_lo, elems * sizeof(int));
    if (recv_hi)
        q.memcpy(d_rhi, hb.h_recv_hi, elems * sizeof(int));
    q.wait();
#endif

    if (axis == 0)
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.Bwidth_X, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
                 int g = int(id3[0]), j = int(id3[1]), k = int(id3[2]);
                 size_t pos = (size_t(k) * size_t(bl.Ymax) + size_t(j)) * size_t(bl.Bwidth_X) + size_t(g);
                 if (recv_lo)
                     arr[incomp_idx(g, j, k, bl.Xmax, bl.Ymax)] = d_rlo[pos];
                 if (recv_hi)
                     arr[incomp_idx(bl.Bwidth_X + bl.X_inner + g, j, k, bl.Xmax, bl.Ymax)] = d_rhi[pos];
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
                     arr[incomp_idx(i, g, k, bl.Xmax, bl.Ymax)] = d_rlo[pos];
                 if (recv_hi)
                     arr[incomp_idx(i, bl.Bwidth_Y + bl.Y_inner + g, k, bl.Xmax, bl.Ymax)] = d_rhi[pos];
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
                     arr[incomp_idx(i, j, g, bl.Xmax, bl.Ymax)] = d_rlo[pos];
                 if (recv_hi)
                     arr[incomp_idx(i, j, bl.Bwidth_Z + bl.Z_inner + g, bl.Xmax, bl.Ymax)] = d_rhi[pos];
             });
         }).wait();
    }
#else
    (void)q;
    (void)dir;
    (void)arr;
#endif
}

void MultiphaseSolver::BoundaryConditionInt(sycl::queue &q, int *arr)
{
    Block bl = bl_;
    if (bl.DimX)
    {
        ExchangeHaloIntAxis(q, XDIR, arr);
        const bool per = (Ss_.Boundarys[XMIN] == Periodic);
        const bool do_lo = (bl.mx == 1) || (bl.myMpiPos_x == 0 && !per);
        const bool do_hi = (bl.mx == 1) || (bl.myMpiPos_x == bl.mx - 1 && !per);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Bwidth_X, bl.Ymax, bl.Zmax), [=](sycl::id<3> id3) {
                     int g = int(id3[0]), j = int(id3[1]), k = int(id3[2]);
                     if (do_lo)
                     {
                         int i_gh = bl.Bwidth_X - 1 - g;
                         int i_src = per ? (i_gh + bl.X_inner) : (bl.Bwidth_X + g);
                         arr[incomp_idx(i_gh, j, k, bl.Xmax, bl.Ymax)] = arr[incomp_idx(i_src, j, k, bl.Xmax, bl.Ymax)];
                     }
                     if (do_hi)
                     {
                         int i_face = bl.Bwidth_X + bl.X_inner - 1;
                         int i_gh = bl.Bwidth_X + bl.X_inner + g;
                         int i_src = per ? (i_gh - bl.X_inner) : (i_face - g);
                         arr[incomp_idx(i_gh, j, k, bl.Xmax, bl.Ymax)] = arr[incomp_idx(i_src, j, k, bl.Xmax, bl.Ymax)];
                     }
                 });
             }).wait();
        }
    }
    if (bl.DimY)
    {
        ExchangeHaloIntAxis(q, YDIR, arr);
        const bool per = (Ss_.Boundarys[YMIN] == Periodic);
        const bool do_lo = (bl.my == 1) || (bl.myMpiPos_y == 0 && !per);
        const bool do_hi = (bl.my == 1) || (bl.myMpiPos_y == bl.my - 1 && !per);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Xmax, bl.Bwidth_Y, bl.Zmax), [=](sycl::id<3> id3) {
                     int i = int(id3[0]), g = int(id3[1]), k = int(id3[2]);
                     if (do_lo)
                     {
                         int j_gh = bl.Bwidth_Y - 1 - g;
                         int j_src = per ? (j_gh + bl.Y_inner) : (bl.Bwidth_Y + g);
                         arr[incomp_idx(i, j_gh, k, bl.Xmax, bl.Ymax)] = arr[incomp_idx(i, j_src, k, bl.Xmax, bl.Ymax)];
                     }
                     if (do_hi)
                     {
                         int j_face = bl.Bwidth_Y + bl.Y_inner - 1;
                         int j_gh = bl.Bwidth_Y + bl.Y_inner + g;
                         int j_src = per ? (j_gh - bl.Y_inner) : (j_face - g);
                         arr[incomp_idx(i, j_gh, k, bl.Xmax, bl.Ymax)] = arr[incomp_idx(i, j_src, k, bl.Xmax, bl.Ymax)];
                     }
                 });
             }).wait();
        }
    }
    if (bl.DimZ)
    {
        ExchangeHaloIntAxis(q, ZDIR, arr);
        const bool per = (Ss_.Boundarys[ZMIN] == Periodic);
        const bool do_lo = (bl.mz == 1) || (bl.myMpiPos_z == 0 && !per);
        const bool do_hi = (bl.mz == 1) || (bl.myMpiPos_z == bl.mz - 1 && !per);
        if (do_lo || do_hi)
        {
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<3>(bl.Xmax, bl.Ymax, bl.Bwidth_Z), [=](sycl::id<3> id3) {
                     int i = int(id3[0]), j = int(id3[1]), g = int(id3[2]);
                     if (do_lo)
                     {
                         int k_gh = bl.Bwidth_Z - 1 - g;
                         int k_src = per ? (k_gh + bl.Z_inner) : (bl.Bwidth_Z + g);
                         arr[incomp_idx(i, j, k_gh, bl.Xmax, bl.Ymax)] = arr[incomp_idx(i, j, k_src, bl.Xmax, bl.Ymax)];
                     }
                     if (do_hi)
                     {
                         int k_face = bl.Bwidth_Z + bl.Z_inner - 1;
                         int k_gh = bl.Bwidth_Z + bl.Z_inner + g;
                         int k_src = per ? (k_gh - bl.Z_inner) : (k_face - g);
                         arr[incomp_idx(i, j, k_gh, bl.Xmax, bl.Ymax)] = arr[incomp_idx(i, j, k_src, bl.Xmax, bl.Ymax)];
                     }
                 });
             }).wait();
        }
    }
}

void MultiphaseSolver::InitialCondition(sycl::queue &q, const ScalarBCHandler &bc_scalar,
                                        real_t *d_rho, real_t *d_miu,
                                        real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w)
{
    if (!Enabled())
        return;

    Block bl = bl_;
    MultiphaseMode mode = mp_.mode;
    MultiphaseInitCase init_case = mp_.init_case;
    int n_shapes = mp_.n_shapes;
    const MPShape *d_shapes = d_.d_shapes;
    real_t layer_pos = mp_.layer_pos;
    real_t layer_amp = mp_.layer_amp;
    real_t nb2 = nb2_;
    real_t *phi = d_.phi;
    int *chi = d_.chi;

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_rng = sycl::range<3>(mp_round_up(bl.Xmax, l_rng[0]),
                                mp_round_up(bl.Ymax, l_rng[1]),
                                mp_round_up(bl.Zmax, l_rng[2]));

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_rng, l_rng), [=](sycl::nd_item<3> idx) {
             MPInitKernel(int(idx.get_global_id(0)), int(idx.get_global_id(1)), int(idx.get_global_id(2)),
                          bl, mode, init_case, n_shapes, d_shapes, layer_pos, layer_amp, nb2, phi, chi);
         });
     }).wait();

    bc_scalar(q, d_.phi);
    BoundaryConditionInt(q, d_.chi);

    if (mp_.mode == MP_ICLS)
    {
        ICLSUpdateMaterials(q, bc_scalar, d_rho, d_miu, d_rho_u, d_rho_v, d_rho_w);
    }
    else
    {
        HRLSUpdateMaterials(q, true, bc_scalar, d_rho, d_miu, d_rho_u, d_rho_v, d_rho_w);
    }

    init_vol_n_ = vol_n_;
    if (rank_ == 0)
    {
        std::cout << "[MultiphaseSolver] Initial phase volume fractions:";
        for (int m = 0; m < mp_.nphase; ++m)
            std::cout << " V" << (m + 1) << "=" << std::fixed << std::setprecision(6) << init_vol_n_[m];
        std::cout << std::defaultfloat << std::endl;
    }
}

void MultiphaseSolver::SetAnalyticVelocity(sycl::queue &q, real_t time,
                                           real_t *d_u_cc, real_t *d_v_cc, real_t *d_w_cc)
{
    Block bl = bl_;
    bool is_3d = (mp_.init_case == MP_INIT_SERPENTINE_3D) && bl.DimZ;
    real_t period = mp_.serpentine_T;

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_rng = sycl::range<3>(mp_round_up(bl.Xmax, l_rng[0]),
                                mp_round_up(bl.Ymax, l_rng[1]),
                                mp_round_up(bl.Zmax, l_rng[2]));

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_rng, l_rng), [=](sycl::nd_item<3> idx) {
             MPSerpentineVelKernel(int(idx.get_global_id(0)), int(idx.get_global_id(1)), int(idx.get_global_id(2)),
                                   bl, time, period, is_3d, d_u_cc, d_v_cc, d_w_cc);
         });
     }).wait();
}

void MultiphaseSolver::ComputeFaceDensities(sycl::queue &q, const real_t *d_rho,
                                            real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w)
{
    Block bl = bl_;
    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             MPFaceDensityKernel(i, j, k, bl, d_rho, d_rho_u, d_rho_v, d_rho_w);
         });
     }).wait();
}

// =======================================================
//  Two-Phase ICLS Pipeline (WENO5 + SSP-RK3 + Newton Mass Correction)
// =======================================================
void MultiphaseSolver::ICLSAdvect(sycl::queue &q, real_t dt, const ScalarBCHandler &bc_scalar,
                                  const real_t *d_u_cc, const real_t *d_v_cc, const real_t *d_w_cc)
{
    Block bl = bl_;
    real_t nb2 = nb2_;
    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);

    auto run_stage = [&](const real_t *phi_in, real_t *phi_out, real_t c0, real_t c1) {
        real_t *rhs = d_.rhs;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                 int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
                 int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
                 int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
                 ICLSAdvectRHSKernel(i, j, k, bl, nb2, d_u_cc, d_v_cc, d_w_cc, phi_in, rhs);
             });
         }).wait();

        const real_t *phi0 = d_.phi;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
                 size_t id = idx[0];
                 real_t val = c0 * phi0[id] + c1 * (phi_in[id] + dt * rhs[id]);
                 phi_out[id] = sycl::fmax(-nb2, sycl::fmin(nb2, val));
             });
         }).wait();
        bc_scalar(q, phi_out);
    };

    // SSP-RK3
    run_stage(d_.phi, d_.phi_1, _DF(0.0), _DF(1.0));
    run_stage(d_.phi_1, d_.phi_2, _DF(0.75), _DF(0.25));
    run_stage(d_.phi_2, d_.phi_3, _DF(1.0) / _DF(3.0), _DF(2.0) / _DF(3.0));

    q.memcpy(d_.phi, d_.phi_3, ntot * sizeof(real_t)).wait();
}

void MultiphaseSolver::ICLSReinit(sycl::queue &q, const ScalarBCHandler &bc_scalar)
{
    Block bl = bl_;
    real_t nb2 = nb2_;
    real_t h_ref = h_ref_;
    real_t dtau = _DF(0.5) * h_ref_;
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));

    // Smoothed sign function sgn(phi_0)
    real_t *phi0 = d_.phi, *sgn = d_.sgn;
    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
             real_t p = phi0[idx[0]];
             if (p < -h_ref)
                 sgn[idx[0]] = -_DF(1.0);
             else if (p > h_ref)
                 sgn[idx[0]] = _DF(1.0);
             else
                 sgn[idx[0]] = p / sycl::sqrt(p * p + h_ref * h_ref);
         });
     }).wait();

    auto run_reinit_stage = [&](const real_t *pin, real_t *pout, real_t c0, real_t c1) {
        real_t *rhs = d_.rhs;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                 int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
                 int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
                 int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
                 ICLSReinitRHSKernel(i, j, k, bl, nb2, sgn, pin, rhs);
             });
         }).wait();

        const real_t *pbase = d_.phi;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
                 size_t id = idx[0];
                 real_t val = c0 * pbase[id] + c1 * (pin[id] + dtau * rhs[id]);
                 pout[id] = sycl::fmax(-nb2, sycl::fmin(nb2, val));
             });
         }).wait();
        bc_scalar(q, pout);
    };

    for (int it = 0; it < mp_.reinit_iter_max; ++it)
    {
        run_reinit_stage(d_.phi, d_.phi_1, _DF(0.0), _DF(1.0));
        run_reinit_stage(d_.phi_1, d_.phi_2, _DF(0.75), _DF(0.25));
        run_reinit_stage(d_.phi_2, d_.phi_3, _DF(1.0) / _DF(3.0), _DF(2.0) / _DF(3.0));
        q.memcpy(d_.phi, d_.phi_3, ntot * sizeof(real_t)).wait();
    }
}

void MultiphaseSolver::ICLSConservativeCorrection(sycl::queue &q, int /*istep*/, const ScalarBCHandler &bc_scalar)
{
    Block bl = bl_;
    real_t eps_h = eps_h_;
    real_t nb2 = nb2_;
    const double n_global = double(bl.mx * bl.X_inner) * double(bl.my * bl.Y_inner) * double(bl.mz * bl.Z_inner);
    const double v2_init = init_vol_n_[1];
    if (v2_init <= 1.0e-14)
        return;

    auto eval_v2_and_len = [&](double &v2, double &len_tot) {
        real_t *phi = d_.phi;
        s_red_[0] = _DF(0.0);
        s_red_[1] = _DF(0.0);
        auto r_h = sycl_reduction_plus(s_red_[0]);
        auto r_d = sycl_reduction_plus(s_red_[1]);
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner), r_h, r_d,
                            [=](sycl::id<3> id3, auto &sh, auto &sd) {
                                int i = int(id3[0]) + bl.Bwidth_X;
                                int j = int(id3[1]) + bl.Bwidth_Y;
                                int k = int(id3[2]) + bl.Bwidth_Z;
                                real_t p = phi[incomp_idx(i, j, k, bl.Xmax, bl.Ymax)];
                                sh += mp_H_smooth(p, eps_h);
                                sd += mp_D_smooth(p, eps_h);
                            });
         }).wait();

        double h_sum = double(s_red_[0]), d_sum = double(s_red_[1]);
#ifdef USE_MPI
        double gh = 0.0, gd = 0.0;
        Ss_.mpiTrans->communicator->allReduce(&h_sum, &gh, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
        Ss_.mpiTrans->communicator->allReduce(&d_sum, &gd, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
        h_sum = gh;
        d_sum = gd;
#endif
        v2 = 1.0 - h_sum / n_global;
        len_tot = d_sum / n_global;
    };

    double v2 = 0.0, len_tot = 0.0;
    eval_v2_and_len(v2, len_tot);
    double rel_err = (v2 - v2_init) / v2_init;
    if (std::fabs(rel_err) <= 1.0e-12)
        return;

    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);
    for (int it = 0; it < 20 && std::fabs(rel_err) > 1.0e-13; ++it)
    {
        if (len_tot < 1.0e-15)
            break;
        real_t dphi = real_t((v2 - v2_init) / len_tot);
        real_t *phi = d_.phi;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
                 real_t p = phi[idx[0]] + dphi;
                 phi[idx[0]] = sycl::fmax(-nb2, sycl::fmin(nb2, p));
             });
         }).wait();
        eval_v2_and_len(v2, len_tot);
        rel_err = (v2 - v2_init) / v2_init;
    }
    bc_scalar(q, d_.phi);
}

void MultiphaseSolver::ICLSUpdateMaterials(sycl::queue &q, const ScalarBCHandler &bc_scalar,
                                           real_t *d_rho, real_t *d_miu,
                                           real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w)
{
    Block bl = bl_;
    real_t eps_h = eps_h_;
    real_t r1 = mp_.rho_phase[0], r2 = mp_.rho_phase[1];
    real_t m1 = mp_.miu_phase[0], m2 = mp_.miu_phase[1];
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);

    const real_t *phi = d_.phi;
    real_t *heav = d_.heav;
    int *chi = d_.chi;

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
             size_t id = idx[0];
             real_t p = phi[id];
             real_t hv = mp_H_smooth(p, eps_h);
             heav[id] = hv;
             d_rho[id] = r1 * hv + r2 * (_DF(1.0) - hv);
             d_miu[id] = m1 * hv + m2 * (_DF(1.0) - hv);
             chi[id] = (p >= _DF(0.0)) ? 1 : 2;
         });
     }).wait();

    bc_scalar(q, d_rho);
    bc_scalar(q, d_miu);
    bc_scalar(q, d_.heav);
    ComputeFaceDensities(q, d_rho, d_rho_u, d_rho_v, d_rho_w);

    // Compute phase volumes
    s_red_[0] = _DF(0.0);
    auto r_h = sycl_reduction_plus(s_red_[0]);
    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner), r_h,
                        [=](sycl::id<3> id3, auto &sh) {
                            int i = int(id3[0]) + bl.Bwidth_X;
                            int j = int(id3[1]) + bl.Bwidth_Y;
                            int k = int(id3[2]) + bl.Bwidth_Z;
                            sh += heav[incomp_idx(i, j, k, bl.Xmax, bl.Ymax)];
                        });
     }).wait();

    double h_sum = double(s_red_[0]);
#ifdef USE_MPI
    double gh = 0.0;
    Ss_.mpiTrans->communicator->allReduce(&h_sum, &gh, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
    h_sum = gh;
#endif
    const double n_global = double(bl.mx * bl.X_inner) * double(bl.my * bl.Y_inner) * double(bl.mz * bl.Z_inner);
    vol_n_[0] = h_sum / n_global;
    vol_n_[1] = 1.0 - vol_n_[0];
    rho_avr_ = real_t(double(r1) * vol_n_[0] + double(r2) * vol_n_[1]);
}

// =======================================================
//  N-Phase HRLS Pipeline (WENO5 + SSP-RK3 + Distance-Preserving Newton)
// =======================================================
void MultiphaseSolver::HRLSAdvect(sycl::queue &q, real_t dt, const ScalarBCHandler &bc_scalar,
                                  const real_t *d_u_cc, const real_t *d_v_cc, const real_t *d_w_cc)
{
    Block bl = bl_;
    real_t nb2 = nb2_, h_ref = h_ref_;
    bool wet = mp_.wetted_dispersed;
    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);

    auto run_stage = [&](const real_t *phi_s, const int *chi_s,
                         real_t *phi_out, int *chi_out,
                         real_t c0, real_t c1, bool is_s1) {
        const real_t *phi0 = d_.phi;
        const int *chi0 = d_.chi;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                 int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
                 int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
                 int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
                 HRLSAdvectStageKernel(i, j, k, bl, dt, c0, c1, nb2, h_ref, wet, is_s1,
                                       d_u_cc, d_v_cc, d_w_cc,
                                       phi0, chi0, phi_s, chi_s,
                                       phi_out, chi_out);
             });
         }).wait();
        bc_scalar(q, phi_out);
        BoundaryConditionInt(q, chi_out);
    };

    run_stage(d_.phi, d_.chi, d_.phi_1, d_.chi_1, _DF(0.0), _DF(1.0), true);
    run_stage(d_.phi_1, d_.chi_1, d_.phi_2, d_.chi_2, _DF(0.75), _DF(0.25), false);
    run_stage(d_.phi_2, d_.chi_2, d_.phi_3, d_.chi_3, _DF(1.0) / _DF(3.0), _DF(2.0) / _DF(3.0), false);

    q.memcpy(d_.phi, d_.phi_3, ntot * sizeof(real_t));
    q.memcpy(d_.chi, d_.chi_3, ntot * sizeof(int));
    q.wait();
}

void MultiphaseSolver::HRLSReinit(sycl::queue &q, const ScalarBCHandler &bc_scalar)
{
    Block bl = bl_;
    real_t nb2 = nb2_, h_ref = h_ref_;
    real_t dtau = _DF(0.5) * h_ref_;
    bool wet = mp_.wetted_dispersed;
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));

    real_t *phi0 = d_.phi, *sgn = d_.sgn;
    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
             real_t p = phi0[idx[0]];
             sgn[idx[0]] = (p > h_ref) ? _DF(1.0) : (p / sycl::sqrt(p * p + h_ref * h_ref));
         });
     }).wait();

    auto run_reinit_stage = [&](const real_t *pin, real_t *pout, real_t c0, real_t c1) {
        real_t *rhs = d_.rhs;
        const int *chi = d_.chi;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                 int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
                 int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
                 int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
                 HRLSReinitRHSKernel(i, j, k, bl, nb2, h_ref, wet, sgn, pin, chi, rhs);
             });
         }).wait();

        const real_t *pbase = d_.phi;
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
                 size_t id = idx[0];
                 real_t val = c0 * pbase[id] + c1 * (pin[id] + dtau * rhs[id]);
                 pout[id] = sycl::fmin(sycl::fmax(val, _DF(0.0)), nb2);
             });
         }).wait();
        bc_scalar(q, pout);
    };

    for (int it = 0; it < mp_.reinit_iter_max; ++it)
    {
        run_reinit_stage(d_.phi, d_.phi_1, _DF(0.0), _DF(1.0));
        run_reinit_stage(d_.phi_1, d_.phi_2, _DF(0.75), _DF(0.25));
        run_reinit_stage(d_.phi_2, d_.phi_3, _DF(1.0) / _DF(3.0), _DF(2.0) / _DF(3.0));
        q.memcpy(d_.phi, d_.phi_3, ntot * sizeof(real_t)).wait();
    }
}

void MultiphaseSolver::HRLSBuildNbPhases(sycl::queue &q)
{
    Block bl = bl_;
    real_t nb2 = nb2_;
    bool wet = mp_.wetted_dispersed;
    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);

    const real_t *phi = d_.phi;
    const int *chi = d_.chi;
    int *chi_nb = d_.chi_nb;
    int *chi_nb_tmp = d_.chi_nb_tmp;

    q.memset(chi_nb, 0, ntot * sizeof(int)).wait();

    // Pass 0: cut cells
    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             HRLSBuildNbPass0Kernel(i, j, k, bl, nb2, wet, phi, chi, chi_nb);
         });
     }).wait();
    BoundaryConditionInt(q, chi_nb);

    // Passes 1..8: outward propagation across narrow band
    for (int pass = 0; pass < 8; ++pass)
    {
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                 int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
                 int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
                 int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
                 HRLSBuildNbPropKernel(i, j, k, bl, nb2, phi, chi, chi_nb, chi_nb_tmp);
             });
         }).wait();
        q.memcpy(chi_nb, chi_nb_tmp, ntot * sizeof(int)).wait();
        BoundaryConditionInt(q, chi_nb);
    }
}

void MultiphaseSolver::HRLSConservativeCorrection(sycl::queue &q, int /*istep*/, const ScalarBCHandler &bc_scalar)
{
    const int np = mp_.nphase;
    const int nm1 = np - 1;
    if (nm1 <= 0)
        return;

    HRLSBuildNbPhases(q);

    Block bl = bl_;
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);
    q.memcpy(h_phi_.data(), d_.phi, ntot * sizeof(real_t));
    q.memcpy(h_chi_.data(), d_.chi, ntot * sizeof(int));
    q.memcpy(h_chi_nb_.data(), d_.chi_nb, ntot * sizeof(int));
    q.wait();

    const double eps_h = double(eps_h_);
    const double n_global = double(bl.mx * bl.X_inner) * double(bl.my * bl.Y_inner) * double(bl.mz * bl.Z_inner);
    const bool diag_mode = mp_.wetted_dispersed;

    auto eval_vol_jac = [&](const std::vector<double> &eps_v,
                            std::vector<double> &vol_out,
                            std::vector<double> &jdiag_out,
                            std::vector<double> &jac_out,
                            bool compute_jac) {
        std::vector<double> vloc(np, 0.0), jdloc(np, 0.0);
        std::vector<double> jloc(compute_jac && !diag_mode ? size_t(np * np) : 1, 0.0);

        for (int k = bl.Bwidth_Z; k < bl.Bwidth_Z + bl.Z_inner; ++k)
        {
            for (int j = bl.Bwidth_Y; j < bl.Bwidth_Y + bl.Y_inner; ++j)
            {
                for (int i = bl.Bwidth_X; i < bl.Bwidth_X + bl.X_inner; ++i)
                {
                    int id = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
                    int m1 = h_chi_[id] - 1;
                    int m2 = h_chi_nb_[id] - 1;
                    if (m1 < 0 || m1 >= np)
                        continue;
                    if (m2 < 0 || m2 >= np || m2 == m1)
                    {
                        vloc[m1] += 1.0;
                        continue;
                    }
                    double phi_s = double(h_phi_[id]) + 0.5 * (eps_v[m1] - eps_v[m2]);
                    double h1 = 0.0;
                    if (phi_s < -eps_h)
                        h1 = 0.0;
                    else if (phi_s > eps_h)
                        h1 = 1.0;
                    else
                        h1 = 0.5 * (1.0 + phi_s / eps_h + std::sin(double(pi) * phi_s / eps_h) / double(pi));
                    vloc[m1] += h1;
                    vloc[m2] += (1.0 - h1);

                    if (compute_jac && std::fabs(phi_s) <= eps_h)
                    {
                        double dhdn = 0.25 * (1.0 + std::cos(double(pi) * phi_s / eps_h)) / eps_h;
                        jdloc[m1] += dhdn;
                        jdloc[m2] += dhdn;
                        if (!diag_mode)
                        {
                            jloc[m1 * np + m1] += dhdn;
                            jloc[m1 * np + m2] -= dhdn;
                            jloc[m2 * np + m1] -= dhdn;
                            jloc[m2 * np + m2] += dhdn;
                        }
                    }
                }
            }
        }

        for (int m = 0; m < np; ++m)
        {
            vloc[m] /= n_global;
            jdloc[m] /= n_global;
        }
        vol_out.resize(np);
        jdiag_out.resize(np);
#ifdef USE_MPI
        Ss_.mpiTrans->communicator->allReduce(vloc.data(), vol_out.data(), np, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
        if (compute_jac)
        {
            Ss_.mpiTrans->communicator->allReduce(jdloc.data(), jdiag_out.data(), np, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
            if (!diag_mode)
            {
                for (double &x : jloc)
                    x /= n_global;
                jac_out.resize(size_t(np * np));
                Ss_.mpiTrans->communicator->allReduce(jloc.data(), jac_out.data(), np * np, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
            }
        }
#else
        vol_out = vloc;
        jdiag_out = jdloc;
        if (compute_jac && !diag_mode)
        {
            for (double &x : jloc)
                x /= n_global;
            jac_out = jloc;
        }
#endif
    };

    auto max_rel_err = [&](const std::vector<double> &v) -> double {
        double e = 0.0;
        for (int m = 0; m < np; ++m)
            if (init_vol_n_[m] > 1.0e-14)
                e = std::max(e, std::fabs(v[m] - init_vol_n_[m]) / init_vol_n_[m]);
        return e;
    };

    std::vector<double> eps_vec(np, 0.0), vol_cur(np, 0.0), jdiag(np, 0.0), jac_full;
    eval_vol_jac(eps_vec, vol_cur, jdiag, jac_full, false);
    double max_err = max_rel_err(vol_cur);
    if (max_err <= 1.0e-12)
        return;

    std::vector<double> A_mat(size_t(nm1 * nm1), 0.0), b_rhs(nm1, 0.0);
    for (int iter = 0; iter < 20; ++iter)
    {
        eval_vol_jac(eps_vec, vol_cur, jdiag, jac_full, true);
        max_err = max_rel_err(vol_cur);
        if (max_err <= 1.0e-13)
            break;

        if (diag_mode)
        {
            for (int m = 0; m < nm1; ++m)
            {
                if (jdiag[m + 1] > 1.0e-14 && init_vol_n_[m + 1] > 1.0e-14)
                    b_rhs[m] = -(vol_cur[m + 1] - init_vol_n_[m + 1]) / jdiag[m + 1];
                else
                    b_rhs[m] = 0.0;
            }
        }
        else
        {
            for (int r = 0; r < nm1; ++r)
            {
                b_rhs[r] = -(vol_cur[r + 1] - init_vol_n_[r + 1]);
                for (int c = 0; c < nm1; ++c)
                    A_mat[r * nm1 + c] = jac_full[(r + 1) * np + (c + 1)];
            }
            for (int m = 0; m < nm1; ++m)
            {
                if (std::fabs(A_mat[m * nm1 + m]) < 1.0e-14 || init_vol_n_[m + 1] <= 1.0e-14)
                {
                    for (int k = 0; k < nm1; ++k)
                    {
                        A_mat[m * nm1 + k] = 0.0;
                        A_mat[k * nm1 + m] = 0.0;
                    }
                    A_mat[m * nm1 + m] = 1.0;
                    b_rhs[m] = 0.0;
                }
            }
            if (!solve_dense_linear(nm1, A_mat, b_rhs))
                break;
        }

        // Damped Newton backtracking
        double step_scale = 1.0;
        for (int bt = 0; bt < 6; ++bt)
        {
            std::vector<double> eps_try = eps_vec;
            for (int m = 0; m < nm1; ++m)
                eps_try[m + 1] += step_scale * b_rhs[m];
            std::vector<double> vol_try, jd_tmp, jf_tmp;
            eval_vol_jac(eps_try, vol_try, jd_tmp, jf_tmp, false);
            double err_try = max_rel_err(vol_try);
            if (err_try < max_err || err_try <= 1.0e-13 || bt == 5)
            {
                eps_vec = eps_try;
                vol_cur = vol_try;
                max_err = err_try;
                break;
            }
            step_scale *= 0.5;
        }
        if (max_err <= 1.0e-13)
            break;
    }

    // Commit distance-preserving pairwise shifts on GPU
    std::vector<real_t> h_eps(kMaxMPPhases, _DF(0.0));
    for (int m = 0; m < np; ++m)
        h_eps[m] = real_t(eps_vec[m]);
    q.memcpy(d_.d_eps, h_eps.data(), kMaxMPPhases * sizeof(real_t)).wait();

    real_t nb2 = nb2_;
    real_t *phi = d_.phi;
    int *chi = d_.chi;
    int *chi_nb = d_.chi_nb;
    const real_t *d_eps = d_.d_eps;

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             if (i >= bl.X_inner + bl.Bwidth_X || j >= bl.Y_inner + bl.Bwidth_Y || k >= bl.Z_inner + bl.Bwidth_Z)
                 return;
             int id = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
             int m1 = chi[id], m2 = chi_nb[id];
             if (m2 <= 0 || m2 == m1)
                 return;
             real_t phi_s = phi[id] + _DF(0.5) * (d_eps[m1 - 1] - d_eps[m2 - 1]);
             if (phi_s >= _DF(0.0))
             {
                 phi[id] = sycl::fmin(phi_s, nb2);
             }
             else
             {
                 chi[id] = m2;
                 chi_nb[id] = m1;
                 phi[id] = sycl::fmin(-phi_s, nb2);
             }
         });
     }).wait();

    bc_scalar(q, d_.phi);
    BoundaryConditionInt(q, d_.chi);
    BoundaryConditionInt(q, d_.chi_nb);
}

void MultiphaseSolver::HRLSUpdateMaterials(sycl::queue &q, bool rebuild_nb, const ScalarBCHandler &bc_scalar,
                                           real_t *d_rho, real_t *d_miu,
                                           real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w)
{
    if (rebuild_nb)
        HRLSBuildNbPhases(q);

    Block bl = bl_;
    int nphase = mp_.nphase;
    const real_t *d_rho_p = d_.d_rho_phase;
    const real_t *d_miu_p = d_.d_miu_phase;
    real_t eps_h = eps_h_;
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);

    const real_t *phi = d_.phi;
    const int *chi = d_.chi;
    const int *chi_nb = d_.chi_nb;
    int *alpha_id = d_.alpha_id;
    real_t *alpha_val = d_.alpha_val;

    // 1. Build O(1)-slot sparse volume fractions & cell-center rho, miu on GPU
    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
             int id = int(idx[0]);
             int m1 = chi[id], m2 = chi_nb[id];
             if (m1 < 1 || m1 > nphase)
                 m1 = 1;
             if (m2 <= 0 || m2 == m1 || m2 > nphase)
             {
                 mp_alpha_set1(alpha_id, alpha_val, ntot, id, m1);
                 d_rho[id] = d_rho_p[m1 - 1];
                 d_miu[id] = d_miu_p[m1 - 1];
             }
             else
             {
                 real_t h1 = mp_H_smooth(phi[id], eps_h);
                 real_t h2 = _DF(1.0) - h1;
                 mp_alpha_set2(alpha_id, alpha_val, ntot, id, m1, h1, m2, h2);
                 d_rho[id] = d_rho_p[m1 - 1] * h1 + d_rho_p[m2 - 1] * h2;
                 d_miu[id] = d_miu_p[m1 - 1] * h1 + d_miu_p[m2 - 1] * h2;
             }
         });
     }).wait();

    bc_scalar(q, d_rho);
    bc_scalar(q, d_miu);
    for (int s = 0; s < 2; ++s)
    {
        BoundaryConditionInt(q, d_.alpha_id + size_t(s) * ntot);
        bc_scalar(q, d_.alpha_val + size_t(s) * ntot);
    }

    ComputeFaceDensities(q, d_rho, d_rho_u, d_rho_v, d_rho_w);

    // 2. Compute per-phase global volume fractions
    const double n_global = double(bl.mx * bl.X_inner) * double(bl.my * bl.Y_inner) * double(bl.mz * bl.Z_inner);
    std::vector<double> vloc(mp_.nphase, 0.0);
    for (int m = 1; m <= mp_.nphase; ++m)
    {
        s_red_[0] = _DF(0.0);
        auto r_v = sycl_reduction_plus(s_red_[0]);
        q.submit([&](sycl::handler &h) {
             h.parallel_for(sycl::range<3>(bl.X_inner, bl.Y_inner, bl.Z_inner), r_v,
                            [=](sycl::id<3> id3, auto &sv) {
                                int i = int(id3[0]) + bl.Bwidth_X;
                                int j = int(id3[1]) + bl.Bwidth_Y;
                                int k = int(id3[2]) + bl.Bwidth_Z;
                                int id = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
                                sv += mp_alpha_get(alpha_id, alpha_val, ntot, id, m);
                            });
         }).wait();
        vloc[m - 1] = double(s_red_[0]) / n_global;
    }

#ifdef USE_MPI
    Ss_.mpiTrans->communicator->allReduce(vloc.data(), vol_n_.data(), mp_.nphase, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
#else
    vol_n_ = vloc;
#endif
    double rav = 0.0;
    for (int m = 0; m < mp_.nphase; ++m)
        rav += double(mp_.rho_phase[m]) * vol_n_[m];
    rho_avr_ = real_t(rav);
}

// =======================================================
//  Main Multiphase Step & Surface Tension Coupling
// =======================================================
void MultiphaseSolver::StepLevelSet(sycl::queue &q, int istep, real_t dt, real_t /*time*/,
                                    const ScalarBCHandler &bc_scalar,
                                    const real_t *d_u_cc, const real_t *d_v_cc, const real_t *d_w_cc,
                                    real_t *d_rho, real_t *d_miu,
                                    real_t *d_rho_u, real_t *d_rho_v, real_t *d_rho_w)
{
    if (!Enabled())
        return;

    auto t0 = std::chrono::high_resolution_clock::now();

    if (mp_.mode == MP_ICLS)
    {
        ICLSAdvect(q, dt, bc_scalar, d_u_cc, d_v_cc, d_w_cc);
        if (mp_.re_initialization && (istep % mp_.reinit_step == 0))
            ICLSReinit(q, bc_scalar);
        if (mp_.conservative_ls && (istep % mp_.inflate_step == 0))
            ICLSConservativeCorrection(q, istep, bc_scalar);
        ICLSUpdateMaterials(q, bc_scalar, d_rho, d_miu, d_rho_u, d_rho_v, d_rho_w);
    }
    else
    {
        HRLSAdvect(q, dt, bc_scalar, d_u_cc, d_v_cc, d_w_cc);
        if (mp_.re_initialization && (istep % mp_.reinit_step == 0))
            HRLSReinit(q, bc_scalar);
        if (mp_.conservative_ls && (istep % mp_.inflate_step == 0))
        {
            HRLSConservativeCorrection(q, istep, bc_scalar);
            HRLSUpdateMaterials(q, false, bc_scalar, d_rho, d_miu, d_rho_u, d_rho_v, d_rho_w);
        }
        else
        {
            HRLSUpdateMaterials(q, true, bc_scalar, d_rho, d_miu, d_rho_u, d_rho_v, d_rho_w);
        }
    }

    t_ls_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    n_ls_steps_++;
}

void MultiphaseSolver::ComputeSurfaceTension(sycl::queue &q, const ScalarBCHandler &bc_scalar,
                                             const real_t *d_rho_u, const real_t *d_rho_v, const real_t *d_rho_w,
                                             real_t *d_surfx, real_t *d_surfy, real_t *d_surfz)
{
    if (!Enabled() || mp_.st_method == ST_NONE)
        return;

    auto t0 = std::chrono::high_resolution_clock::now();
    Block bl = bl_;
    const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);

    q.memset(d_surfx, 0, ntot * sizeof(real_t));
    q.memset(d_surfy, 0, ntot * sizeof(real_t));
    q.memset(d_surfz, 0, ntot * sizeof(real_t));
    q.wait();

    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));
    const real_t max_kappa = _DF(1.0) / h_ref_;

    if (mp_.mode == MP_ICLS)
    {
        real_t inv_we = mp_.invWe_pair[0 * kMaxMPPhases + 1];
        if (inv_we <= _DF(1.0e-14))
            return;

        if (mp_.st_method == ST_CSF)
        {
            const real_t *phi = d_.phi;
            const real_t *heav = d_.heav;
            real_t *nx_c = d_.nx_c, *ny_c = d_.ny_c, *nz_c = d_.nz_c, *curv = d_.curv;

            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                     MPUnitNormalKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                        int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                        int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                        bl, phi, nx_c, ny_c, nz_c);
                 });
             }).wait();
            bc_scalar(q, nx_c);
            bc_scalar(q, ny_c);
            bc_scalar(q, nz_c);

            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                     MPCurvatureKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                       int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                       int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                       bl, max_kappa, nx_c, ny_c, nz_c, curv);
                 });
             }).wait();
            bc_scalar(q, curv);

            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                     MPCSFAccumKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                      int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                      int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                      bl, inv_we, heav, curv,
                                      d_rho_u, d_rho_v, d_rho_w,
                                      d_surfx, d_surfy, d_surfz);
                 });
             }).wait();
        }
        else // ST_CSS for 2-phase ICLS
        {
            const real_t *heav = d_.heav;
            real_t *Txx = d_.Txx, *Tyy = d_.Tyy, *Tzz = d_.Tzz;
            real_t *Txy = d_.Txy, *Txz = d_.Txz, *Tyz = d_.Tyz;

            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                     MPCSSTensorKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                       int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                       int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                       bl, inv_we, heav, Txx, Tyy, Tzz, Txy, Txz, Tyz);
                 });
             }).wait();
            bc_scalar(q, Txx); bc_scalar(q, Tyy); bc_scalar(q, Tzz);
            bc_scalar(q, Txy); bc_scalar(q, Txz); bc_scalar(q, Tyz);

            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                     MPCSSAccumKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                      int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                      int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                      bl, Txx, Tyy, Tzz, Txy, Txz, Tyz,
                                      d_rho_u, d_rho_v, d_rho_w,
                                      d_surfx, d_surfy, d_surfz);
                 });
             }).wait();
        }
    }
    else // MP_HRLS: loop over phases m = 1..nphase using decomposed gamma_m
    {
        const int *alpha_id = d_.alpha_id;
        const real_t *alpha_val = d_.alpha_val;
        real_t *a_ph = d_.heav;

        for (int m = 1; m <= mp_.nphase; ++m)
        {
            real_t gam = mp_.gamma_m[m - 1];
            if (std::fabs(double(gam)) < 1.0e-14)
                continue;

            // Unpack phase m volume fraction into scratch a_ph
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
                     int id = int(idx[0]);
                     a_ph[id] = mp_alpha_get(alpha_id, alpha_val, ntot, id, m);
                 });
             }).wait();

            if (mp_.st_method == ST_CSF)
            {
                real_t *nx_c = d_.nx_c, *ny_c = d_.ny_c, *nz_c = d_.nz_c, *curv = d_.curv;
                q.submit([&](sycl::handler &h) {
                     h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                         MPUnitNormalKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                            int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                            int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                            bl, a_ph, nx_c, ny_c, nz_c);
                     });
                 }).wait();
                bc_scalar(q, nx_c); bc_scalar(q, ny_c); bc_scalar(q, nz_c);

                q.submit([&](sycl::handler &h) {
                     h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                         MPCurvatureKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                           int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                           int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                           bl, max_kappa, nx_c, ny_c, nz_c, curv);
                     });
                 }).wait();
                bc_scalar(q, curv);

                q.submit([&](sycl::handler &h) {
                     h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                         MPCSFAccumKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                          int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                          int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                          bl, gam, a_ph, curv,
                                          d_rho_u, d_rho_v, d_rho_w,
                                          d_surfx, d_surfy, d_surfz);
                     });
                 }).wait();
            }
            else // ST_CSS (exact Neumann triple-junction balance)
            {
                real_t *Txx = d_.Txx, *Tyy = d_.Tyy, *Tzz = d_.Tzz;
                real_t *Txy = d_.Txy, *Txz = d_.Txz, *Tyz = d_.Tyz;

                q.submit([&](sycl::handler &h) {
                     h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                         MPCSSTensorKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                           int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                           int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                           bl, gam, a_ph, Txx, Tyy, Tzz, Txy, Txz, Tyz);
                     });
                 }).wait();
                bc_scalar(q, Txx); bc_scalar(q, Tyy); bc_scalar(q, Tzz);
                bc_scalar(q, Txy); bc_scalar(q, Txz); bc_scalar(q, Tyz);

                q.submit([&](sycl::handler &h) {
                     h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
                         MPCSSAccumKernel(int(idx.get_global_id(0)) + bl.Bwidth_X,
                                          int(idx.get_global_id(1)) + bl.Bwidth_Y,
                                          int(idx.get_global_id(2)) + bl.Bwidth_Z,
                                          bl, Txx, Tyy, Tzz, Txy, Txz, Tyz,
                                          d_rho_u, d_rho_v, d_rho_w,
                                          d_surfx, d_surfy, d_surfz);
                     });
                 }).wait();
            }
        }
    }

    t_st_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
}

void MultiphaseSolver::AddSurfaceTensionAB2(sycl::queue &q, real_t dt, real_t ab1, real_t ab2_c,
                                            const real_t *d_surfx, const real_t *d_surfy, const real_t *d_surfz,
                                            real_t *d_u2, real_t *d_v2, real_t *d_w2)
{
    if (!Enabled() || mp_.st_method == ST_NONE)
        return;

    Block bl = bl_;
    real_t *sx_old = d_.surfx_old, *sy_old = d_.surfy_old, *sz_old = d_.surfz_old;
    auto l_rng = sycl::range<3>(bl.dim_block_x, bl.dim_block_y, bl.dim_block_z);
    auto g_inner = sycl::range<3>(mp_round_up(bl.X_inner, l_rng[0]),
                                  mp_round_up(bl.Y_inner, l_rng[1]),
                                  mp_round_up(bl.Z_inner, l_rng[2]));

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::nd_range<3>(g_inner, l_rng), [=](sycl::nd_item<3> idx) {
             int i = int(idx.get_global_id(0)) + bl.Bwidth_X;
             int j = int(idx.get_global_id(1)) + bl.Bwidth_Y;
             int k = int(idx.get_global_id(2)) + bl.Bwidth_Z;
             MPAddSurfAB2Kernel(i, j, k, bl, dt, ab1, ab2_c,
                                d_surfx, d_surfy, d_surfz,
                                sx_old, sy_old, sz_old,
                                d_u2, d_v2, d_w2);
         });
     }).wait();
}

void MultiphaseSolver::SyncToFlowData(sycl::queue &q, FlowData &d_fstate)
{
    if (!Enabled())
        return;

    const size_t ntot = size_t(bl_.Xmax) * size_t(bl_.Ymax) * size_t(bl_.Zmax);
    if (d_fstate.phi)
        q.memcpy(d_fstate.phi, d_.phi, ntot * sizeof(real_t));
    if (d_fstate.chi)
    {
        const int *chi = d_.chi;
        real_t *out_chi = d_fstate.chi;
        q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::range<1>(ntot), [=](sycl::id<1> idx) {
                out_chi[idx[0]] = real_t(chi[idx[0]]);
            });
        });
    }
    q.wait();
}

void MultiphaseSolver::CheckDiagnostics(sycl::queue &q, int istep, real_t time, const real_t *d_p)
{
    if (!Enabled())
        return;

    double max_mass_err = 0.0;
    for (int m = 0; m < mp_.nphase; ++m)
        if (init_vol_n_[m] > 1.0e-14)
            max_mass_err = std::max(max_mass_err, std::fabs(vol_n_[m] / init_vol_n_[m] - 1.0));

    // Optional Laplace pressure jump diagnostic for static droplet (phase 2 inside, phase 1 outside)
    double dp_laplace = 0.0, dp_exact = 0.0;
    if (mp_.check_laplace && d_p && mp_.n_shapes > 0)
    {
        Block bl = bl_;
        const size_t ntot = size_t(bl.Xmax) * size_t(bl.Ymax) * size_t(bl.Zmax);
        std::vector<real_t> hp(ntot), hphi(ntot);
        std::vector<int> hchi(ntot);
        q.memcpy(hp.data(), d_p, ntot * sizeof(real_t));
        q.memcpy(hphi.data(), d_.phi, ntot * sizeof(real_t));
        q.memcpy(hchi.data(), d_.chi, ntot * sizeof(int));
        q.wait();

        double pin_s = 0.0, pout_s = 0.0;
        long long nin = 0, nout = 0;
        const double cut = 2.5 * double(h_ref_);
        for (int k = bl.Bwidth_Z; k < bl.Bwidth_Z + bl.Z_inner; ++k)
            for (int j = bl.Bwidth_Y; j < bl.Bwidth_Y + bl.Y_inner; ++j)
                for (int i = bl.Bwidth_X; i < bl.Bwidth_X + bl.X_inner; ++i)
                {
                    int id = incomp_idx(i, j, k, bl.Xmax, bl.Ymax);
                    if (std::fabs(double(hphi[id])) > cut)
                    {
                        if (hchi[id] == 2)
                        {
                            pin_s += double(hp[id]);
                            nin++;
                        }
                        else if (hchi[id] == 1)
                        {
                            pout_s += double(hp[id]);
                            nout++;
                        }
                    }
                }
#ifdef USE_MPI
        double g_pin = 0.0, g_pout = 0.0;
        double d_nin = double(nin), d_nout = double(nout), g_nin = 0.0, g_nout = 0.0;
        Ss_.mpiTrans->communicator->allReduce(&pin_s, &g_pin, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
        Ss_.mpiTrans->communicator->allReduce(&pout_s, &g_pout, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
        Ss_.mpiTrans->communicator->allReduce(&d_nin, &g_nin, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
        Ss_.mpiTrans->communicator->allReduce(&d_nout, &g_nout, 1, mpiUtils::MpiComm::DOUBLE, mpiUtils::MpiComm::SUM);
        pin_s = g_pin; pout_s = g_pout;
        nin = static_cast<long long>(g_nin);
        nout = static_cast<long long>(g_nout);
#endif
        if (nin > 0 && nout > 0)
            dp_laplace = pin_s / double(nin) - pout_s / double(nout);
        const double dim_fac = (bl.DimX && bl.DimY && bl.DimZ) ? 2.0 : 1.0;
        dp_exact = dim_fac * double(mp_.invWe_pair[0 * kMaxMPPhases + 1]) / double(mp_.shapes[0].rx);
    }

    if (rank_ == 0)
    {
        std::cout << "[Multiphase] Step=" << std::setw(7) << istep
                  << " t=" << std::fixed << std::setprecision(5) << time
                  << " | max|dV/V0|=" << std::scientific << std::setprecision(3) << max_mass_err;
        if (mp_.check_laplace && dp_exact > 0.0)
        {
            double rel_dp = std::fabs(dp_laplace - dp_exact) / dp_exact;
            std::cout << " | dP=" << std::fixed << std::setprecision(5) << dp_laplace
                      << " (exact=" << dp_exact << ", err=" << std::setprecision(2) << 100.0 * rel_dp << "%)";
        }
        std::cout << std::defaultfloat << std::endl;
    }
}

void MultiphaseSolver::PrintSummary() const
{
    if (!Enabled() || rank_ != 0)
        return;

    const double ms_ls = (n_ls_steps_ > 0) ? (1000.0 * t_ls_ / n_ls_steps_) : 0.0;
    const double ms_st = (n_ls_steps_ > 0) ? (1000.0 * t_st_ / n_ls_steps_) : 0.0;
    std::cout << "[Multiphase] Summary (" << n_ls_steps_ << " steps):\n"
              << "  LevelSet / HRLS (s) : " << std::fixed << std::setprecision(4) << t_ls_
              << "  (" << std::setprecision(3) << ms_ls << " ms/step)\n"
              << "  Surface Tension (s) : " << std::setprecision(4) << t_st_
              << "  (" << std::setprecision(3) << ms_st << " ms/step)\n"
              << std::defaultfloat;
}
