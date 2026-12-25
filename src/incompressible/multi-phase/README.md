# Multiphase Incompressible Module (ICLS & N-Phase HRLS)

SYCL/GPU + MPI multiphase extension ported from `ConservICLS-Nphase` on top of `src/incompressible/single-phase/IncompSolver` and `libPoissonX`.

## Components

- `Multiphase_setup.h` — Configuration (`MultiphaseParams`), shape descriptors (`MPShape`), and USM device buffers (`MultiphaseData`).
- `Multiphase_kernels.hpp` — SYCL device kernels:
  - WENO5 + SSP-RK3 conservative level-set advection & Sussman reinitialization (2-phase ICLS)
  - N-phase Regional Level-Set (HRLS, up to 32 phases) with triple-junction-aware `C_op_tj`, nearest competing phase propagation (`chi_nb`), and O(1)-slot sparse volume fractions (`alpha_id` / `alpha_val`)
  - Surface tension: Continuum Surface Force (`CSF`, $\kappa = -\nabla \cdot \mathbf{n}$) and Continuum Surface Stress (`CSS`, capillary stress tensor $\mathbf{T} = \gamma_m (|\nabla \alpha_m|\mathbf{I} - \nabla \alpha_m \otimes \nabla \alpha_m / |\nabla \alpha_m|)$ for exact Neumann triple-junction balance)
  - Arithmetic face-density averaging (`rho_u`, `rho_v`, `rho_w`) and AB2 surface-tension accumulation
- `Multiphase_solver.h` / `Multiphase_solver.cpp` — Host orchestration, MPI integer halo exchange (`chi`, `chi_nb`, `alpha_id`), exact Newton conservative mass correction (scalar for ICLS; coupled $(N-1)\times(N-1)$ dense / diagonal wetted-dispersed Newton with backtracking for HRLS), Laplace jump & volume-conservation diagnostics.

## Sample Configurations (`settings/`)

| Sample (`-DINIT_SAMPLE=...`) | Mode | Surface Tension | Description |
| --- | --- | --- | --- |
| `incomp-mp-drop2d` | ICLS (2-phase) | CSF | 2D static droplet ($64^2$, $R=0.25$, exact $\Delta p = 4.0$) |
| `incomp-mp-drop3d` | ICLS (2-phase) | CSF | 3D static droplet ($32^3$, $R=0.25$, exact $\Delta p = 8.0$, MPI 3D block) |
| `incomp-mp-bubble` | ICLS (2-phase) | CSF | 2D rising bubble ($64 \times 128$, $\rho_1/\rho_2 = 100$, $\mu_1/\mu_2 = 10$, Picard `n_piter=3`) |
| `incomp-mp-lens3` | HRLS (3-phase) | CSS | 3-phase liquid lens ($64^2$, pairwise `invWe_pair`, MPI $2\times 2\times 1$) |
| `incomp-mp-serpentine` | HRLS (2-phase) | NONE | Pure kinematic Rider–Kothe 2D vortex (`solve_ns=false`) |
