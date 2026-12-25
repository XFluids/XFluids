# Multiphase Incompressible Extension (Phase 2)

Reserved for porting ConservICLS-Nphase multiphase modules on top of `src/incompressible/single-phase/IncompSolver`:
- Conservative Level-Set (ICLS) advection & reinitialization (`levelset.f90`, `hyperPDE.f90`)
- N-phase HRLS (`hrls.f90`)
- CSF / CSS / GFM surface tension (`interface.f90`, `gfm.f90`)

Note: `IncompFlowData` already provides variable density/viscosity (`rho`, `miu`, `rho_u`, `rho_v`, `rho_w`), surface tension hooks (`surfx`, `surfy`, `surfz`), and single-pass / multi-pass Picard Dodd & Ferrante pressure splitting (`n_piter >= 1`).
