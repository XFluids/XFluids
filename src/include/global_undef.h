#pragma once

// =======================================================
//    Global marco settings
#ifndef Emax
#define Emax 5
#endif
#ifndef NUM_SPECIES
#define NUM_SPECIES 1
#endif
#ifndef NUM_COP
#define NUM_COP 0
#endif
#ifndef __SYNC_TIMER_
#define __SYNC_TIMER_ 0
#endif
#ifndef MPI_RK_SENDRECV_DETAIL
#define MPI_RK_SENDRECV_DETAIL 0
#endif
#ifndef MPI_FINAL_SENDRECV_SUMMARY
#define MPI_FINAL_SENDRECV_SUMMARY 1
#endif
#ifndef MPI_COMPUTELU_REDUCE_DETAIL
#define MPI_COMPUTELU_REDUCE_DETAIL 0
#endif
#ifndef MPI_TIMING_DETAIL
#define MPI_TIMING_DETAIL 0
#endif
#ifndef MPI_TOPOLOGY_DEVICE_MAP
#define MPI_TOPOLOGY_DEVICE_MAP 0
#endif
#ifndef FLOW_FIELD_OUTPUT
#define FLOW_FIELD_OUTPUT 1
#endif
#ifndef CHECKPOINT_RESTART
#define CHECKPOINT_RESTART 1
#endif
#ifndef RUNTIME_TIMING_DETAIL
#define RUNTIME_TIMING_DETAIL 1
#endif
#ifndef REACTION_SKIP_INERT_CELLS
#define REACTION_SKIP_INERT_CELLS 1
#endif
#ifndef REACTION_ACTIVE_YI_MIN
#define REACTION_ACTIVE_YI_MIN 1.0e-14
#endif
#ifndef SBICounts
#define SBICounts 0
#endif

#ifndef POSP // PositivityPreserving
#define POSP 0
#endif

#ifndef COP_CHEME
#define COP_CHEME 1
#endif
#ifndef EIGEN_ALLOC
#define EIGEN_ALLOC 0
#endif
#ifndef Visc
#define Visc 0
#endif
#ifndef Visc_Heat
#define Visc_Heat 0
#endif
#ifndef Visc_Diffu
#define Visc_Diffu 0
#endif
#ifndef NUM_REA
#define NUM_REA 1
#endif
#ifndef CHEME_SPLITTING
#define CHEME_SPLITTING "Strang"
#endif
#ifndef BackArre
#define BackArre false
#endif

#ifndef ESTIM_NAN
#define ESTIM_NAN 1
#endif

#ifndef IniFile
#define IniFile "IniFile-undefined"
#endif
#ifndef SelectDv
#define SelectDv "device-undefined"
#endif
#ifndef INI_SAMPLE
#define INI_SAMPLE "sample-undefined"
#endif
#ifndef RFile
#define RFile "./"
#endif
#ifndef RPath
#define RPath "./"
#endif
