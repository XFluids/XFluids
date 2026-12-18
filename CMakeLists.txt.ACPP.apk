cmake_minimum_required(VERSION 3.10)
PROJECT(XFLUIDS LANGUAGES CXX)

# // == Compile system =====================================
# ####  1. oneAPI: Intel oneAPI compiling system  2. ACPP: OpenSYCL syclcc compiling system
set(SYCL_COMPILE_SYSTEM "ACPP") # # oneAPI or OpenSYCL compile system,
set(SelectDv "hip") # which platform: generic(for sscp), host(for cpu), cuda(for llvm-cuda), cuda-nvcxx(for nvhpc), hip(for amd)
set(ARCH "936") # host: no ARCH needed; # cuda/cuda-nvcxx: 75 86;# hip: 906, 1030
set(CMAKE_VERBOSE_MAKEFILE ON)

# // == MPI settings =======================================
option(USE_MPI "if enable mpi" ON)
option(AWARE_MPI "if enable aware-mpi" ON) # only be valid while EXPLICIT_ALLOC is set "ON"
option(MPI_PAIR_SERIAL_SCHEDULE "if schedule MPI halo exchange as pairwise matching phases" OFF)
option(MPI_DIR_SERIAL_TIMER "if wait and time MPI halo exchange direction-by-direction" OFF)
option(MPI_BOCAST_TRUE "if synchronize BocastTrue boolean flags across MPI ranks" OFF)
option(MPI_RK_SENDRECV_DETAIL "if gather and print per-RK sendrecv detail for every MPI rank" OFF)
option(MPI_FINAL_SENDRECV_SUMMARY "if gather and print final per-rank sendrecv bandwidth summary" OFF)
option(MPI_COMPUTELU_REDUCE_DETAIL "if print ComputeLU eigen allReduce detail" OFF)
option(MPI_TIMING_DETAIL "if collect and print detailed MPI timing diagnostics" OFF)
option(MPI_TOPOLOGY_DEVICE_MAP "if print MPI topology/device map at startup" OFF)

# // == RUN settings =======================================
option(ASYNC_SUBMIT "if use asynchronous submmission" OFF)
option(VENDOR_SUBMIT "if use CUDA or HIP original parallel submmision" OFF)
option(ADAPTIVE_RANGE_IO "if read/write/print AdaptiveRange cache files" OFF)
option(FLOW_FIELD_OUTPUT "if write flow-field DAT/VTI output files" OFF)
option(CHECKPOINT_RESTART "if read/write checkpoint restart files and keep per-step Ubak backup" OFF)
option(RUNTIME_TIMING_DETAIL "if print detailed runtime timing breakdown" OFF)
option(SUPPRESS_VLA_WARNINGS "if suppress Clang variable length array extension warnings" ON)
option(REACTION_SKIP_INERT_CELLS "if skip reaction ODE solve in cells without reaction-participating species" ON)
set(REACTION_ACTIVE_YI_MIN "1.0e-14" CACHE STRING "minimum summed mass fraction of reaction-participating species before solving reaction ODE")

# // == Functionality option ===============================
# # // // == Ini sample selection ===========================
# # # # (0d and 1d samples are forced out with plt)
# # read_grid/${GRID_NAME}("read_grid/rae2822.xyz"): using Plot3D grid: ./src/read_grid/${GRID_NAME} to initialize flow field
# # # # 1d, 2d, 3d util: for-debug, guass-wave, sharp-interface
# # 1d-insert-st			# # 1d-reactive-st		 			## shock tube without viscisity and positivity-preserving
# # 1d-eigen-st				# # 1d-reactive-st		 			## shock tube without viscisity and positivity-preserving
# # 1d-diffusion 			# # 1d-diffusion-reverse 			## mass and heat diffusion without convention
# # 1d-laminar-flame		# # 2d-detonation 					## multi-dimensional reactive laminar flame
# # 2d-riemann(-shocks/-interruptions-reduce/-interruptions-plus/-shock-interruption) 		## no-cop sample
# # 1d-diffusion-layer		# # 2d-mixing-layer
# # 2d-under-expanded-jet	# # 3d-under-expanded-jet
# # shock-bubble			# # shock-bubble-without-fuel
# # // // == MIXTURE_MODEL settings =========================================
# # // // // == insert MIXURE_MODEL settings ================================
# #	NO-COP
# # 1d-mc-insert-shock-tube		# # 1d-mc-diffusion 			# # 1d-mc-diffusion-reverse
# # 2d-under-expanded-jet		# # Insert-SBI 					# # Insert-SBI-without-fuel
# # 2d-euler-vortex
# # // // // == reacting MIXURE_MODEL settings ==============================
# # Reaction/Insert-Air			# # Reaction/Inert_H2+N2
# # Reaction/2H+O2=H+HO2		# # Reaction/N2_dissociation
# # Reaction/H2O_18_reaction	# # Reaction/H2O_19_reaction	# # Reaction/H2O_23_reaction
# # Reaction/H2O-N2_8_reaction	# # Reaction/H2O-N2_19_reaction	# # Reaction/H2O-N2_21_reaction
# # Reaction/RSBI-18REA			# # Reaction/RSBI-19REA			# # modified for RSBI samples
if(NOT INIT_SAMPLE)     # use default value unless -DINIT_SAMPLE=... is provided
    set(INIT_SAMPLE "2d-euler-vortex") # set INIT_SAMPLE for Initializing settings
endif()
if(NOT MIXTURE_MODEL)
    set(MIXTURE_MODEL "NO-COP") # location of species_list.dat read in project listed under ./runtime.dat/ folder
endif()

# # // // == Convention Term ================================
option(USE_DOUBLE "if double" ON)
set(DISCRETIZATION_METHOD "FDM") # FVM or FDM ME FluxWall reconstruction
set(WENO_ORDER "5") # 5, 6 or 7: WENO5, WENOCU6 or WENO7 for High-Order FluxWall reconstruction
set(RIEMANN_SOLVER "HLLC") # HLLC or AUSM Riemann solver, used in FVM method
set(EIGEN_SYSTEM "positive-definite") # positive-definite or overdetermined, used in FDM method
set(ARTIFICIAL_VISC_TYPE "LLF") # ROE for Roe_type, LLF for local Lax-Friedrichs eigen max, GLF for global Lax-Friedrichs eigen max of all points in Domain

# # // // == Viscosity Term =================================
option(Visc "if add physic viscidity flux" OFF)
option(Visc_Heat "if add heat transfer term" OFF)
option(Visc_Diffu "if add mass diffusion term" OFF) # depends on COP=ON
set(VISCOSITY_ORDER "Fourth") # Fourth, Second order viscosity discretization method, 2rd-order used both in FDM and FVM, 4th only used in FDM.

# // == CMake modules ======================================
list(INSERT CMAKE_MODULE_PATH 0 "${CMAKE_CURRENT_SOURCE_DIR}/cmake") # #default local cmake macro repository
include(init_cmake) # cmake compile options
include(init_options) # add program functionality

# // == ADD source dir =====================================
add_subdirectory(src) # add main program source dir
