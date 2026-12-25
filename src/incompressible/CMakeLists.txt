add_library(solver_Incomp
  STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/single-phase/Incomp_solver.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/multi-phase/Multiphase_solver.cpp
)

target_include_directories(solver_Incomp
  PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/single-phase
  ${CMAKE_CURRENT_SOURCE_DIR}/multi-phase
)

target_link_libraries(solver_Incomp
  PUBLIC
  timer
  readini
  PoissonX::poissonx
)

IF(USE_MPI)
  target_link_libraries(solver_Incomp
    PUBLIC
    mpiPacks
  )
ENDIF()

IF(SYCL_COMPILE_SYSTEM STREQUAL "ACPP")
  add_sycl_to_target(TARGET solver_Incomp)
ENDIF()
