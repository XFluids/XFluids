include_directories(BEFORE
  "${CMAKE_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/src/include")

# # add external submodule
add_subdirectory(mpiPacks)
add_subdirectory(read_grid)
add_subdirectory(read_ini)
add_subdirectory(solver_Ini)
add_subdirectory(solver_BCs)
add_subdirectory(solver_UpdateStates)

# # # add sample lib
# find_library(${INIT_SAMPLE} NAMES lib${INIT_SAMPLE}.a HINTS "${LIBRARY_OUTPUT_PATH}")

# IF("${${INIT_SAMPLE}}" STREQUAL "${INIT_SAMPLE}-NOTFOUND")
  add_library(${INIT_SAMPLE}
    STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/Fluids.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/XFLUIDS.cpp
  )

  # # add program sub-solvers
  add_subdirectory(solver_GetDt)
  add_subdirectory(solver_Reaction)
  add_subdirectory(solver_Reconstruction)
  IF(INCOMPRESSIBLE)
    add_subdirectory(incompressible)
  ENDIF()

  target_link_libraries(${INIT_SAMPLE}
    PUBLIC
    timer
    solver_Ini
    solver_BCs
    solver_Update
  )

  IF(INCOMPRESSIBLE)
    target_link_libraries(${INIT_SAMPLE}
      PUBLIC
      solver_Incomp
    )
  ENDIF()

  IF(USE_MPI)
    target_link_libraries(${INIT_SAMPLE}
      PUBLIC
      mpiPacks
    )
  ENDIF()

  IF(SYCL_COMPILE_SYSTEM STREQUAL "ACPP")
    add_sycl_to_target(TARGET ${INIT_SAMPLE})
  ENDIF()

# ELSE()
#   message(STATUS "${${INIT_SAMPLE}} is located at ${LIBRARY_OUTPUT_PATH}")
#   add_library(${INIT_SAMPLE} STATIC IMPORTED GLOBAL)
#   set_property(TARGET ${INIT_SAMPLE}
#     PROPERTY IMPORTED_LOCATION ${${INIT_SAMPLE}})
#   target_link_libraries(${INIT_SAMPLE}
#     INTERFACE
#     timer
#     utils
#     solver_Ini
#     solver_BCs
#     solver_Update
#   )
# ENDIF()

# # add main implementation
add_executable(${PROJECT_NAME} "main.cpp")

IF(SYCL_COMPILE_SYSTEM STREQUAL "ACPP")
  add_sycl_to_target(TARGET ${PROJECT_NAME})
ENDIF()

target_link_libraries(${PROJECT_NAME}
  PUBLIC
  readini
  ${INIT_SAMPLE}
)

IF(USE_MPI)
  target_link_libraries(${PROJECT_NAME}
    PUBLIC
    mpiPacks
  )
ENDIF()