add_executable(ZeroDimReaction test_zeroD_reaction.cpp)

IF(SYCL_COMPILE_SYSTEM STREQUAL "ACPP")
	add_sycl_to_target(TARGET ZeroDimReaction)
ENDIF()

target_link_libraries(ZeroDimReaction
	PUBLIC
	readini
	mpiPacks
)

# Wrap all static libraries in --start-group/--end-group to resolve
# backward references (readini_cos→MpiTrans, readini_set→OutFmt).
set(CMAKE_CXX_LINK_EXECUTABLE
	"<CMAKE_CXX_COMPILER> <FLAGS> <CMAKE_CXX_LINK_FLAGS> <LINK_FLAGS> <OBJECTS> -o <TARGET> -Wl,--start-group <LINK_LIBRARIES> -Wl,--end-group"
)

set_target_properties(ZeroDimReaction PROPERTIES
	RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
