cmake_minimum_required(VERSION 3.18)

project(Yuki LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES "80;89" CACHE STRING "CUDA architectures")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo --extended-lambda --expt-relaxed-constexpr")

# --- Paths ---
set(YUKI_ROOT ${CMAKE_SOURCE_DIR})
set(ICICLE_DIR ${YUKI_ROOT}/depends/icicle/icicle)
set(SPPARK_DIR ${YUKI_ROOT}/depends/sppark)
set(CUZK_DIR ${YUKI_ROOT}/depends/cuZK)
set(BELLPERSON_FFI_DIR ${YUKI_ROOT}/bellperson_ffi)
set(BELLPERSON_FFI_LIB ${CMAKE_BINARY_DIR}/libbellperson_ffi.a)
set(BLST_LIB ${CMAKE_BINARY_DIR}/libblst.a)

# blst (host-side sppark field arithmetic + assembly for mul_mont_384, etc.)
file(GLOB BLST_ROOT_DIRS "$ENV{HOME}/.cargo/registry/src/*/blst-*/blst")
list(GET BLST_ROOT_DIRS 0 BLST_ROOT)
if(NOT BLST_ROOT)
    message(FATAL_ERROR "blst not found; run: cargo fetch -p blst --manifest-path bellperson_ffi/Cargo.toml")
endif()
set(BLST_INCLUDE_DIR ${BLST_ROOT}/src)

# --- Options ---
option(YUKI_BUILD_ICICLE "Build icicle from vendored sources" ON)
set(YUKI_ICICLE_CUDA_BACKEND "" CACHE STRING
    "icicle CUDA backend git tag (set e.g. v3.8.0 to fetch; empty = CPU-only)")
option(YUKI_ENABLE_CUZK "Build cuZK MSM wrapper (heavy deps, needs --extended-lambda)" OFF)

# --- bellperson FFI (static Rust lib) ---
add_custom_command(
    OUTPUT ${BELLPERSON_FFI_LIB} ${BLST_LIB}
    COMMAND cargo build --release
    COMMAND bash ${YUKI_ROOT}/cmake/copy_bellperson_ffi.sh
        ${BELLPERSON_FFI_DIR} ${BELLPERSON_FFI_LIB} ${BLST_LIB}
    WORKING_DIRECTORY ${BELLPERSON_FFI_DIR}
    COMMENT "Building bellperson_ffi (+ blst)"
    VERBATIM
)
add_custom_target(bellperson_ffi_build DEPENDS ${BELLPERSON_FFI_LIB} ${BLST_LIB})

# --- icicle ---
set(ICICLE_LIBS icicle_device)
if(YUKI_BUILD_ICICLE)
    set(CURVE bls12_381 CACHE STRING "icicle curve" FORCE)
    if(YUKI_ICICLE_CUDA_BACKEND)
        set(CUDA_BACKEND ${YUKI_ICICLE_CUDA_BACKEND} CACHE STRING "" FORCE)
    endif()
    set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory(${ICICLE_DIR} ${CMAKE_BINARY_DIR}/icicle EXCLUDE_FROM_ALL)
    list(APPEND ICICLE_LIBS icicle_field icicle_curve)
endif()

# --- exp1 ---
set(SPPARK_NTT_CU ${SPPARK_DIR}/poc/ntt-cuda/cuda/ntt_api.cu)

add_executable(exp1
    src/exp1.cu
    src/sppark_msm_inst.cu
    src/sppark_msm_export.cpp
    ${SPPARK_DIR}/util/all_gpus.cpp
    ${SPPARK_NTT_CU}
)
set_source_files_properties(
    src/sppark_msm_inst.cu
    ${SPPARK_DIR}/util/all_gpus.cpp
    ${SPPARK_NTT_CU}
    PROPERTIES LANGUAGE CUDA
)
add_dependencies(exp1 bellperson_ffi_build)
if(YUKI_BUILD_ICICLE)
    add_dependencies(exp1 icicle_device icicle_field icicle_curve)
endif()

target_include_directories(exp1 PRIVATE
    ${YUKI_ROOT}/include/icicle_cuda_stubs
    ${YUKI_ROOT}/include
    ${ICICLE_DIR}/include
    ${SPPARK_DIR}
    ${CUZK_DIR}
    ${CUZK_DIR}/depends
    ${CUZK_DIR}/depends/libstl-cuda
    ${CUZK_DIR}/depends/libff-cuda
    ${CUZK_DIR}/depends/libff-cuda/curves/bls12_381
    ${CUZK_DIR}/depends/libff-cuda/fields
    ${CUZK_DIR}/depends/libff-cuda/scalar_multiplication
    ${BLST_INCLUDE_DIR}
)

# bellperson_ffi links blst with ADX (mulx_mont_*). Map mul_mont_* calls accordingly.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
    set(YUKI_BLST_DEFS __ADX__)
else()
    set(YUKI_BLST_DEFS __BLST_PORTABLE__)
endif()

target_compile_definitions(exp1 PRIVATE
    FEATURE_BLS12_381
    ${YUKI_BLST_DEFS}
)
if(YUKI_ENABLE_CUZK)
    target_compile_definitions(exp1 PRIVATE YUKI_ENABLE_CUZK=1)
endif()

if(YUKI_BUILD_ICICLE)
    target_compile_definitions(exp1 PRIVATE
        BACKEND_BUILD_DIR="${CMAKE_BINARY_DIR}/icicle"
    )
endif()

set_target_properties(exp1 PROPERTIES
    CUDA_SEPARABLE_COMPILE ON
    POSITION_INDEPENDENT_CODE ON
)

target_link_libraries(exp1 PRIVATE
    ${ICICLE_LIBS}
    ${BELLPERSON_FFI_LIB}
    ${BLST_LIB}
    CUDA::cudart
    CUDA::cuda_driver
    dl
    pthread
    gmp
)

# Help icicle find CUDA backend .so next to the binary during development
if(YUKI_BUILD_ICICLE AND YUKI_ICICLE_CUDA_BACKEND)
    set(_icicle_backend_dirs
        "${CMAKE_BINARY_DIR}/icicle/_deps/cuda_backend-build"
        "${CMAKE_BINARY_DIR}/icicle/backend/cuda"
    )
    set_target_properties(exp1 PROPERTIES BUILD_RPATH "${_icicle_backend_dirs}")
endif()

# --- exp2: MSM sparse benchmark (cuZK / Icicle / Bellperson) ---
add_executable(exp2
    src/exp2.cu
    src/sppark_msm_inst.cu
    src/sppark_msm_export.cpp
    ${SPPARK_DIR}/util/all_gpus.cpp
    ${SPPARK_NTT_CU}
)
set_source_files_properties(
    src/sppark_msm_inst.cu
    ${SPPARK_DIR}/util/all_gpus.cpp
    ${SPPARK_NTT_CU}
    PROPERTIES LANGUAGE CUDA
)
add_dependencies(exp2 bellperson_ffi_build)
if(YUKI_BUILD_ICICLE)
    add_dependencies(exp2 icicle_device icicle_field icicle_curve)
endif()

target_include_directories(exp2 PRIVATE
    ${YUKI_ROOT}/include/icicle_cuda_stubs
    ${YUKI_ROOT}/include
    ${ICICLE_DIR}/include
    ${SPPARK_DIR}
    ${CUZK_DIR}
    ${CUZK_DIR}/depends
    ${CUZK_DIR}/depends/libstl-cuda
    ${CUZK_DIR}/depends/libff-cuda
    ${CUZK_DIR}/depends/libff-cuda/curves/bls12_381
    ${CUZK_DIR}/depends/libff-cuda/fields
    ${CUZK_DIR}/depends/libff-cuda/scalar_multiplication
    ${BLST_INCLUDE_DIR}
)

target_compile_definitions(exp2 PRIVATE
    FEATURE_BLS12_381
    ${YUKI_BLST_DEFS}
)
if(YUKI_ENABLE_CUZK)
    target_compile_definitions(exp2 PRIVATE YUKI_ENABLE_CUZK=1)
endif()

if(YUKI_BUILD_ICICLE)
    target_compile_definitions(exp2 PRIVATE
        BACKEND_BUILD_DIR="${CMAKE_BINARY_DIR}/icicle"
    )
endif()

set_target_properties(exp2 PROPERTIES
    CUDA_SEPARABLE_COMPILE ON
    POSITION_INDEPENDENT_CODE ON
)

target_link_libraries(exp2 PRIVATE
    ${ICICLE_LIBS}
    ${BELLPERSON_FFI_LIB}
    ${BLST_LIB}
    CUDA::cudart
    CUDA::cuda_driver
    dl
    pthread
    gmp
)

if(YUKI_BUILD_ICICLE AND YUKI_ICICLE_CUDA_BACKEND)
    set_target_properties(exp2 PROPERTIES BUILD_RPATH "${_icicle_backend_dirs}")
endif()
