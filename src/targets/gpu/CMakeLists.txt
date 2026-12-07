# ####################################################################################
# The MIT License (MIT)
#
# Copyright (c) 2015-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
# ####################################################################################

find_package(hip REQUIRED)

# A short identity for a list of toolchain libraries, used to separate binary cache entries
# that different toolchains cannot share. Non-file entries (e.g. target names) are skipped.
function(migraphx_hash_libraries LIB_PATHS OUT_VAR)
    set(HASH_INPUT "")
    foreach(LIB_PATH IN LISTS LIB_PATHS)
        if(EXISTS "${LIB_PATH}" AND NOT IS_DIRECTORY "${LIB_PATH}")
            file(MD5 "${LIB_PATH}" HASH_FILE_MD5)
            string(APPEND HASH_INPUT "${HASH_FILE_MD5};")
        endif()
    endforeach()
    if(HASH_INPUT STREQUAL "")
        set(${OUT_VAR} "unknown" PARENT_SCOPE)
        return()
    endif()
    string(MD5 HASH_RESULT "${HASH_INPUT}")
    string(SUBSTRING "${HASH_RESULT}" 0 12 HASH_RESULT)
    set(${OUT_VAR} "${HASH_RESULT}" PARENT_SCOPE)
endfunction()

# MIGRAPHX_USE_AMDMLSS is resolved to a plain boolean at the top-level CMakeLists.
if(MIGRAPHX_USE_AMDMLSS)
    message(STATUS "MIGraphX is using AMDMLSS")
else()
    message(STATUS "MIGraphX is not using AMDMLSS")
endif()

if(NOT WIN32)
    find_package(hsa-runtime64 REQUIRED CONFIG)
    message(STATUS "MIGraphX is using HSA runtime for chiplet query")
endif()
if(NOT GPU_TARGETS)
    set(fatal_msg "HIP package is broken and has no GPU_TARGETS. Please pass GPU_TARGETS to cmake.")
    if(NOT WIN32)
        set(fatal_msg "${fatal_msg}\nUse -DGPU_TARGETS=$(/opt/rocm/bin/rocminfo | grep -o -m1 'gfx.*') to build for your GPU.")
    endif()
    message(FATAL_ERROR ${fatal_msg})
endif()

if(MIGRAPHX_USE_MIOPEN)
    find_package(miopen REQUIRED)
    message(STATUS "MIGraphX is using MIOpen")
else()
    message(STATUS "MIGraphX is not using MIOpen")
endif()

if(MIGRAPHX_USE_ROCBLAS)
    # rocblas
    find_package(rocblas REQUIRED)
    message(STATUS "MIGraphX build with rocBLAS")
else()
    message(STATUS "MIGraphX build without rocBLAS")
endif()

if(MIGRAPHX_USE_HIPBLASLT)
    # hipblaslt
    find_package(hipblaslt REQUIRED)
    # Making hipblas required to workaround the broken hipblaslt package.
    find_package(hipblas REQUIRED)
    message(STATUS "MIGraphx build with hipBLAS and hipBLASLt")
else()
    message(STATUS "MIGraphX build without hipBLAS and hipBLASLt")
endif()

if(MIGRAPHX_USE_COMPOSABLEKERNEL)
    find_package(composable_kernel_host 1.0.0 REQUIRED)
endif()

if(BUILD_DEV)
    set(MIGRAPHX_USE_HIPRTC OFF CACHE BOOL "Use hipRTC APIs")
else()
    set(MIGRAPHX_USE_HIPRTC ON CACHE BOOL "Use hipRTC APIs")
endif()

file(GLOB_RECURSE KERNEL_FILES CONFIGURE_DEPENDS LIST_DIRECTORIES false
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/include/*.hpp
)

if(NOT MIGRAPHX_USE_COMPOSABLEKERNEL)
    list(REMOVE_ITEM KERNEL_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/include/migraphx/kernels/ck_gemm.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/include/migraphx/kernels/ck_gemm_softmax_gemm.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/include/migraphx/kernels/ck.hpp)
endif()

add_embed_library(migraphx_kernels ${KERNEL_FILES} RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/include/)

configure_file(device/targets.hpp.in include/migraphx/gpu/device/targets.hpp)
file(GLOB DEVICE_GPU_SRCS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/device/*.cpp)
add_library(migraphx_device ${DEVICE_GPU_SRCS})

option(MIGRAPHX_WORKAROUND_HIP_MULTI_ARCH_BUG "Workaround clang-cl HIP multi-arch /Fo bug on Windows" OFF)
message(STATUS "MIGRAPHX_WORKAROUND_HIP_MULTI_ARCH_BUG = ${MIGRAPHX_WORKAROUND_HIP_MULTI_ARCH_BUG}")

if(MIGRAPHX_WORKAROUND_HIP_MULTI_ARCH_BUG AND
   CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND
   CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(CMAKE_CXX_COMPILE_OBJECT
        "<CMAKE_CXX_COMPILER> /nologo -TP <DEFINES> <INCLUDES> <FLAGS> -clang:-MD -clang:-MF<OBJECT>.d -o <OBJECT> -c -- <SOURCE>")
    set(CMAKE_DEPFILE_FLAGS_CXX "")
endif()

add_library(compile_for_gpu INTERFACE)
target_compile_features(compile_for_gpu INTERFACE cxx_std_17)
target_compile_options(compile_for_gpu INTERFACE -fno-gpu-rdc -Wno-cuda-compat -Wno-unused-command-line-argument -Xclang -fnative-half-arguments-and-returns)
target_link_options(compile_for_gpu INTERFACE  -fno-gpu-rdc -Wno-invalid-command-line-argument -Wno-unused-command-line-argument -Wno-option-ignored)
option(MIGRAPHX_CLANG_OFFLOAD_COMPRESS "Compress GPU device code with clang --offload-compress" ON)
message(STATUS "MIGRAPHX_CLANG_OFFLOAD_COMPRESS = ${MIGRAPHX_CLANG_OFFLOAD_COMPRESS}")
# clang-offload-bundler before LLVM 24 may lack llvm/llvm-project#182579 and fail to
# unbundle the concatenated compressed bundles of a linked library
if(MIGRAPHX_CLANG_OFFLOAD_COMPRESS AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 24)
    message(STATUS "Clang ${CMAKE_CXX_COMPILER_VERSION} < 24, building without --offload-compress")
elseif(MIGRAPHX_CLANG_OFFLOAD_COMPRESS)
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(compile_for_gpu INTERFACE /clang:--offload-compress)
    else()
        target_compile_options(compile_for_gpu INTERFACE --offload-compress)
    endif()
endif()
target_link_libraries(compile_for_gpu INTERFACE hip::device)
check_cxx_compiler_flag("--cuda-host-only -fhip-lambda-host-device -x hip" HAS_HIP_LAMBDA_HOST_DEVICE)

if(HAS_HIP_LAMBDA_HOST_DEVICE)
    message(STATUS "Enable -fhip-lambda-host-device")
    target_compile_options(compile_for_gpu INTERFACE -fhip-lambda-host-device)
endif()

include(CheckCXXSourceCompiles)
function(check_hip_deduction_guide VAR)
    set(CMAKE_REQUIRED_LIBRARIES hip::device)
    set(CMAKE_REQUIRED_FLAGS "-std=c++17")
    # check_cxx_source_compiles links an executable, so the probe needs a main().
    check_cxx_source_compiles("
template<class T>
struct S
{
    T x;
};

template<class T>
S(T) -> S<T>;

__attribute__((device)) auto f()
{
    return S{1};
}

int main() { return 0; }
    " ${VAR})
endfunction()
check_hip_deduction_guide(HIP_HAS_WORKING_DEDUCTION_GUIDE)

if(NOT HIP_HAS_WORKING_DEDUCTION_GUIDE)
    message(STATUS "Enable deduction guide workaround")
    target_compile_definitions(compile_for_gpu INTERFACE MIGRAPHX_WORKAROUND_BROKEN_DEDUCTION_GUIDE=1)
endif()

set_target_properties(migraphx_device PROPERTIES EXPORT_NAME device)
rocm_set_soversion(migraphx_device ${MIGRAPHX_SO_VERSION})
rocm_add_version_resource(migraphx_device "AMD MIGraphX" "MIGraphX Device Library - GPU Device Operations")
rocm_clang_tidy_check(migraphx_device)
target_link_libraries(migraphx_device PUBLIC migraphx)
target_link_libraries(migraphx_device PRIVATE compile_for_gpu)
if(NOT MIGRAPHX_USE_MIOPEN AND NOT MIGRAPHX_USE_ROCBLAS)
    target_link_libraries(migraphx_device INTERFACE hip::host)
endif()
target_include_directories(migraphx_device PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(migraphx_device PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>)
target_include_directories(migraphx_device PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/device/include>)
target_compile_options(migraphx_device PRIVATE -Wno-ignored-attributes)
migraphx_generate_export_header(migraphx_device DIRECTORY migraphx/gpu/device)

function(post_verify_targets TARGET)
    string(REPLACE ";" "," _archs_csv "${GPU_TARGETS}")
    set(_object_files_arg)
    if(WIN32)
        set(_obj_paths)
        foreach(_src ${DEVICE_GPU_SRCS})
            file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}" "${_src}")
            string(REPLACE "\\" "/" _rel "${_rel}")
            list(APPEND _obj_paths
                "${CMAKE_CURRENT_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/${TARGET}.dir/${_rel}${CMAKE_CXX_OUTPUT_EXTENSION}")
        endforeach()
        string(REPLACE ";" "," _objs_csv "${_obj_paths}")
        set(_object_files_arg -DOBJECT_FILES=${_objs_csv})
    endif()
    add_custom_command(TARGET ${TARGET} POST_BUILD
        COMMAND ${CMAKE_COMMAND}
                -DOBJDUMP=${LLVM_OBJDUMP}
                -DOBJCOPY=${LLVM_OBJCOPY}
                -DBUNDLER=${CLANG_OFFLOAD_BUNDLER}
                -DREADOBJ=${LLVM_READOBJ}
                -DTARGET_FILE=$<TARGET_FILE:${TARGET}>
                ${_object_files_arg}
                -DARCHS=${_archs_csv}
                -P ${CMAKE_SOURCE_DIR}/cmake/verify_offload_archs.cmake
        VERBATIM
        COMMENT "Verifying offload archs in $<TARGET_FILE:${TARGET}>")
endfunction()

if(WIN32)
    find_program(LLVM_OBJCOPY NAMES llvm-objcopy HINTS ${LLVM_BINARY_DIR} ENV HIP_PATH)
    find_program(CLANG_OFFLOAD_BUNDLER NAMES clang-offload-bundler HINTS ${LLVM_BINARY_DIR} ENV HIP_PATH)
    find_program(LLVM_READOBJ NAMES llvm-readobj HINTS ${LLVM_BINARY_DIR} ENV HIP_PATH)
    if(LLVM_OBJCOPY AND CLANG_OFFLOAD_BUNDLER AND LLVM_READOBJ)
        post_verify_targets(migraphx_device)
    else()
        message(STATUS "llvm-objcopy, clang-offload-bundler or llvm-readobj not found, skipping offload arch verification")
    endif()
else()
    find_program(LLVM_OBJDUMP NAMES llvm-objdump HINTS ${LLVM_BINARY_DIR})
    if(LLVM_OBJDUMP)
        post_verify_targets(migraphx_device)
    else()
        message(STATUS "llvm-objdump not found, skipping offload arch verification")
    endif()
endif()

add_library(compile_migraphx_gpu_kernels INTERFACE)
target_compile_definitions(compile_migraphx_gpu_kernels INTERFACE -DMIGRAPHX_NLOCAL=256)
target_compile_definitions(compile_migraphx_gpu_kernels INTERFACE -DMIGRAPHX_WAVEFRONTSIZE=64)
target_include_directories(compile_migraphx_gpu_kernels INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/kernels/include/>)
target_link_libraries(compile_migraphx_gpu_kernels INTERFACE compile_for_gpu)
if(MIGRAPHX_USE_COMPOSABLEKERNEL)
    target_link_libraries(compile_migraphx_gpu_kernels INTERFACE composable_kernel::ck_host)
endif()

add_library(migraphx_gpu_kernel_file_check EXCLUDE_FROM_ALL)

set(CK_TIDY_SKIP_KERNEL_FILES ck ck_gemm ck_gemm_softmax_gemm)
foreach(KERNEL_FILE ${KERNEL_FILES})
    file(RELATIVE_PATH KERNEL_FILE_REL ${CMAKE_CURRENT_SOURCE_DIR}/kernels/include/ ${KERNEL_FILE})
    get_filename_component(KERNEL_BASE_FILE ${KERNEL_FILE_REL} NAME_WE)
    get_filename_component(KERNEL_DIR ${KERNEL_FILE_REL} DIRECTORY)
    # Temporary workaround for tidy issue that arises from the fact that CK no longer exposes headers to the host code
    if(${KERNEL_BASE_FILE} IN_LIST CK_TIDY_SKIP_KERNEL_FILES)
        continue()
    endif()
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernels/include/${KERNEL_DIR})
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/kernels/include/${KERNEL_DIR}/${KERNEL_BASE_FILE}.cpp "#include <${KERNEL_DIR}/${KERNEL_BASE_FILE}.hpp>\n")
target_sources(migraphx_gpu_kernel_file_check PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/kernels/include/${KERNEL_DIR}/${KERNEL_BASE_FILE}.cpp)
endforeach()

target_link_libraries(migraphx_gpu_kernel_file_check compile_migraphx_gpu_kernels)
# Copy the .clang-tidy files over
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/kernels/include/rocm/.clang-tidy ${CMAKE_CURRENT_BINARY_DIR}/kernels/include/rocm/.clang-tidy COPYONLY)

rocm_clang_tidy_check(migraphx_gpu_kernel_file_check)

file(GLOB JIT_GPU_SRCS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/jit/*.cpp)

if(NOT MIGRAPHX_USE_COMPOSABLEKERNEL)
    list(REMOVE_ITEM JIT_GPU_SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/jit/ck_gemm.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/jit/ck_gemm_softmax_gemm.cpp)
endif()

add_library(migraphx_gpu
    analyze_streams.cpp
    allocation_model.cpp
    binary_cache.cpp
    check_external_libraries.cpp
    check_recompiled_memory.cpp
    code_object_op.cpp
    compiled_code.cpp
    compile_ops.cpp
    compile_gen.cpp
    compile_hip.cpp
    compile_hip_code_object.cpp
    compile_hipblaslt.cpp
    compile_miopen.cpp
    compile_pointwise.cpp
    compiler.cpp
    device_description.cpp
    device_name.cpp
    dyn_concat.cpp
    eliminate_data_type_for_gpu.cpp
    eliminate_device_copy.cpp
    eliminate_recompile_anchors.cpp
    file_binary_cache.cpp
    fixed_pad.cpp
    fuse_ck.cpp
    fuse_concat_past_present.cpp
    fuse_int4_gemv.cpp
    fuse_mlir.cpp
    fuse_ops.cpp
    gemm_impl.cpp
    gptoss_moe.cpp
    hip.cpp
    hipblaslt.cpp
    hip_gemm_impl.cpp
    hip_graph.cpp
    hipgraphify.cpp
    hsa_chiplet.cpp
    json_problem_cache.cpp
    kernel.cpp
    lower_device_ops.cpp
    lower_reshape.cpp
    lowering.cpp
    loop.cpp
    lrn.cpp
    mlir.cpp
    nms_ops.cpp
    no_device.cpp
    pack_args.cpp
    prefuse_ops.cpp
    prepare_mlir.cpp
    prepare_reduce.cpp
    pooling.cpp
    problem_cache.cpp
    record_compiled_for.cpp
    restore_recipes.cpp
    rocblas.cpp
    schedule_model.cpp
    sqlite_binary_cache.cpp
    sqlite_problem_cache.cpp
    sync_device.cpp
    target.cpp
    time_op.cpp
    topk.cpp
    write_literals.cpp
    fuse_mlss.cpp
    mlss_conv_op.cpp
    ${JIT_GPU_SRCS}
)

if(MIGRAPHX_USE_MIOPEN)
    target_sources(migraphx_gpu
        PRIVATE
            abs.cpp
            perfdb.cpp)
endif()

enable_static_init(migraphx_gpu)

set_target_properties(migraphx_gpu PROPERTIES EXPORT_NAME gpu)
migraphx_generate_export_header(migraphx_gpu)

function(register_migraphx_gpu_ops PREFIX)
    foreach(OP ${ARGN})
        register_op(migraphx_gpu HEADER migraphx/gpu/${OP}.hpp OPERATORS gpu::${PREFIX}${OP} INCLUDES migraphx/gpu/context.hpp)
    endforeach()
endfunction()

register_migraphx_gpu_ops(hip_
    dyn_concat
    fixed_pad
    gptoss_moe
    loop
    topk
)
if (MIGRAPHX_USE_MIOPEN)
register_migraphx_gpu_ops(miopen_
    abs
    contiguous
    lrn
    pooling
)
else()
register_migraphx_gpu_ops(miopen_
    contiguous
)
endif()
if(MIGRAPHX_USE_ROCBLAS)
    register_op(migraphx_gpu
        HEADER migraphx/gpu/gemm.hpp
        OPERATORS gpu::rocblas_gemm<op::dot> gpu::rocblas_gemm<op::quant_dot>
        INCLUDES migraphx/gpu/context.hpp)
endif()
if(MIGRAPHX_USE_HIPBLASLT)
    register_op(migraphx_gpu
        HEADER migraphx/gpu/hip_gemm.hpp
        OPERATORS gpu::hip_gemm<op::dot> gpu::hip_gemm<op::quant_dot>
        INCLUDES migraphx/gpu/context.hpp)
endif()
if (MIGRAPHX_USE_MIOPEN)
    register_op(migraphx_gpu HEADER migraphx/gpu/convolution.hpp
        OPERATORS gpu::miopen_convolution<op::convolution> gpu::miopen_convolution<op::convolution_backwards> gpu::miopen_convolution<op::quant_convolution>
        INCLUDES migraphx/gpu/context.hpp)
endif()
rocm_set_soversion(migraphx_gpu ${MIGRAPHX_SO_VERSION})
rocm_add_version_resource(migraphx_gpu "AMD MIGraphX" "MIGraphX GPU Target - AMD GPU Acceleration")
rocm_clang_tidy_check(migraphx_gpu)

set(MIGRAPHX_ENABLE_MLIR ON CACHE BOOL "")
# Off by default: the rocmlirTriton package installs its own copy in the public lib directory,
# which migraphx_gpu's RUNPATH already finds, so bundling would install a second copy.
option(MIGRAPHX_BUNDLE_TRITON_AMD_CODEGEN
       "Install rocmlirTriton's triton_amd_codegen library with MIGraphX" OFF)

if(MIGRAPHX_ENABLE_MLIR)
    # Find package rocMLIR
    find_package(rocMLIR 1.0.0 CONFIG REQUIRED)
    message(STATUS "Build with rocMLIR::rockCompiler ${rocMLIR_VERSION}")
    target_compile_definitions(migraphx_gpu PRIVATE "-DMIGRAPHX_MLIR")

    # rockCompiler is linked statically but dlopens triton_amd_codegen by name at runtime. Install
    # a private copy beside migraphx_gpu, which its RUNPATH finds, so it does not collide with the
    # copy rocmlirTriton installs in the public lib directory.
    if(MIGRAPHX_BUNDLE_TRITON_AMD_CODEGEN)
        if(NOT EXISTS "${rocmlir_TRITON_AMD_CODEGEN_LIBRARY}")
            message(FATAL_ERROR
                    "triton_amd_codegen not found: '${rocmlir_TRITON_AMD_CODEGEN_LIBRARY}'")
        endif()
        # Package managers such as cget install a symlink, so install the file it points to.
        get_filename_component(MIGRAPHX_TRITON_AMD_CODEGEN_FILE
                               "${rocmlir_TRITON_AMD_CODEGEN_LIBRARY}" REALPATH)
        if(WIN32)
            set(MIGRAPHX_TRITON_AMD_CODEGEN_DEST ${CMAKE_INSTALL_BINDIR})
        else()
            # Mirrors the plain rocm_install_targets(PRIVATE) layout; its PREFIX and ASAN layouts
            # differ, so this belongs in a rocm-cmake install helper.
            set(MIGRAPHX_TRITON_AMD_CODEGEN_DEST ${CMAKE_INSTALL_LIBDIR}/${PROJECT_NAME}/lib)
        endif()
        # rocm_install puts FILES in the devel package unless a component is given, but this is
        # loaded at runtime.
        rocm_install(FILES "${MIGRAPHX_TRITON_AMD_CODEGEN_FILE}"
                     DESTINATION ${MIGRAPHX_TRITON_AMD_CODEGEN_DEST}
                     COMPONENT runtime)
    endif()

    # Identify the rocMLIR build for the binary cache by hashing the libraries that get linked.
    # That covers a locally built or substituted rocMLIR, which a recorded version or commit
    # would not.
    get_target_property(MIGRAPHX_ROCKCOMPILER_LIBS rocMLIR::rockCompiler IMPORTED_LOCATION)
    if(NOT MIGRAPHX_ROCKCOMPILER_LIBS)
        # rockCompiler is an interface target that names its archives as link dependencies:
        # the fat librockCompiler.a on Linux, many smaller archives on Windows.
        get_target_property(MIGRAPHX_ROCKCOMPILER_LIBS rocMLIR::rockCompiler
                            INTERFACE_LINK_LIBRARIES)
    endif()
    # Only rocMLIR's own archives identify the build, so skip the upstream LLVM/MLIR archives
    # also linked on Windows. Match the file name alone since paths can contain these names.
    set(MIGRAPHX_ROCMLIR_LIBS "")
    foreach(MIGRAPHX_ROCKCOMPILER_LIB IN LISTS MIGRAPHX_ROCKCOMPILER_LIBS)
        get_filename_component(MIGRAPHX_ROCKCOMPILER_LIB_NAME "${MIGRAPHX_ROCKCOMPILER_LIB}"
                               NAME)
        string(TOLOWER "${MIGRAPHX_ROCKCOMPILER_LIB_NAME}" MIGRAPHX_ROCKCOMPILER_LIB_NAME)
        if(MIGRAPHX_ROCKCOMPILER_LIB_NAME MATCHES "rock|roctarget|rocmlir|migraphx|mhal")
            list(APPEND MIGRAPHX_ROCMLIR_LIBS "${MIGRAPHX_ROCKCOMPILER_LIB}")
        endif()
    endforeach()
    migraphx_hash_libraries("${MIGRAPHX_ROCMLIR_LIBS}" MIGRAPHX_ROCMLIR_ID)
    message(STATUS "rocMLIR binary cache id: ${MIGRAPHX_ROCMLIR_ID}")
    target_compile_definitions(migraphx_gpu
                               PRIVATE "-DMIGRAPHX_ROCMLIR_ID=\"${MIGRAPHX_ROCMLIR_ID}\"")
    # Make this private to avoid multiple inclusions of LLVM symbols.
    target_link_libraries(migraphx_gpu PRIVATE rocMLIR::rockCompiler)
    # Hide LLVM internals that come from rocMLIR.
    if(NOT WIN32 AND NOT APPLE AND BUILD_SHARED_LIBS)
        target_link_options(migraphx_gpu PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
endif()

if(MIGRAPHX_USE_HIPRTC)
    find_package(hiprtc REQUIRED)
    message(STATUS "MIGraphX is using hipRTC")
    target_compile_definitions(migraphx_gpu PRIVATE -DMIGRAPHX_USE_HIPRTC=1)
    target_link_libraries(migraphx_gpu PUBLIC hiprtc::hiprtc)
else()
    message(STATUS "MIGraphX is using HIP Clang")

    # Get flags needed to compile hip
    include(TargetFlags)
    target_flags(HIP_COMPILER_FLAGS hip::device)

    # Remove cuda arch flags
    string(REGEX REPLACE "--cuda-gpu-arch=[a-z0-9:+-]+ ?" "" HIP_COMPILER_FLAGS "${HIP_COMPILER_FLAGS}")
    string(REGEX REPLACE "--offload-arch=[a-z0-9:+-]+ ?" "" HIP_COMPILER_FLAGS "${HIP_COMPILER_FLAGS}")

    # Skip library paths since hip will incorrectly treat it as a source file
    string(APPEND HIP_COMPILER_FLAGS " ")

    if(WIN32)
        string(REPLACE "\\" "/" HIP_COMPILER_FLAGS "${HIP_COMPILER_FLAGS}")
    endif()
    foreach(_unused RANGE 2)
        string(REGEX REPLACE " /[^ ]+\\.(a|so) " " " HIP_COMPILER_FLAGS "${HIP_COMPILER_FLAGS}")
    endforeach()

    message(STATUS "Hip compiler flags: \"${HIP_COMPILER_FLAGS}\"")
    target_compile_definitions(migraphx_gpu PRIVATE
        -DMIGRAPHX_HIP_COMPILER="${CMAKE_CXX_COMPILER}"
        -DMIGRAPHX_HIP_COMPILER_FLAGS="${HIP_COMPILER_FLAGS}"
    )

    if(DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
        if(WIN32)
            execute_process(COMMAND where ${CMAKE_CXX_COMPILER_LAUNCHER} OUTPUT_VARIABLE MIGRAPHX_HIP_COMPILER_LAUNCHER)
        else()
            execute_process(COMMAND which ${CMAKE_CXX_COMPILER_LAUNCHER} OUTPUT_VARIABLE MIGRAPHX_HIP_COMPILER_LAUNCHER)
        endif()
        string(STRIP "${MIGRAPHX_HIP_COMPILER_LAUNCHER}" MIGRAPHX_HIP_COMPILER_LAUNCHER)
        target_compile_definitions(migraphx_gpu PRIVATE -DMIGRAPHX_HIP_COMPILER_LAUNCHER="${MIGRAPHX_HIP_COMPILER_LAUNCHER}")
    endif()
endif()

target_compile_definitions(migraphx_gpu PUBLIC MIGRAPHX_CXX_COMPILER="${CMAKE_CXX_COMPILER}")

# Check miopen find mode api

include(CheckLibraryExists)
if (MIGRAPHX_USE_MIOPEN)
    get_target_property(MIOPEN_LOCATION MIOpen LOCATION)
    target_compile_definitions(migraphx_gpu PUBLIC MIGRAPHX_USE_MIOPEN=1)
    check_library_exists(MIOpen "miopenHiddenSetConvolutionFindMode" "${MIOPEN_LOCATION}" HAS_FIND_MODE_API)
    check_library_exists(MIOpen "miopenFindSolutions" "${MIOPEN_LOCATION}" HAS_FIND_2_API)
else()
target_compile_definitions(migraphx_gpu PUBLIC MIGRAPHX_USE_MIOPEN=0)
endif()

if(MIGRAPHX_USE_ROCBLAS)
    get_target_property(ROCBLAS_LOCATION roc::rocblas LOCATION)
    target_compile_definitions(migraphx_gpu PUBLIC MIGRAPHX_USE_ROCBLAS=1)
    # Beta API for automated GEMM tuning
    check_library_exists(roc::rocblas "rocblas_gemm_ex_get_solutions" "${ROCBLAS_LOCATION}" HAS_ROCBLAS_TUNING_BETA_FEATURE_API)
else()
    target_compile_definitions(migraphx_gpu PUBLIC MIGRAPHX_USE_ROCBLAS=0)
endif()

if(MIGRAPHX_USE_HIPBLASLT)
    target_compile_definitions(migraphx_gpu PUBLIC MIGRAPHX_USE_HIPBLASLT=1)
else()
    target_compile_definitions(migraphx_gpu PUBLIC MIGRAPHX_USE_HIPBLASLT=0)
endif()

if(MIGRAPHX_USE_MIOPEN)
    set(MIGRAPHX_USE_FIND_2_API "${HAS_FIND_2_API}" CACHE BOOL "")

    if(MIGRAPHX_USE_FIND_2_API)
        check_library_exists(MIOpen "miopenSetFindOptionPreallocatedTensor" "${MIOPEN_LOCATION}" HAS_PREALLOCATION_API)
        if(HAS_PREALLOCATION_API)
            target_compile_definitions(migraphx_gpu PUBLIC -DMIGRAPHX_HAS_FIND_2_API -DMIGRAPHX_PREALLOCATE_MIOPEN_BUFFERS)
        else()
            target_compile_definitions(migraphx_gpu PUBLIC -DMIGRAPHX_HAS_FIND_2_API)
        endif()
        message(STATUS "MIGraphx is using Find-2.0 API of MIOpen")
    else()
        message(STATUS "MIGraphx is using legacy Find API in MIOpen")
    endif()

    if(HAS_FIND_MODE_API)
        target_compile_definitions(migraphx_gpu PUBLIC -DMIGRAPHX_HAS_FIND_MODE_API)
        message(STATUS "MIGraphx is using Find Mode API of MIOpen")
    else()
        message(STATUS "MIOpen does not have find mode api")
    endif()

    target_link_libraries(migraphx_gpu PUBLIC MIOpen)
endif()

if(MIGRAPHX_USE_ROCBLAS)
    if(HAS_ROCBLAS_TUNING_BETA_FEATURE_API)
        target_compile_definitions(migraphx_gpu PUBLIC -DMIGRAPHX_USE_ROCBLAS_TUNING_API -DROCBLAS_BETA_FEATURES_API -DROCBLAS_NO_DEPRECATED_WARNINGS)
        message(STATUS "MIGraphx is using Beta API of rocBLAS")
    else()
        message(STATUS "rocBLAS does not have User Tuning Beta API")
    endif()

    if(HAS_ROCBLAS_FP8_BETA_API)
        target_compile_definitions(migraphx_gpu PUBLIC -DMIGRAPHX_USE_ROCBLAS_FP8_API -DROCBLAS_BETA_FEATURES_API -DROCBLAS_NO_DEPRECATED_WARNINGS)
        message(STATUS "MIGraphX is using Beta API of rocBLAS for FP8 computations")
    else()
        message(STATUS "rocBLAS does not have Fp8 Beta API")
    endif()


    target_link_libraries(migraphx_gpu PUBLIC roc::rocblas)
endif()

if(MIGRAPHX_USE_HIPBLASLT)
    target_link_libraries(migraphx_gpu PUBLIC roc::hipblaslt)
endif()

if(WIN32)
    # Temporary workaround on rocMLIR not exporting correctly libraries it depends on.
    target_link_libraries(migraphx_gpu PRIVATE ntdll)
endif()

target_link_libraries(migraphx_gpu PUBLIC migraphx)
if(NOT MIGRAPHX_USE_MIOPEN AND NOT MIGRAPHX_USE_ROCBLAS)
    target_link_libraries(migraphx_gpu PUBLIC migraphx_device)
else()
    target_link_libraries(migraphx_gpu PRIVATE migraphx_device)
endif()
target_link_libraries(migraphx_gpu PRIVATE $<BUILD_INTERFACE:migraphx_kernels>)

# Link HSA runtime for chiplet query (Linux only)
if(NOT WIN32)
    target_link_libraries(migraphx_gpu PRIVATE hsa-runtime64::hsa-runtime64)
endif()
if(MIGRAPHX_USE_COMPOSABLEKERNEL)
    target_link_libraries(migraphx_gpu PRIVATE composable_kernel::ck_host)
    target_compile_definitions(migraphx_gpu PRIVATE MIGRAPHX_USE_COMPOSABLEKERNEL=1)
endif()

if(MIGRAPHX_USE_AMDMLSS)
    target_link_libraries(migraphx_gpu PRIVATE amdmlss::amdmlss)
    target_compile_definitions(migraphx_gpu PRIVATE MIGRAPHX_USE_AMDMLSS=1)
    if(WIN32)
        add_custom_command(TARGET migraphx_gpu POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:amdmlss::amdmlss>
                    $<TARGET_FILE_DIR:migraphx_gpu>)
        add_custom_command(TARGET migraphx_gpu POST_BUILD
            COMMAND "$<$<OR:$<CONFIG:Debug>,$<CONFIG:RelWithDebInfo>>:${CMAKE_COMMAND};-E;copy_if_different;$<PATH:REPLACE_EXTENSION,LAST_ONLY,$<TARGET_FILE:amdmlss::amdmlss>,.pdb>;$<TARGET_FILE_DIR:migraphx_gpu>>"
            COMMAND_EXPAND_LISTS)
        install(FILES "$<TARGET_FILE:amdmlss::amdmlss>"
             DESTINATION ${CMAKE_INSTALL_BINDIR})
        install(FILES "$<PATH:REPLACE_EXTENSION,LAST_ONLY,$<TARGET_FILE:amdmlss::amdmlss>,.pdb>"
             DESTINATION ${CMAKE_INSTALL_BINDIR} OPTIONAL)
    endif()
endif()

add_subdirectory(driver)
add_subdirectory(hiprtc)

rocm_install_targets(
    PRIVATE
    TARGETS migraphx_gpu migraphx_device compile_for_gpu
    INCLUDE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

