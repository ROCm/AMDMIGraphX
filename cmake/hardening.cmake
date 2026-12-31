#####################################################################################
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
#####################################################################################
# Linux exploit-mitigation compiler and linker flags (SEC-00802 / SEC-00469)

include(CheckCCompilerFlag)
include(CheckCXXCompilerFlag)

option(MIGRAPHX_ENABLE_HARDENING "Enable Linux exploit-mitigation compiler and linker flags" ON)
option(MIGRAPHX_ENABLE_CET "Enable Intel CET (-fcf-protection=full) when hardening is enabled" OFF)

# Adds a hardening flag for C and C++, optionally limited to the given configs.
#
# HIP offload compiles one invocation for the host and the device, and the
# device compiler (amdgcn) rejects host-only flags such as stack-clash
# protection. Prefer -Xarch_host so the flag stays on the host pass. The bare
# flag is only used when the compiler cannot do HIP offload at all (e.g. GCC),
# since the ordinary probes never exercise the device pass.
function(migraphx_add_hardening_option flag)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "CONFIGS")
    string(MAKE_C_IDENTIFIER "${flag}" flag_id)

    set(wrap_begin "")
    set(wrap_end "")
    if(arg_CONFIGS)
        # Use a generator expression so multi-config generators, where
        # CMAKE_BUILD_TYPE is empty, are handled as well.
        set(config_exprs)
        foreach(config IN LISTS arg_CONFIGS)
            list(APPEND config_exprs "$<CONFIG:${config}>")
        endforeach()
        string(REPLACE ";" "," config_exprs "${config_exprs}")
        set(wrap_begin "$<$<OR:${config_exprs}>:")
        set(wrap_end ">")
    endif()

    check_cxx_compiler_flag("-Xarch_host ${flag}" MIGRAPHX_HARDEN_CXX_HOST_${flag_id})
    check_c_compiler_flag("-Xarch_host ${flag}" MIGRAPHX_HARDEN_C_HOST_${flag_id})
    if(MIGRAPHX_HARDEN_CXX_HOST_${flag_id} AND MIGRAPHX_HARDEN_C_HOST_${flag_id})
        # SHELL: keeps the pair together; otherwise CMake de-duplicates the
        # repeated -Xarch_host and the later flags would lose it.
        add_compile_options("${wrap_begin}SHELL:-Xarch_host ${flag}${wrap_end}")
        return()
    endif()

    if(MIGRAPHX_HARDEN_HAS_HIP_OFFLOAD)
        message(STATUS "Skipping ${flag}: compiler supports HIP offload but not -Xarch_host")
        return()
    endif()

    check_cxx_compiler_flag("${flag}" MIGRAPHX_HARDEN_CXX_${flag_id})
    check_c_compiler_flag("${flag}" MIGRAPHX_HARDEN_C_${flag_id})
    if(MIGRAPHX_HARDEN_CXX_${flag_id} AND MIGRAPHX_HARDEN_C_${flag_id})
        add_compile_options("${wrap_begin}${flag}${wrap_end}")
    elseif(MIGRAPHX_HARDEN_CXX_${flag_id})
        add_compile_options("${wrap_begin}$<$<COMPILE_LANGUAGE:CXX>:${flag}>${wrap_end}")
    elseif(MIGRAPHX_HARDEN_C_${flag_id})
        add_compile_options("${wrap_begin}$<$<COMPILE_LANGUAGE:C>:${flag}>${wrap_end}")
    endif()
endfunction()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND MIGRAPHX_ENABLE_HARDENING)
    message(STATUS "Linux build hardening enabled")

    check_cxx_compiler_flag("--cuda-host-only -x hip" MIGRAPHX_HARDEN_HAS_HIP_OFFLOAD)

    migraphx_add_hardening_option("-fstack-protector-strong")
    migraphx_add_hardening_option("-Wformat-security")
    migraphx_add_hardening_option("-fstack-clash-protection")

    # glibc warns that _FORTIFY_SOURCE needs optimization, and -Werror turns
    # that into a failed build for Debug and for an empty build type.
    migraphx_add_hardening_option("-D_FORTIFY_SOURCE=2" CONFIGS Release RelWithDebInfo MinSizeRel)

    if(MIGRAPHX_ENABLE_CET)
        migraphx_add_hardening_option("-fcf-protection=full")
    endif()

    check_cxx_compiler_flag("-Wl,-z,relro" MIGRAPHX_HAS_RELRO)
    check_cxx_compiler_flag("-Wl,-z,now" MIGRAPHX_HAS_BIND_NOW)
    if(MIGRAPHX_HAS_RELRO AND MIGRAPHX_HAS_BIND_NOW)
        add_link_options(-Wl,-z,relro -Wl,-z,now)
    endif()

    # -pie is for executables. Shared libraries are already position-independent.
    check_cxx_compiler_flag("-pie" MIGRAPHX_HAS_PIE)
    if(MIGRAPHX_HAS_PIE)
        string(APPEND CMAKE_EXE_LINKER_FLAGS " -pie")
    endif()
endif()
