cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(sgl_kernel)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT} REQUIRED)

execute_process(
    COMMAND ${Python_EXECUTABLE}
            -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_PY_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS ${TORCH_PY_PREFIX})
list(APPEND CMAKE_PREFIX_PATH ${TORCH_PY_PREFIX}/Torch)
find_package(Torch REQUIRED)

include_directories(
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_INSTALL_PREFIX}/include
    ${Python_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# Platform-specific library directory
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(PLAT_LIB_DIR "/usr/lib/x86_64-linux-gnu")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(PLAT_LIB_DIR "/usr/lib/aarch64-linux-gnu")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64le|ppc64")
    set(PLAT_LIB_DIR "/usr/lib/powerpc64le-linux-gnu")
else()
    set(PLAT_LIB_DIR "/usr/lib/${CMAKE_SYSTEM_PROCESSOR}-linux-gnu")
endif()
link_directories(${PLAT_LIB_DIR})

# Conda library path support
if(DEFINED ENV{CONDA_PREFIX})
    set(CONDA_LIB_DIR "$ENV{CONDA_PREFIX}/lib")
    message(STATUS "Using Conda lib dir: ${CONDA_LIB_DIR}")
    link_directories(${CONDA_LIB_DIR})
    set(CONDA_INCLUDE_DIR "$ENV{CONDA_PREFIX}/include")
    include_directories(${CONDA_INCLUDE_DIR})

    # Look for libnuma in Conda's lib directory
    find_library(NUMA_LIB numa HINTS "${CONDA_LIB_DIR}")
    if(NUMA_LIB)
        message(STATUS "Found libnuma: ${NUMA_LIB}")
    else()
        message(FATAL_ERROR "libnuma not found in Conda environment at ${CONDA_LIB_DIR}\n"
                            "Please install it using: conda install libnuma numactl\n")
    endif()
else()
    if(DEFINED ENV{VIRTUAL_ENV})
        set(VENV_LIB_DIR "$ENV{VIRTUAL_ENV}/lib")
        message(STATUS "Using venv lib dir: ${VENV_LIB_DIR}")
        link_directories(${VENV_LIB_DIR})
        set(VENV_INCLUDE_DIR "$ENV{VIRTUAL_ENV}/include")
        include_directories(${VENV_INCLUDE_DIR})
    endif()
    # Look for libnuma in system env paths
    find_library(NUMA_LIB numa)
    if(NUMA_LIB)
        message(STATUS "Found libnuma: ${NUMA_LIB}")
    else()
        message(FATAL_ERROR "libnuma not found in system environment\n"
                            "Please install it using: apt-get install libnuma numactl\n")
    endif()
endif()

file(GLOB_RECURSE SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
# Exclude kupl_async_kunpeng.cpp from common_ops (it's a separate module)
list(FILTER SOURCES EXCLUDE REGEX "kupl_async_kunpeng\\.cpp$")

if(NOT DEFINED ENV{SGLANG_CPU_FP8_CVT_FTZ})
    set(ENV{SGLANG_CPU_FP8_CVT_FTZ} "1")
endif()

if("$ENV{SGLANG_CPU_FP8_CVT_FTZ}" STREQUAL "1")
    message(STATUS "Enabling macro: SGLANG_CPU_FP8_CVT_FTZ")
    add_compile_definitions(SGLANG_CPU_FP8_CVT_FTZ)
endif()

if("$ENV{SGLANG_KUNPENG_DEBUG_EXPERT_LOAD}" STREQUAL "1")
    message(STATUS "Enabling macro: SGLANG_KUNPENG_DEBUG_EXPERT_LOAD")
    add_compile_definitions(SGLANG_KUNPENG_DEBUG_EXPERT_LOAD)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_compile_options(
        -O3
        -Wno-unknown-pragmas
        -march=armv8.2-a+sve+sve2+fp16+bf16
        -fopenmp
    )
else()
    add_compile_options(
        -O3
        -Wno-unknown-pragmas
        -march=native
        -fopenmp
    )
endif()
add_compile_options(-Wno-unused-value)
add_compile_options(-Wno-vla-cxx-extension)

find_library(TORCH_PYTHON_LIB torch_python
    PATHS ${TORCH_INSTALL_PREFIX}/lib
    NO_DEFAULT_PATH)
if(NOT TORCH_PYTHON_LIB)
    message(FATAL_ERROR "libtorch_python not found in ${TORCH_INSTALL_PREFIX}/lib")
endif()

set(KUTACC_LIB "$ENV{KUTACC_LIB}/libkutacc.so")
set(KUTACC_INCLUDE "$ENV{KUTACC_INCLUDE}")
# Compile GraphOp adapters into the rank's existing common_ops module.
set(QWEN_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpu_kunpeng/qwen4")
file(GLOB QWEN_FUSED_SOURCES CONFIGURE_DEPENDS "${QWEN_KERNEL_DIR}/*/*.cpp")
# Older SDKs can still build the existing DeepSeek and Qwen3.8 paths.
foreach(header IN ITEMS kutacc_hc_tiles.h kutacc_moe_merge.h kutacc_conv_verify.h kutacc_shared_expert.h)
    if(NOT EXISTS "${KUTACC_INCLUDE}/${header}")
        list(REMOVE_ITEM SOURCES ${QWEN_FUSED_SOURCES})
        set(QWEN_FUSED_SOURCES "")
        break()
    endif()
endforeach()

if(SKBUILD_SABI_VERSION)
    Python_add_library(common_ops MODULE USE_SABI ${SKBUILD_SABI_VERSION} WITH_SOABI ${SOURCES})
else()
    Python_add_library(common_ops MODULE WITH_SOABI ${SOURCES})
endif()
# "kupl" links libkupl for Graph::submit/wait (graph_async.cpp): the async
# graph run is dispatched to a kupl worker executor without the GIL.
target_link_libraries(common_ops PRIVATE ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIB} ${NUMA_LIB} ${KUTACC_LIB} kupl)
target_include_directories(common_ops PRIVATE ${TORCH_INCLUDE_DIRS} ${KUTACC_INCLUDE})

install(TARGETS common_ops
    LIBRARY DESTINATION sgl_kernel
)

# === pg_helper: standalone pybind11 module for ProcessGroup pointer extraction ===
# This module bypasses the torch dispatcher schema (which does not support
# ProcessGroup as a parameter type) by using pybind11 directly.
set(PG_HELPER_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../pg_helper/pg_helper.cpp")
Python_add_library(pg_helper MODULE WITH_SOABI ${PG_HELPER_SOURCES})
target_link_libraries(pg_helper PRIVATE 
    ${TORCH_LIBRARIES}
)
target_include_directories(pg_helper PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_INSTALL_PREFIX}/include
    ${Python_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)

install(TARGETS pg_helper
    LIBRARY DESTINATION sgl_kernel
)

# === kupl_async: pybind11 module for async task submission to KUPL executor ===
set(KUPL_ASYNC_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/cpu_kunpeng/async/kupl_async_kunpeng.cpp")
Python_add_library(kupl_async MODULE WITH_SOABI ${KUPL_ASYNC_SOURCES})
set_target_properties(kupl_async PROPERTIES OUTPUT_NAME "_kupl_async")
target_link_libraries(kupl_async PRIVATE
    ${TORCH_LIBRARIES}
    kupl
)
target_include_directories(kupl_async PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_INSTALL_PREFIX}/include
    ${Python_INCLUDE_DIRS}
    ${KUTACC_INCLUDE}
)

install(TARGETS kupl_async
    LIBRARY DESTINATION sgl_kernel
)


# Native Qwen primitives expose C entry points to the common GraphOpRegistry.
# Keep the validated vector-length-agnostic Qwen kernels; no separate graph executor.
file(GLOB QWEN_NATIVE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/cpu_kunpeng/qwen/*.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/cpu_kunpeng/qwen4/*.cpp")
set_source_files_properties(${QWEN_NATIVE_SOURCES}
    PROPERTIES COMPILE_OPTIONS "-fvisibility=default")
set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_kunpeng/graph/registered_graph_aten.cpp
    PROPERTIES COMPILE_OPTIONS "-fvisibility=default;-msve-vector-bits=512")
set_property(SOURCE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_kunpeng/adapters/tensor_ops.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_kunpeng/qwen/qwen_conv_window_product.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")

# Separate DSO: installing the allocator is explicit and scoped to forward.
add_library(scoped_hbw_allocator SHARED ../cpu_hbw/scoped_hbw_allocator.cpp)
target_include_directories(scoped_hbw_allocator PRIVATE ${TORCH_INCLUDE_DIRS})
target_link_libraries(scoped_hbw_allocator PRIVATE ${TORCH_LIBRARIES})
set_target_properties(scoped_hbw_allocator PROPERTIES CXX_VISIBILITY_PRESET default)
install(TARGETS scoped_hbw_allocator LIBRARY DESTINATION sgl_kernel)

# Clang's streaming-compatible SME memcpy/memset helpers live in compiler-rt.
# Keep C++ unwinding on the existing libgcc ABI; this changes linking only.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64"
   AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_link_options(common_ops PRIVATE --rtlib=compiler-rt --unwindlib=libgcc)
endif()

include(cmake/kunpeng_kutacc_compat.cmake)

if(QWEN_FUSED_SOURCES)
    set_source_files_properties(${QWEN_FUSED_SOURCES} PROPERTIES COMPILE_OPTIONS
        "-std=c++20;-march=armv8.2-a+sve+sve2+fp16+bf16+i8mm+sme;-mcpu=native;-msve-vector-bits=512;-Wno-undefined-arm-za;-Wno-undefined-arm-streaming;-fno-fast-math;-ffp-contract=off;-fvisibility=hidden")
    set(QWEN_TABLE_DIR "${CMAKE_CURRENT_BINARY_DIR}/qwen_tables")
    add_custom_command(OUTPUT "${QWEN_TABLE_DIR}/bf.inc" "${QWEN_TABLE_DIR}/fp.inc" "${QWEN_TABLE_DIR}/tree.inc"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${QWEN_TABLE_DIR}"
        COMMAND "${Python_EXECUTABLE}" "${QWEN_KERNEL_DIR}/generate_sigmoid.py" "${QWEN_TABLE_DIR}"
        COMMAND "${Python_EXECUTABLE}" "${QWEN_KERNEL_DIR}/resolve_sum_tree.py" "${QWEN_TABLE_DIR}"
        DEPENDS "${QWEN_KERNEL_DIR}/generate_sigmoid.py" "${QWEN_KERNEL_DIR}/resolve_sum_tree.py"
        VERBATIM)
    target_sources(common_ops PRIVATE "${QWEN_TABLE_DIR}/bf.inc" "${QWEN_TABLE_DIR}/fp.inc" "${QWEN_TABLE_DIR}/tree.inc")
    target_include_directories(common_ops PRIVATE "${QWEN_TABLE_DIR}")
endif()
