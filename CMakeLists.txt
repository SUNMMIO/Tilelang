# Learn a lot from the MLC - LLM Project
# https://github.com/mlc-ai/mlc-llm/blob/main/CMakeLists.txt

cmake_minimum_required(VERSION 3.26)
project(TILE_LANG-MESH C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(ExternalProject)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND "$ENV{CIBUILDWHEEL}")
  # Warning came from tvm submodule
  string(APPEND CMAKE_CXX_FLAGS " -Wno-dangling-reference")
endif()

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

option(
  TILELANG_UPDATE_SUBMODULES
  "Run `git submodule update --init --recursive` during CMake configure."
  ON
)

option(
  TILELANG_BUILD_CPP_TESTS
  "Build repo-local C++ unit tests under testing/cpp."
  OFF
)

if(
  TILELANG_UPDATE_SUBMODULES
  AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.gitmodules"
  AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git"
)
  find_package(Git QUIET)
  if(Git_FOUND)
    execute_process(
      COMMAND ${GIT_EXECUTABLE} submodule update --init --recursive
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      RESULT_VARIABLE TILELANG_GIT_SUBMODULE_RESULT
    )
    if(NOT TILELANG_GIT_SUBMODULE_RESULT EQUAL 0)
      message(
        FATAL_ERROR
          "Failed to initialize git submodules. Please run "
          "`git submodule update --init --recursive` and re-run CMake."
      )
    endif()
  else()
    message(
      FATAL_ERROR
        "Git is required to initialize TileLang submodules. "
        "Please install git or fetch the submodules manually."
    )
  endif()
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/tvm/CMakeLists.txt")
  message(
    FATAL_ERROR
      "Missing required submodules under 3rdparty. Please run "
      "`git submodule update --init --recursive` and re-run CMake."
  )
endif()

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  message(STATUS "Using ccache: ${CCACHE_PROGRAM} with base_dir=${CMAKE_SOURCE_DIR}")
  if(APPLE)
    # Passing configs like `ccache base_dir=/xxx cc ...` is supported
    # (likely) since ccache 4.x, which has been provided by homebrew.
    # Our Linux builder image (manylinux2014 & manylinux_2_28) still
    # provides ccache 3.x and do not support this form.
    # `cibuildwheel` uses fixed folder on Linux (`/project`) as working directory,
    # so cache would work without setting `base_dir`.
    set(CCACHE_PROGRAM "${CCACHE_PROGRAM};base_dir=${CMAKE_SOURCE_DIR}")
  endif()
  set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "C compiler launcher")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "CXX compiler launcher")
  set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "CUDA compiler launcher")
else()
  find_program(SCCACHE_PROGRAM sccache)
  if(SCCACHE_PROGRAM)
    message(STATUS "Using sccache: ${SCCACHE_PROGRAM}")
    set(CMAKE_C_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}" CACHE STRING "C compiler launcher")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}" CACHE STRING "CXX compiler launcher")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}" CACHE STRING "CUDA compiler launcher")
  endif()
endif()

# Configs
set(TILELANG_BACKENDS CUDA ROCM METAL SUNMMIO)

set(TILELANG_BACKEND_DOC_CUDA "Enable CUDA backend (ON/OFF/or CUDA SDK path)")
set(TILELANG_BACKEND_DOC_ROCM "Enable ROCm backend (ON/OFF/or ROCm SDK path)")
set(TILELANG_BACKEND_DOC_METAL "Enable Metal backend")
set(TILELANG_BACKEND_DOC_SUNMMIO "Enable Sunmmio backend and embedded NPU-IR integration")

# TVM's config.cmake redefines USE_* options later, so we cache the user's choice
# (including explicit -DUSE_XXX arguments) before we include TVM and restore it
# afterwards.

macro(tilelang_define_backend_option BACKEND)
  set(_backend_var "USE_${BACKEND}")
  set(_doc "${TILELANG_BACKEND_DOC_${BACKEND}}")
  set(_user_override_var "TILELANG_USER_OVERRIDE_${_backend_var}")

  set(_user_override OFF)
  if(DEFINED ${_user_override_var})
    set(_user_override "${${_user_override_var}}")
  endif()

  if(DEFINED CACHE{${_backend_var}})
    get_property(_cache_type CACHE ${_backend_var} PROPERTY TYPE)
    if(_cache_type STREQUAL "UNINITIALIZED")
      set(_user_override ON)
    endif()
  endif()

  set(_default OFF)
  if(BACKEND STREQUAL "SUNMMIO")
    set(_default ON)
  endif()
  if(DEFINED ${_backend_var})
    set(_default "${${_backend_var}}")
  endif()

  option(${_backend_var} "${_doc}" "${_default}")
  # Remember if the user explicitly set this option so that later logic
  # won't auto-toggle backends they configured on the command line.
  set(${_user_override_var} ${_user_override} CACHE INTERNAL
    "User explicitly set ${_backend_var} during configuration" FORCE)
  set(TILELANG_OPTION_${_backend_var} "${${_backend_var}}")
endmacro()

foreach(BACKEND IN LISTS TILELANG_BACKENDS)
  tilelang_define_backend_option(${BACKEND})
endforeach()

if(NOT TILELANG_USER_OVERRIDE_USE_SUNMMIO)
  if($ENV{USE_SUNMMIO})
    set(USE_SUNMMIO ON)
    set(TILELANG_OPTION_USE_SUNMMIO ON)
  elseif(DEFINED ENV{USE_SUNMMIO} AND NOT $ENV{USE_SUNMMIO})
    set(USE_SUNMMIO OFF)
    set(TILELANG_OPTION_USE_SUNMMIO OFF)
  endif()
endif()

set(PREBUILD_CYTHON ON)

# CUDA stub libraries (cuda/cudart/nvrtc) are used to build wheels that can run
# across different CUDA Toolkit major versions and/or on CPU-only machines by
# avoiding hard DT_NEEDED dependencies on versioned CUDA SONAMEs.
#
# These stubs are currently POSIX-only (dlopen/dlsym via <dlfcn.h>).
if(WIN32 AND NOT CYGWIN)
  set(_TILELANG_USE_CUDA_STUBS_DEFAULT OFF)
else()
  set(_TILELANG_USE_CUDA_STUBS_DEFAULT ON)
endif()
option(TILELANG_USE_CUDA_STUBS
       "Use POSIX dlopen-based CUDA stub libraries (cuda/cudart/nvrtc) for portable wheels"
       ${_TILELANG_USE_CUDA_STUBS_DEFAULT})
unset(_TILELANG_USE_CUDA_STUBS_DEFAULT)
# Configs end

include(cmake/load_tvm.cmake)

# --- Sunmmio / NPU-IR Integration ---
if(USE_SUNMMIO)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/NPU-IR/CMakeLists.txt")
    message(STATUS "Sunmmio backend enabled with embedded NPU-IR integration.")

    set(
      TILELANG_NPUIR_BINARY_DIR
      "${CMAKE_CURRENT_BINARY_DIR}/3rdparty/NPU-IR"
      CACHE PATH "Binary directory for the embedded NPU-IR build"
    )

    if(NPUIR_USE_LLVM_INSTALL_DIR)
      # Import MLIR in this scope so TileLang can use its headers and targets.
      set(LLVM_DIR "${NPUIR_USE_LLVM_INSTALL_DIR}/lib/cmake/llvm")
      set(MLIR_DIR "${NPUIR_USE_LLVM_INSTALL_DIR}/lib/cmake/mlir")
      find_package(MLIR REQUIRED CONFIG PATHS "${MLIR_DIR}" NO_DEFAULT_PATH)
    endif()

    if(NOT NPUIR_USE_LLVM_INSTALL_DIR)
    # In-place fix for NPU-IR's LLVM/MLIR build issues
    # 1. Provide LLVM/MLIR tablegen binaries
    set(LLVM_TABLEGEN_EXE llvm-tblgen CACHE FILEPATH "Path to llvm-tblgen")
    set(MLIR_TABLEGEN_EXE mlir-tblgen CACHE FILEPATH "Path to mlir-tblgen")

    # 2. Determine LLVM Project Directory
    if(NPUIR_USE_LLVM_SOURCE_DIR)
      set(LLVM_PROJECT_DIR "${NPUIR_USE_LLVM_SOURCE_DIR}")
      message(STATUS "NPU-IR using external LLVM source: ${LLVM_PROJECT_DIR}")
    else()
      set(LLVM_PROJECT_DIR "${TILELANG_NPUIR_BINARY_DIR}/llvm-project")
      if(EXISTS "${LLVM_PROJECT_DIR}/llvm/CMakeLists.txt")
        set(
          NPUIR_USE_LLVM_SOURCE_DIR
          "${LLVM_PROJECT_DIR}"
          CACHE PATH "Path to a cached llvm-project checkout for the embedded NPU-IR build"
          FORCE
        )
        message(STATUS "Using cached NPU-IR LLVM sources from ${NPUIR_USE_LLVM_SOURCE_DIR}")
      else()
        message(STATUS "No cached NPU-IR LLVM sources found at ${LLVM_PROJECT_DIR}; NPU-IR will manage the checkout")
      endif()
    endif()

    set(LLVM_PROJECT_BUILD_DIR "${TILELANG_NPUIR_BINARY_DIR}/llvm-project-build")

    # 3. Preemptively set include directories and module paths
    set(MLIR_INCLUDE_DIRS
      "${LLVM_PROJECT_DIR}/mlir/include"
      "${LLVM_PROJECT_BUILD_DIR}/tools/mlir/include"
      CACHE PATH "MLIR include directories" FORCE
    )
    set(LLVM_INCLUDE_DIRS
      "${LLVM_PROJECT_DIR}/llvm/include"
      "${LLVM_PROJECT_BUILD_DIR}/include"
      CACHE PATH "LLVM include directories" FORCE
    )

    list(APPEND CMAKE_MODULE_PATH "${LLVM_PROJECT_DIR}/llvm/cmake/modules")
    list(APPEND CMAKE_MODULE_PATH "${LLVM_PROJECT_DIR}/mlir/cmake/modules")

    # 4. Mock find_package to bypass NPU-IR's MLIR/LLVM checks
    # This macro will intercept find_package calls for MLIR and LLVM
    macro(find_package)
      set(_find_args "${ARGN}")
      list(GET _find_args 0 _pkg_name)
      if(_pkg_name STREQUAL "MLIR" OR _pkg_name STREQUAL "LLVM")
        set(${_pkg_name}_FOUND ON PARENT_SCOPE)
        set(${_pkg_name}_FOUND ON) # Also set in current scope for immediate use
        message(STATUS "Mocking find_package(${_pkg_name}) to bypass NPU-IR check")
      else()
        _find_package(${ARGN})
      endif()
    endmacro()

    # Pre-set the variables NPU-IR expects from find_package
    set(MLIR_FOUND ON CACHE INTERNAL "")
    set(LLVM_FOUND ON CACHE INTERNAL "")
    set(MLIR_INCLUDE_DIRS
      "${LLVM_PROJECT_DIR}/mlir/include"
      "${LLVM_PROJECT_BUILD_DIR}/tools/mlir/include"
      CACHE PATH "" FORCE
    )
    set(LLVM_INCLUDE_DIRS
      "${LLVM_PROJECT_DIR}/llvm/include"
      "${LLVM_PROJECT_BUILD_DIR}/include"
      CACHE PATH "" FORCE
    )
    endif()

    add_subdirectory(3rdparty/NPU-IR "${TILELANG_NPUIR_BINARY_DIR}" EXCLUDE_FROM_ALL)
    list(APPEND TILE_LANG_INCLUDES
      ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/NPU-IR/include
      ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/NPU-IR/third_party/sucomm/include
    )
    # Generated headers (e.g., from TableGen) will be in the binary directory
    list(APPEND TILE_LANG_INCLUDES ${TILELANG_NPUIR_BINARY_DIR}/include)
    list(APPEND TILE_LANG_INCLUDES ${MLIR_INCLUDE_DIRS})
    list(APPEND TILE_LANG_INCLUDES ${LLVM_INCLUDE_DIRS})
  else()
    message(FATAL_ERROR "USE_SUNMMIO=ON requires 3rdparty/NPU-IR. Please initialize submodules or provide an NPU-IR SDK.")
  endif()
endif()


if(EXISTS ${TVM_SOURCE}/cmake/config.cmake)
  include(${TVM_SOURCE}/cmake/config.cmake)
else()
  message(FATAL_ERROR "Nor tvm provided or submodule checkout-ed.")
endif()
# Re-apply TileLang's preferred backend settings after TVM's config may have
# overridden the USE_* cache entries.
foreach(BACKEND IN LISTS TILELANG_BACKENDS)
  set(_backend_var "USE_${BACKEND}")
  set(_doc "${TILELANG_BACKEND_DOC_${BACKEND}}")
  set(${_backend_var} ${TILELANG_OPTION_${_backend_var}} CACHE STRING "${_doc}" FORCE)
  set(${_backend_var} ${TILELANG_OPTION_${_backend_var}})
endforeach()

# Include directories for TileLang
list(INSERT TILE_LANG_INCLUDES 0 ${TVM_INCLUDES})

# Collect source files
file(GLOB TILE_LANG_SRCS CONFIGURE_DEPENDS
  src/*.cc
  src/analysis/*.cc
  src/layout/*.cc
  src/tileview/*.cc
  src/transform/*.cc
  src/transform/sunmmio_pipeline_planning/*.cc
  src/transform/sunmmio_tile_loop_fusion/*.cc
  src/transform/common/*.cc
  src/op/*.cc
  src/target/sunmmio/cost_model.cc
  src/target/utils.cc
  src/target/sunmmio_utils.cc
  src/target/codegen_c_host.cc
  src/target/codegen_cpp.cc
  src/target/rt_mod_cpp.cc
  # intrin_rule doesn't have system dependency
  src/target/intrin_rule*.cc
)

# The ILP passes and their solver are part of the Sunmmio backend. Keep them out
# of backend-disabled builds so a regular TileLang build does not require HiGHS.
set(TILELANG_SUNMMIO_ILP_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/transform/inject_sunmmio_pipeline_ilp.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/transform/sunmmio_pipeline_planning_ilp.cc"
)
list(REMOVE_ITEM TILE_LANG_SRCS ${TILELANG_SUNMMIO_ILP_SRCS})

if(USE_SUNMMIO)
  list(APPEND TILE_LANG_SRCS ${TILELANG_SUNMMIO_ILP_SRCS})

  set(TILELANG_HIGHS_INSTALL_DIR
      "${CMAKE_CURRENT_BINARY_DIR}/3rdparty/highs-install"
      CACHE PATH "Install prefix for the vendored HiGHS build")
  set(TILELANG_HIGHS_SOURCE_DIR
      "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/highs"
      CACHE PATH "Source directory for the vendored HiGHS submodule")
  set(TILELANG_HIGHS_INCLUDE_DIR
      "${TILELANG_HIGHS_INSTALL_DIR}/include")
  set(TILELANG_HIGHS_LIBRARY
      "${TILELANG_HIGHS_INSTALL_DIR}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}highs${CMAKE_STATIC_LIBRARY_SUFFIX}")

  if(NOT EXISTS "${TILELANG_HIGHS_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
      "HiGHS source is missing. Please run `git submodule update --init --recursive` "
      "to fetch 3rdparty/highs.")
  endif()

  # HiGHS is an implementation detail of libtilelang. Static linking keeps the
  # installed package self-contained and avoids exposing a HiGHS SONAME/ABI.
  ExternalProject_Add(tilelang_highs
    SOURCE_DIR "${TILELANG_HIGHS_SOURCE_DIR}"
    CMAKE_ARGS
      -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
      -DCMAKE_INSTALL_PREFIX=${TILELANG_HIGHS_INSTALL_DIR}
      -DCMAKE_INSTALL_LIBDIR=lib
      -DBUILD_SHARED_LIBS=OFF
      -DBUILD_CXX_EXE=OFF
      -DBUILD_EXAMPLES=OFF
      -DBUILD_TESTING=OFF
      -DZLIB=OFF
    BUILD_BYPRODUCTS
      "${TILELANG_HIGHS_LIBRARY}"
    UPDATE_DISCONNECTED TRUE
    INSTALL_DIR "${TILELANG_HIGHS_INSTALL_DIR}"
  )

  if(NOT EXISTS "${TILELANG_HIGHS_INCLUDE_DIR}/highs/Highs.h")
    message(STATUS "TileLang: HiGHS headers will be installed to ${TILELANG_HIGHS_INSTALL_DIR}")
  endif()
  list(APPEND TILE_LANG_INCLUDES ${TILELANG_HIGHS_INCLUDE_DIR})
  list(APPEND TILE_LANG_INCLUDES ${TILELANG_HIGHS_INCLUDE_DIR}/highs)

  file(GLOB TILE_LANG_SUNMMIO_SRCS
    src/target/sunmmio/codegen_sunmmio.cc
    src/target/sunmmio/codegen_sunmmio_dist.cc
    src/target/sunmmio/sunmmio_codegen_tiles_loop.cc
    src/target/sunmmio/sunmmio_mlir_builder.cc
    src/target/sunmmio/sunmmio_mlir_context.cc
    src/target/sunmmio/sunmmio_mlir_type.cc
    src/target/sunmmio/sunmmio_mlir_function.cc
    src/target/sunmmio/sunmmio_mlir_expr.cc
    src/target/sunmmio/sunmmio_mlir_memory.cc
    src/target/sunmmio/sunmmio_mlir_tile_op.cc
    src/target/sunmmio/sunmmio_mlir_call.cc
    src/target/sunmmio/sunmmio_mlir_dist.cc
    src/target/sunmmio/sunmmio_sucomm.cc
    src/target/sunmmio/rt_mod_sunmmio.cc
    src/target/sunmmio/resolve_sunmmio_unit.cc
  )
  list(APPEND TILE_LANG_SRCS ${TILE_LANG_SUNMMIO_SRCS})
endif()

# Always include CPU-safe runtime helpers
list(APPEND TILE_LANG_SRCS
  src/runtime/error_helpers.cc
)

# Track if the user explicitly selected a backend via cache options.
set(TILELANG_BACKEND_USER_SELECTED OFF)
foreach(BACKEND IN LISTS TILELANG_BACKENDS)
  set(_backend_var "USE_${BACKEND}")
  set(_override_var "TILELANG_USER_OVERRIDE_${_backend_var}")
  if(${_backend_var} OR ${_override_var})
    set(TILELANG_BACKEND_USER_SELECTED ON)
  endif()
endforeach()

# Only auto-select a backend when the user didn't specify one explicitly.
if(NOT TILELANG_BACKEND_USER_SELECTED)
  if($ENV{USE_METAL})
    set(USE_METAL ON)
  elseif(APPLE)
    message(STATUS "Enable Metal support by default.")
    set(USE_METAL ON)
  elseif($ENV{USE_ROCM})
    set(USE_ROCM ON)
  else()
    if($ENV{USE_CUDA})
      set(USE_CUDA ON)
    elseif(DEFINED ENV{USE_CUDA} AND NOT $ENV{USE_CUDA})
      # Build CPU-only when we explicitly disable CUDA
      set(USE_CUDA OFF)
    else()
      message(STATUS "Enable CUDA support by default.")
      set(USE_CUDA ON)
    endif()
  endif()
endif()

if(USE_METAL)
  file(GLOB TILE_LANG_METAL_SRCS
    src/target/rt_mod_metal.cc
  )
  list(APPEND TILE_LANG_SRCS ${TILE_LANG_METAL_SRCS})
  # FIXME: CIBW failed with backtrace, why???
  set(TVM_FFI_USE_LIBBACKTRACE OFF)
elseif(USE_ROCM)
  set(CMAKE_HIP_STANDARD 17)
  include(${TVM_SOURCE}/cmake/utils/FindROCM.cmake)
  find_rocm(${USE_ROCM})
  add_compile_definitions(__HIP_PLATFORM_AMD__ __HIP_PLATFORM_HCC__=1)

  file(GLOB TILE_LANG_HIP_SRCS
    src/target/codegen_hip.cc
    src/target/rt_mod_hip.cc
  )
  list(APPEND TILE_LANG_SRCS ${TILE_LANG_HIP_SRCS})
  list(APPEND TILE_LANG_INCLUDES ${ROCM_INCLUDE_DIRS})
elseif(USE_CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_COMPILER "${CUDAToolkit_BIN_DIR}/nvcc")
  add_compile_definitions("CUDA_MAJOR_VERSION=${CUDAToolkit_VERSION_MAJOR}")

  # Set `USE_CUDA=/usr/local/cuda-x.y`
  cmake_path(GET CUDAToolkit_BIN_DIR PARENT_PATH USE_CUDA)

  if(TILELANG_USE_CUDA_STUBS)
    if(WIN32 AND NOT CYGWIN)
      message(FATAL_ERROR "TILELANG_USE_CUDA_STUBS=ON is not supported on Windows. "
                          "Please configure with -DTILELANG_USE_CUDA_STUBS=OFF.")
    endif()

    # ============================================================================
    # CUDA Driver Stub Library (libcuda_stub.so)
    # ============================================================================
    # This library provides drop-in replacements for CUDA driver API functions.
    # Instead of linking directly against libcuda.so (which would fail on
    # CPU-only machines), we link against this stub which loads libcuda.so
    # lazily at runtime on first API call.
    #
    # The stub exports global C functions matching the CUDA driver API:
    #   - cuModuleLoadData, cuLaunchKernel, cuMemsetD32_v2, etc.
    # These can be called directly without any wrapper macros.
    # ============================================================================
    add_library(cuda_stub SHARED src/target/stubs/cuda.cc)
    target_include_directories(cuda_stub PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    # Export symbols with visibility="default" when building
    target_compile_definitions(cuda_stub PRIVATE TILELANG_CUDA_STUB_EXPORTS)
    # Use dlopen/dlsym for runtime library loading
    target_link_libraries(cuda_stub PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(cuda_stub PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      # Use consistent naming
      OUTPUT_NAME "cuda_stub"
    )

    # ============================================================================
    # CUDA Runtime Stub Library (libcudart_stub.so)
    # ============================================================================
    # libcudart's SONAME includes its major version (e.g. libcudart.so.11.0 / .12 / .13).
    # Link against this stub instead of the real libcudart so a single wheel can
    # run in environments that provide different libcudart major versions.
    #
    # The stub exports a minimal set of CUDA Runtime API entrypoints used by TVM
    # and lazily loads libcudart at runtime on first API call.
    # ============================================================================
    add_library(cudart_stub SHARED src/target/stubs/cudart.cc)
    target_include_directories(cudart_stub PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(cudart_stub PRIVATE TILELANG_CUDART_STUB_EXPORTS)
    target_link_libraries(cudart_stub PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(cudart_stub PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      OUTPUT_NAME "cudart_stub"
    )

    # Make TVM link against our CUDA Runtime stub instead of the real libcudart.
    #
    # NOTE: TVM's `find_cuda()` calls `find_library(CUDA_CUDART_LIBRARY cudart ...)`.
    # `find_library()` will not override an already-cached variable, so setting it
    # here ensures TVM doesn't record a DT_NEEDED on `libcudart.so.<major>`.
    set(CUDA_CUDART_LIBRARY cudart_stub CACHE STRING "CUDART library to link against" FORCE)

    # ============================================================================
    # NVRTC Stub Library (libnvrtc_stub.so)
    # ============================================================================
    # NVRTC's SONAME includes its major version (e.g. libnvrtc.so.11.2 / .12 / .13).
    # Link against this stub instead of the real NVRTC library so a single wheel
    # can run in environments that provide different NVRTC major versions.
    #
    # The stub exports a minimal set of NVRTC C API entrypoints used by TVM and
    # lazily loads libnvrtc at runtime on first API call.
    # ============================================================================
    add_library(nvrtc_stub SHARED src/target/stubs/nvrtc.cc)
    target_include_directories(nvrtc_stub PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(nvrtc_stub PRIVATE TILELANG_NVRTC_STUB_EXPORTS)
    target_link_libraries(nvrtc_stub PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(nvrtc_stub PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      OUTPUT_NAME "nvrtc_stub"
    )

    # Make TVM link against our NVRTC stub instead of the real libnvrtc.
    #
    # NOTE: TVM's `find_cuda()` calls `find_library(CUDA_NVRTC_LIBRARY nvrtc ...)`.
    # `find_library()` will not override an already-cached variable, so setting it
    # here ensures TVM doesn't record a DT_NEEDED on `libnvrtc.so.<major>`.
    set(CUDA_NVRTC_LIBRARY nvrtc_stub CACHE STRING "NVRTC library to link against" FORCE)
  endif()

  file(GLOB TILE_LANG_CUDA_SRCS
    src/runtime/runtime.cc
    src/target/ptx.cc
    src/target/codegen_cuda.cc
    src/target/codegen_py.cc
    src/target/codegen_utils.cc
    src/target/codegen_cutedsl.cc
    src/target/rt_mod_cuda.cc
    src/target/rt_mod_cutedsl.cc
  )
  list(APPEND TILE_LANG_SRCS ${TILE_LANG_CUDA_SRCS})

  list(APPEND TILE_LANG_INCLUDES ${CUDAToolkit_INCLUDE_DIRS})
endif()

set(USE_Z3      ON CACHE STRING "Use Z3 SMT solver for TileLang optimizations")
set(USE_PYPI_Z3 ON CACHE BOOL   "Use Z3 provided by PyPI z3-solver package")

if(USE_SUNMMIO AND NOT USE_Z3)
  message(FATAL_ERROR
    "USE_SUNMMIO=ON requires USE_Z3=ON. "
    "The SunMMIO compiler relies on Z3-backed symbolic proofs.")
endif()

if(USE_Z3 AND USE_PYPI_Z3)
  # Insert at the beginning to ensure pypi-z3's FindZ3.cmake is used over LLVM's
  list(INSERT CMAKE_MODULE_PATH 0 "${CMAKE_CURRENT_LIST_DIR}/cmake/pypi-z3")
  find_package(Z3 REQUIRED)
endif()

# Include tvm after configs have been populated
# TileLang owns the repo-local C++ test surface under testing/cpp. Disable
# vendored TVM GTest discovery here so `ctest` does not pick up the excluded
# upstream `cpptest` target as a stale *_NOT_BUILT placeholder.
if(TILELANG_BUILD_CPP_TESTS)
  # TVM's config.cmake defines USE_GTEST as a normal variable, which shadows
  # the cache entry under modern CMake policy behavior.
  set(USE_GTEST OFF)
  set(USE_GTEST OFF CACHE STRING "Disable vendored TVM GTest integration in TileLang builds" FORCE)
endif()
add_subdirectory(${TVM_SOURCE} tvm EXCLUDE_FROM_ALL)
if(TILELANG_BUILD_CPP_TESTS)
  set_property(DIRECTORY "${TVM_SOURCE}" PROPERTY TEST_INCLUDE_FILES "")
endif()

# Resolve compile warnings in tvm
add_compile_definitions(DMLC_USE_LOGGING_LIBRARY=<tvm/runtime/logging.h>)

add_library(tilelang_objs OBJECT ${TILE_LANG_SRCS})

# Set debug mode compile definitions
# Enable the TVM debug option, i.e., TVM_LOG_DEBUG
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  message(STATUS "Building TileLang with DEBUG mode")
  target_compile_definitions(tilelang_objs PRIVATE "TVM_LOG_DEBUG")
endif()

target_include_directories(tilelang_objs PRIVATE ${TILE_LANG_INCLUDES})

if(TARGET mlir-headers)
  add_dependencies(tilelang_objs mlir-headers)
endif()
if(TARGET llvm-headers)
  add_dependencies(tilelang_objs llvm-headers)
endif()
if(USE_SUNMMIO)
  add_dependencies(tilelang_objs tilelang_highs)
endif()

add_library(tilelang SHARED $<TARGET_OBJECTS:tilelang_objs>)
target_link_libraries(tilelang PUBLIC tvm)
if(USE_SUNMMIO)
  target_link_libraries(tilelang PRIVATE ${TILELANG_HIGHS_LIBRARY})
endif()

set(TILELANG_NPUIR_TOOL_TARGETS)
if(USE_SUNMMIO)
  foreach(_tilelang_npuir_tool IN ITEMS npuir-opt npuir-translate npuir-compile)
    if(NOT TARGET ${_tilelang_npuir_tool})
      message(FATAL_ERROR "USE_SUNMMIO=ON requires NPU-IR target `${_tilelang_npuir_tool}`.")
    endif()
    add_dependencies(tilelang ${_tilelang_npuir_tool})
    list(APPEND TILELANG_NPUIR_TOOL_TARGETS ${_tilelang_npuir_tool})
  endforeach()
  unset(_tilelang_npuir_tool)
  if(SUNMMIO_TOOLCHAIN AND TARGET npuir-device-lib)
    set(_suvm_products)
    foreach(_property IN ITEMS NPUIR_DEVICE_LIB NPUIR_PROXY_LIB NPUIR_PROXY_ELF)
      get_target_property(_source npuir-device-lib ${_property})
      get_filename_component(_name "${_source}" NAME)
      set(_product "${CMAKE_BINARY_DIR}/bin/${_name}")
      add_custom_command(
        OUTPUT "${_product}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_source}" "${_product}"
        DEPENDS npuir-device-lib "${_source}"
        VERBATIM
      )
      list(APPEND _suvm_products "${_product}")
    endforeach()
    add_custom_target(tilelang-suvm-device-lib DEPENDS ${_suvm_products})
    add_dependencies(tilelang tilelang-suvm-device-lib)
    install(FILES ${_suvm_products} DESTINATION tilelang/bin)
  endif()
endif()

if(TARGET MLIRIR)
  target_link_libraries(tilelang PRIVATE
    MLIRIR
    MLIRSupport
    MLIRFuncDialect
    MLIRArithDialect
    MLIRSCFDialect
    MLIRMemRefDialect
    MLIRControlFlowDialect
    MLIRAffineDialect
    MLIRVectorDialect
    MLIRLLVMDialect
  )
  if(TARGET SUVMIR)
    target_link_libraries(tilelang PRIVATE SUVMIR)
  endif()
endif()
if(TARGET LLVMSupport)
  target_link_libraries(tilelang PRIVATE LLVMSupport)
endif()

# Place dev build outputs under build/lib for consistency
set_target_properties(tilelang PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
# Build cython extension
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})

add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/tilelang_cython_wrapper.cpp"
  COMMENT
    "Cythoning tilelang/jit/adapter/cython/cython_wrapper.pyx"
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/jit/adapter/cython/cython_wrapper.pyx"
          --module-name tilelang_cython_wrapper
          --cplus --output-file "${CMAKE_BINARY_DIR}/tilelang_cython_wrapper.cpp"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/jit/adapter/cython/cython_wrapper.pyx"
  VERBATIM)

if(NOT "${SKBUILD_SABI_VERSION}" STREQUAL "")
  set(USE_SABI USE_SABI ${SKBUILD_SABI_VERSION})
endif()

python_add_library(tilelang_cython_wrapper MODULE "${CMAKE_BINARY_DIR}/tilelang_cython_wrapper.cpp" ${USE_SABI} WITH_SOABI)

# Ensure dev builds drop the extension into build/lib alongside other shared libs
set_target_properties(tilelang_cython_wrapper PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# Source-tree Python imports expect the wrapper to live in build/lib alongside
# the shared libraries. Make it part of explicit `tilelang` builds so pytest can
# run from a fresh build tree without extra manual steps.
add_dependencies(tilelang tilelang_cython_wrapper)

# Install the extension into tilelang/lib inside the wheel
install(TARGETS tilelang_cython_wrapper
        LIBRARY DESTINATION tilelang/lib
        RUNTIME DESTINATION tilelang/lib
        ARCHIVE DESTINATION tilelang/lib)

# Copy libz3.so to build folder to workaround isolated build env issue
if(USE_Z3 AND USE_PYPI_Z3)
  get_target_property(Z3_LIBRARY_PATH z3::libz3 IMPORTED_LOCATION)
  install(FILES "${Z3_LIBRARY_PATH}" DESTINATION "${CMAKE_BINARY_DIR}/lib")
  if(APPLE)
    set_target_properties(tvm PROPERTIES BUILD_RPATH "@loader_path")
  else()
    set_target_properties(tvm PROPERTIES BUILD_RPATH "\$ORIGIN")
  endif()
endif()

set(TILELANG_OUTPUT_TARGETS tilelang tvm)

if(USE_CUDA AND TILELANG_USE_CUDA_STUBS)
  # Link against CUDA stub library instead of libcuda.so
  # This enables lazy loading of libcuda.so at runtime, allowing
  # `import tilelang` to succeed on CPU-only machines.
  foreach(target IN LISTS TILELANG_OUTPUT_TARGETS)
    target_link_libraries(${target} PUBLIC cuda_stub)
  endforeach()
  # Include CUDA stubs in output targets for RPATH configuration
  list(APPEND TILELANG_OUTPUT_TARGETS cuda_stub cudart_stub nvrtc_stub)
endif()

unset(PATCHELF_EXECUTABLE CACHE)

if(APPLE)
  set(TILELANG_INSTALL_RPATH "@loader_path;@loader_path/../../tvm_ffi/lib")
  if(USE_Z3 AND USE_PYPI_Z3)
    # Some z3 is placed in lib/ and some in bin/, we add both in rpath
    string(APPEND TILELANG_INSTALL_RPATH ";@loader_path/../../z3/lib;@loader_path/../../z3/bin")
  endif()
elseif(UNIX)
  set(TILELANG_INSTALL_RPATH "\$ORIGIN:\$ORIGIN/../../tvm_ffi/lib")
  if(USE_Z3 AND USE_PYPI_Z3)
    string(APPEND TILELANG_INSTALL_RPATH ":\$ORIGIN/../../z3/lib")
  endif()
  if(USE_CUDA)
    string(APPEND TILELANG_INSTALL_RPATH ":\$ORIGIN/../../nvidia/cu${CUDAToolkit_VERSION_MAJOR}/lib")
  endif()
  find_program(PATCHELF_EXECUTABLE patchelf)
  if (NOT PATCHELF_EXECUTABLE)
    message(STATUS "`patchelf` not found.")
  endif()
endif()

# Let libtilelang search for tvm in the same directory
foreach(target IN LISTS TILELANG_OUTPUT_TARGETS)
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "${TILELANG_INSTALL_RPATH}")
  set_target_properties(${target} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )
endforeach()

# Exclude libcuda.so to allow importing on a CPU-only machine
if(USE_CUDA AND TILELANG_USE_CUDA_STUBS AND PATCHELF_EXECUTABLE)
  # Run `patchelf` on built libraries to remove libcuda.so dependency.
  # Use `install(CODE ...)` instead of `add_custom_command(... POST_BUILD ...)`
  # to avoid race conditions during linking.
  foreach(target IN LISTS TILELANG_OUTPUT_TARGETS)
    install(CODE "
      execute_process(
        COMMAND ${PATCHELF_EXECUTABLE}
          --remove-needed libcuda.so.1
          --remove-needed libcuda.so
          \"$<TARGET_FILE:${target}>\"
        WORKING_DIRECTORY \"${CMAKE_INSTALL_PREFIX}\"
        RESULT_VARIABLE patchelf_result
      )
      if(patchelf_result EQUAL 0)
        message(STATUS \"`patchelf` successfully removed dependency `libcuda.so` from $<TARGET_FILE:${target}>\")
      else()
        message(WARNING \"`patchelf` failed to remove dependency `libcuda.so` from $<TARGET_FILE:${target}>\")
      endif()
    ")
  endforeach()
endif()

install(
  TARGETS ${TILELANG_OUTPUT_TARGETS}
  LIBRARY DESTINATION tilelang/lib
  RUNTIME DESTINATION tilelang/lib
  ARCHIVE DESTINATION tilelang/lib
)

if(TILELANG_NPUIR_TOOL_TARGETS)
  install(
    TARGETS ${TILELANG_NPUIR_TOOL_TARGETS}
    RUNTIME DESTINATION tilelang/bin
    LIBRARY DESTINATION tilelang/lib
    ARCHIVE DESTINATION tilelang/lib
  )
endif()

if(TILELANG_BUILD_CPP_TESTS)
  include(CTest)
  enable_testing()
  add_subdirectory(testing/cpp)
endif()
