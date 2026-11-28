cmake_minimum_required(VERSION 3.27)
project(pystat LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(PYSTAT_WERROR "Treat compiler warnings in pystat sources as errors" ON)
option(PYSTAT_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
set(PYSTAT_OUTPUT_DIR "" CACHE PATH "Directory that receives _core in development builds")

find_package(Python 3.15 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

file(GLOB_RECURSE PYSTAT_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/cpp/*.cpp")

# Third-party code builds separately with its own flags (docs/style.md); see third_party/README.md.
add_library(pystat_utf8proc STATIC "${CMAKE_SOURCE_DIR}/third_party/utf8proc/utf8proc.c")
target_compile_definitions(pystat_utf8proc PUBLIC UTF8PROC_STATIC)
target_include_directories(pystat_utf8proc SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/third_party/utf8proc")
target_compile_options(pystat_utf8proc PRIVATE -O3 -mcpu=native -w)
set_target_properties(pystat_utf8proc PROPERTIES POSITION_INDEPENDENT_CODE ON)

# One extension module for the whole library. NOMINSIZE keeps nanobind from adding -Os, which
# would override -O3 and disable most loop unrolling and vectorization.
# Sobol direction numbers, converted from the published table at build time.
set(PYSTAT_SOBOL_TABLE "${CMAKE_BINARY_DIR}/generated/random/sobol_table.inc")
add_custom_command(
  OUTPUT "${PYSTAT_SOBOL_TABLE}"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/sobol_table.py"
          "${CMAKE_SOURCE_DIR}/third_party/joe_kuo/new-joe-kuo-6.21201" "${PYSTAT_SOBOL_TABLE}"
  DEPENDS "${CMAKE_SOURCE_DIR}/tools/sobol_table.py"
          "${CMAKE_SOURCE_DIR}/third_party/joe_kuo/new-joe-kuo-6.21201"
  COMMENT "Generating the Sobol direction-number table")

# Guaranteed domains of the special functions, taken from their accuracy contract.
set(PYSTAT_SPECIAL_DOMAINS "${CMAKE_BINARY_DIR}/generated/special/domains.inc")
add_custom_command(
  OUTPUT "${PYSTAT_SPECIAL_DOMAINS}"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/contract_domains.py"
          "${CMAKE_SOURCE_DIR}/contracts/special.toml" "${PYSTAT_SPECIAL_DOMAINS}"
  DEPENDS "${CMAKE_SOURCE_DIR}/tools/contract_domains.py" "${CMAKE_SOURCE_DIR}/contracts/special.toml"
  COMMENT "Generating the special-function domains")

nanobind_add_module(_core NB_STATIC NOMINSIZE ${PYSTAT_SOURCES} "${PYSTAT_SOBOL_TABLE}"
                    "${PYSTAT_SPECIAL_DOMAINS}")
target_include_directories(_core PRIVATE "${CMAKE_SOURCE_DIR}/cpp" "${CMAKE_BINARY_DIR}/generated")

# The library is built for this machine only.
target_compile_options(_core PRIVATE -mcpu=native)

# Accelerate (BLAS, LAPACK) with 64-bit integers in its interfaces.
target_compile_definitions(_core PRIVATE ACCELERATE_NEW_LAPACK ACCELERATE_LAPACK_ILP64)
target_link_libraries(_core PRIVATE "-framework Accelerate" pystat_utf8proc)

set(PYSTAT_WARNING_FLAGS
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wdouble-promotion
  -Wimplicit-fallthrough -Wdocumentation -Wdocumentation-unknown-command)
if(PYSTAT_WERROR)
  list(APPEND PYSTAT_WARNING_FLAGS -Werror)
endif()
target_compile_options(_core PRIVATE ${PYSTAT_WARNING_FLAGS})

if(PYSTAT_SANITIZE)
  target_compile_options(_core PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer
                                       -fno-sanitize-recover=undefined)
  target_link_options(_core PRIVATE -fsanitize=address,undefined)
endif()

target_compile_definitions(_core PRIVATE
  PYSTAT_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
  PYSTAT_SANITIZED=$<IF:$<BOOL:${PYSTAT_SANITIZE}>,1,0>)

if(SKBUILD)
  install(TARGETS _core LIBRARY DESTINATION pystat)
else()
  if(NOT PYSTAT_OUTPUT_DIR)
    message(FATAL_ERROR "Set PYSTAT_OUTPUT_DIR (the CMake presets do this)")
  endif()
  set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PYSTAT_OUTPUT_DIR}")
endif()
