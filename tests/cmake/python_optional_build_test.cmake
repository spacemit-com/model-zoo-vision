cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED VISION_SOURCE_DIR OR NOT DEFINED TEST_OUTPUT_DIR)
    message(FATAL_ERROR "VISION_SOURCE_DIR and TEST_OUTPUT_DIR are required")
endif()

# Reuse a dedicated directory with fresh caches on every run. Keep the last
# configuration results for diagnostics without accumulating old test runs.
set(test_root "${TEST_OUTPUT_DIR}/configure")
file(REMOVE_RECURSE "${test_root}")
set(configure_args
    -S "${VISION_SOURCE_DIR}"
    -DBUILD_EXAMPLES=OFF
    -DBUILD_TESTS=OFF
    -DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON
)
foreach(var OpenCV_DIR SPACEMIT_DIR EIGEN_SPACEMIT_DIR OPENBLAS_DIR)
    if(DEFINED ${var} AND NOT "${${var}}" STREQUAL "")
        list(APPEND configure_args "-D${var}=${${var}}")
    endif()
endforeach()

execute_process(
    COMMAND "${CMAKE_COMMAND}" ${configure_args} -B "${test_root}/default"
    RESULT_VARIABLE rc OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "Default C++ configure failed:\n${output}\n${error}")
endif()
file(READ "${test_root}/default/CMakeCache.txt" cache)
foreach(option BUILD_PYTHON_BINDINGS BUILD_PYTHON_WHEEL)
    if(NOT cache MATCHES "${option}:BOOL=OFF")
        message(FATAL_ERROR "${option} must default to OFF")
    endif()
endforeach()
file(READ "${test_root}/default/CMakeFiles/TargetDirectories.txt" targets)
if(targets MATCHES "(_vision_service_cpp|python_wheel)\\.dir")
    message(FATAL_ERROR "Default C++ configure still registers Python targets")
endif()

function(expect_configure_error name expected)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" ${configure_args} -B "${test_root}/${name}" ${ARGN}
        RESULT_VARIABLE rc OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(rc EQUAL 0 OR NOT "${error}" MATCHES "${expected}")
        message(FATAL_ERROR "Expected ${name} to fail with '${expected}':\n${output}\n${error}")
    endif()
endfunction()

expect_configure_error(wheel_without_bindings "requires BUILD_PYTHON_BINDINGS=ON"
    -DBUILD_PYTHON_WHEEL=ON)
expect_configure_error(bindings_without_python "Python3 development files not found"
    -DBUILD_PYTHON_BINDINGS=ON)

# Probe the optional toolchain at test time, not during the parent C++ build.
# The default build deliberately does not call find_package(Python3).
find_package(Python3 QUIET COMPONENTS Interpreter Development.Module)
if(NOT Python3_FOUND)
    message(STATUS "Skipping Python opt-in configurations: Python development environment unavailable")
    return()
endif()

execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    RESULT_VARIABLE pybind_rc OUTPUT_QUIET ERROR_QUIET)
if(NOT pybind_rc EQUAL 0)
    message(STATUS "Skipping Python opt-in configurations: pybind11 unavailable")
    return()
endif()

execute_process(COMMAND "${Python3_EXECUTABLE}" -m build --version
    RESULT_VARIABLE build_rc OUTPUT_QUIET ERROR_QUIET)
foreach(wheel OFF ON)
    if(wheel AND NOT build_rc EQUAL 0)
        message(STATUS "Skipping wheel configuration: Python build module unavailable")
        continue()
    endif()
    set(build_dir "${test_root}/bindings-${wheel}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" ${configure_args} -B "${build_dir}"
            -DCMAKE_DISABLE_FIND_PACKAGE_Python3=OFF
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -DBUILD_PYTHON_BINDINGS=ON -DBUILD_PYTHON_WHEEL=${wheel}
        RESULT_VARIABLE rc OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "Python opt-in configure failed:\n${output}\n${error}")
    endif()
    file(READ "${build_dir}/CMakeFiles/TargetDirectories.txt" targets)
    if(NOT targets MATCHES "_vision_service_cpp\\.dir" OR NOT targets MATCHES "python_wheel\\.dir")
        message(FATAL_ERROR "Python opt-in targets not registered")
    endif()
    message(STATUS "Python opt-in targets verified (BUILD_PYTHON_WHEEL=${wheel})")
endforeach()
