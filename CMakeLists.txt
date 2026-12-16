cmake_minimum_required(VERSION 3.16)
project(polybench VERSION 1.10.1 LANGUAGES CXX)

add_library(polybench INTERFACE)
add_library(polybench::polybench ALIAS polybench)

target_include_directories(polybench INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(polybench INTERFACE cxx_std_17)

option(POLYBENCH_BUILD_TESTS "Build polybench C++17 self-tests" ON)
if(POLYBENCH_BUILD_TESTS)
    enable_testing()
    add_executable(test_polybench_cpp tests/test_polybench_cpp.cpp)
    target_link_libraries(test_polybench_cpp PRIVATE polybench::polybench)
    if(MSVC)
        target_compile_options(test_polybench_cpp PRIVATE /W4)
    else()
        target_compile_options(test_polybench_cpp PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME polybench_cpp_tests COMMAND test_polybench_cpp)
endif()
