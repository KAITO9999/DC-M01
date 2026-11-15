cmake_minimum_required(VERSION 3.22.1)
project(dcm_opencl_sidecar LANGUAGES CXX)

add_library(dcm_opencl_sidecar SHARED opencl_sidecar.cpp)
target_compile_features(dcm_opencl_sidecar PRIVATE cxx_std_20)
target_compile_options(dcm_opencl_sidecar PRIVATE -Wall -Wextra -Wconversion)
target_link_libraries(dcm_opencl_sidecar PRIVATE dl)
