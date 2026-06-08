cmake_minimum_required(VERSION 3.14)

project(image_processing)

set(CMAKE_CXX_STANDARD 17)

find_package(pybind11 REQUIRED)
find_package(OpenCL REQUIRED)
find_package(OpenMP REQUIRED)

pybind11_add_module(
    image_processing
    cpp/bindings.cpp
)

target_link_libraries(
    image_processing
    PRIVATE
    OpenCL::OpenCL
    OpenMP::OpenMP_CXX
)