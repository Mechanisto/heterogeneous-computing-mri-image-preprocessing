#pragma once

#include <CL/cl.h>
#include <fstream>
#include <sstream>
#include <vector>
#include <iostream>

std::string loadKernel(const char* path) {
    std::ifstream file(path);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

std::vector<unsigned char> gaussian_opencl(const std::vector<unsigned char>& input, int width, int height) {
    int size = width * height;
    std::vector<unsigned char> output(size);

    static cl_context context = nullptr;
    static cl_command_queue queue = nullptr;
    static cl_program program = nullptr;
    static cl_kernel kernel = nullptr;
    static bool is_initialized = false;

    if (!is_initialized) {
        cl_platform_id platform;
        cl_device_id device;

        clGetPlatformIDs(1, &platform, nullptr);
        clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);

        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, nullptr);
        queue = clCreateCommandQueue(context, device, 0, nullptr);

        std::string source = loadKernel("cpp/opencl/gaussian.cl");
        const char* kernelSource = source.c_str();

        program = clCreateProgramWithSource(context, 1, &kernelSource, nullptr, nullptr);
        cl_int build_err = clBuildProgram(program, 0, nullptr, nullptr, nullptr, nullptr);
        
        if (build_err != CL_SUCCESS) {
            size_t log_size;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::vector<char> log(log_size);
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
            std::cerr << "OpenCL Build Error:\n" << log.data() << std::endl;
        }

        kernel = clCreateKernel(program, "gaussian_blur", nullptr);
        is_initialized = true;
    }

    cl_mem inputBuffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,size * sizeof(unsigned char), (void*)input.data(), nullptr);
    cl_mem outputBuffer = clCreateBuffer(context, CL_MEM_WRITE_ONLY,size * sizeof(unsigned char), nullptr, nullptr);

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &inputBuffer);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &outputBuffer);
    clSetKernelArg(kernel, 2, sizeof(int), &width);
    clSetKernelArg(kernel, 3, sizeof(int), &height);

    size_t global[2] = { (size_t)width, (size_t)height };
    clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, nullptr, 0, nullptr, nullptr);

    clEnqueueReadBuffer(queue, outputBuffer, CL_TRUE, 0, size * sizeof(unsigned char), output.data(), 0, nullptr, nullptr);
    clReleaseMemObject(inputBuffer);
    clReleaseMemObject(outputBuffer);

    return output;
}