#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <vector>
#include <chrono>
#include <iostream>

#include "openmp/resize.cpp"
#include "openmp/grayscale.cpp"
#include "openmp/gaussian_cpu.cpp"
#include "opencl/gaussian.cpp"

namespace py = pybind11;
using Clock = std::chrono::high_resolution_clock;


struct Timer {
    std::string name;
    Clock::time_point start;

    Timer(const std::string& n) : name(n) {
        start = Clock::now();
    }

    ~Timer() {
        auto end = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        std::cout << "[" << name << "] " << ms << " ms\n";
    }
};


static py::array_t<unsigned char> make_output(
    int h, int w,
    const std::vector<unsigned char>& data)
{
    auto result = py::array_t<unsigned char>({h, w});
    auto buf = result.request();
    unsigned char* ptr = static_cast<unsigned char*>(buf.ptr);

    std::copy(data.begin(), data.end(), ptr);
    return result;
}


py::array process_image(py::array_t<unsigned char> input,int target_size)
{
    auto buf = input.request();

    if (buf.ndim != 3)
        throw std::runtime_error("Input must be H x W x C");

    int height = buf.shape[0];
    int width = buf.shape[1];
    int channels = buf.shape[2];

    unsigned char* ptr =
        static_cast<unsigned char*>(buf.ptr);

    auto start_total = std::chrono::high_resolution_clock::now();
    std::vector<unsigned char> image(
        ptr,
        ptr + width * height * channels
    );

    Timer t1("Resize");

    int new_width = target_size;
    int new_height = target_size;

    auto resized = resize_image(
        image,
        width,
        height,
        channels,
        new_width,
        new_height
    );
        Timer t2("Grayscale");

    auto gray = grayscale_image(
        resized,
        new_width,
        new_height
    );

    Timer t3("Gaussian OpenCL");

    auto blurred = gaussian_opencl(
        gray,
        new_width,
        new_height
    );

    auto end_total = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(
        end_total - start_total
    ).count();

    std::cout << "[Hybrid TOTAL]\t" << ms << " ms\n";

    return py::array_t<unsigned char>(
        {new_height, new_width},
        blurred.data()
    );
}


py::array process_cpu(py::array_t<unsigned char> input,int target_size)
{
    auto buf = input.request();

    if (buf.ndim != 3)
        throw std::runtime_error("Input must be H x W x C");

    int height = buf.shape[0];
    int width = buf.shape[1];
    int channels = buf.shape[2];

    unsigned char* ptr =
        static_cast<unsigned char*>(buf.ptr);

    std::vector<unsigned char> image(
        ptr,
        ptr + width * height * channels
    );

    auto start_total = std::chrono::high_resolution_clock::now();

    auto resized = resize_image(
        image,
        width,
        height,
        channels,
        target_size,
        target_size
    );

    auto gray = grayscale_image(
        resized,
        target_size,
        target_size
    );

    std::vector<unsigned char> output = gray;
    
    auto blurred = gaussian_cpu_omp(
        gray,
        target_size,
        target_size
    );

    auto end_total = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(
        end_total - start_total
    ).count();

    std::cout << "[CPU TOTAL]\t" << ms << " ms\n";

    return py::array_t<unsigned char>(
        {target_size, target_size},
        blurred.data()
    );
}

PYBIND11_MODULE(image_processing, m)
{
    m.def("process_image", &process_image);
    m.def("process_cpu", &process_cpu);
}