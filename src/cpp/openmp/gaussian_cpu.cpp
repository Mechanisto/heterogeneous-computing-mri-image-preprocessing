#pragma once

#include <vector>
#include <omp.h>

static std::vector<unsigned char> gaussian_cpu_omp(
    const std::vector<unsigned char>& input,
    int width,
    int height
) {
    std::vector<unsigned char> output(width * height, 0);

    const int kernel[5][5] = {
        { 1,  4,  6,  4, 1 },
        { 4, 16, 24, 16, 4 },
        { 6, 24, 36, 24, 6 },
        { 4, 16, 24, 16, 4 },
        { 1,  4,  6,  4, 1 }
    };

    const int kernel_sum = 16;

    #pragma omp parallel for collapse(2)
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {

            int sum = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {

                    int px = x + kx;
                    int py = y + ky;

                    sum += input[py * width + px] *
                           kernel[ky + 1][kx + 1];
                }
            }

            output[y * width + x] = static_cast<unsigned char>(sum / kernel_sum);
        }
    }

    return output;
}