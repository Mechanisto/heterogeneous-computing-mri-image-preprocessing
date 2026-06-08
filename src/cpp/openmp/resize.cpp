#pragma once
#include <vector>
#include <omp.h>

std::vector<unsigned char> resize_image(
    const std::vector<unsigned char>& input,
    int width,
    int height,
    int channels,
    int new_width,
    int new_height)
{
    std::vector<unsigned char> output(
        new_width * new_height * channels);

#pragma omp parallel for collapse(2)
    for (int y = 0; y < new_height; y++)
    {
        for (int x = 0; x < new_width; x++)
        {
            int src_x = (x * width) / new_width;
            int src_y = (y * height) / new_height;

            src_x = std::min(src_x, width - 1);
            src_y = std::min(src_y, height - 1);

            int dst_idx = (y * new_width + x) * channels;
            int src_idx = (src_y * width + src_x) * channels;

            for (int c = 0; c < channels; c++)
            {
                output[dst_idx + c] = input[src_idx + c];
            }
        }
    }

    return output;
}