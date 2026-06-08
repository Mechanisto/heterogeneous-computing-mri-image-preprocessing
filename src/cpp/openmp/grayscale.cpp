#pragma once
#include <vector>
#include <omp.h>

std::vector<unsigned char> grayscale_image(
    const std::vector<unsigned char>& rgb,
    int width,
    int height)
{
    std::vector<unsigned char> gray(width*height);

#pragma omp parallel for
    for(int i=0;i<width*height;i++)
    {
        unsigned char r = rgb[i*3];
        unsigned char g = rgb[i*3+1];
        unsigned char b = rgb[i*3+2];

        gray[i] =
            static_cast<unsigned char>(
                0.299*r +
                0.587*g +
                0.114*b
            );
    }

    return gray;
}