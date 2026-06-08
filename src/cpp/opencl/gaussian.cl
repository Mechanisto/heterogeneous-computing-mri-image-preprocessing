__kernel void gaussian_blur(
    __global const uchar* input,
    __global uchar* output,
    int width,
    int height)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    if (x >= width || y >= height)
        return;

    int mask[5][5] = {
        { 1,  4,  6,  4, 1 },
        { 4, 16, 24, 16, 4 },
        { 6, 24, 36, 24, 6 },
        { 4, 16, 24, 16, 4 },
        { 1,  4,  6,  4, 1 }
    };
    float sum_weight = 256.0f;
    float sum = 0.0f;

    for (int ky = -2; ky <= 2; ky++) {
        for (int kx = -2; kx <= 2; kx++) {
            
            int px = clamp(x + kx, 0, width - 1);
            int py = clamp(y + ky, 0, height - 1);

            sum += input[py * width + px] * mask[ky + 2][kx + 2];
        }
    }

    output[y * width + x] = (uchar)(sum / sum_weight);
}