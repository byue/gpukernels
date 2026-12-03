__global__ void matrix_transpose(const float* input, float* result, int m, int n) {
    constexpr int tile_size = 16;
    __shared__ float tile[tile_size][tile_size + 1]; // avoid shared memory bank conflicts with +1

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int in_col = blockIdx.x * tile_size + tx;
    const int in_row = blockIdx.y * tile_size + ty;

    if (in_row < m && in_col < n) {
        tile[ty][tx] = input[in_row * n + in_col];
    }

    __syncthreads();

    const int out_col = blockIdx.y * tile_size + tx;
    const int out_row = blockIdx.x * tile_size + ty;
    if (out_row < n && out_col < m) {
        result[out_row * m + out_col] = tile[tx][ty];
    }
}

/* Inefficient Transpose without tiling
__global__ void matrix_transpose(const float* input, float* result, int m, int n) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < m && x < n) {
        result[x * m + y] = input[y * n + x];
    }
}
*/
