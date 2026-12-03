__global__ void matrix_add(const float* left, const float* right, float* result, int m, int n) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < m && x < n) {
        const int index = y * n + x;
        result[index] = left[index] + right[index];
    }
}
