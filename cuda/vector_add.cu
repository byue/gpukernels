__global__ void vector_add(const float* x, const float* y, float* result, int size) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        result[index] = x[index] + y[index];
    }
}
