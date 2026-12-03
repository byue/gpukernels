__global__ void relu(const float* input, float* result, int size) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        result[index] = fmaxf(0.0f, input[index]);
    }
}
