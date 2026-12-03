#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <type_traits>

namespace cuda_bridge {

template <std::size_t ParameterCount>
constexpr bool valid_signature(const std::array<char, ParameterCount>& kinds, std::size_t inputs) {
    if (inputs == ParameterCount) {
        return false;
    }
    for (std::size_t i = 0; i < ParameterCount; ++i) {
        const char expected = i < inputs ? 'i' : (i == inputs ? 'o' : 's');
        if (kinds[i] != expected) {
            return false;
        }
    }
    return true;
}

template <typename... Parameters>
const char* launch(void (*kernel)(Parameters...), const float* const* inputs, std::size_t input_count,
                   float* result, const int* scalars, std::size_t scalar_count,
                   const unsigned int* grid, const unsigned int* block, cudaStream_t stream) {
    constexpr std::size_t expected_inputs = (std::size_t{0} + ... + std::is_same_v<Parameters, const float*>);
    constexpr std::size_t expected_scalars = (std::size_t{0} + ... + std::is_same_v<Parameters, int>);
    constexpr std::array<char, sizeof...(Parameters)> kinds{
        (std::is_same_v<Parameters, const float*> ? 'i' : std::is_same_v<Parameters, float*> ? 'o' :
         std::is_same_v<Parameters, int> ? 's' : '?')...,
    };
    static_assert(valid_signature(kinds, expected_inputs),
                  "Expected const float* inputs followed by a float* output and int dimensions");

    if (input_count != expected_inputs) {
        thread_local char message[96];
        std::snprintf(message, sizeof(message), "expected %zu input tensor%s, got %zu",
                      expected_inputs, expected_inputs == 1 ? "" : "s", input_count);
        return message;
    }
    if (scalar_count != expected_scalars) {
        thread_local char message[96];
        std::snprintf(message, sizeof(message), "expected %zu integer arguments, got %zu",
                      expected_scalars, scalar_count);
        return message;
    }

    // cudaLaunchKernel copies each kernel argument from its address in this array.
    std::array<const float*, expected_inputs> input_values;
    std::array<int, expected_scalars> scalar_values;
    std::array<void*, sizeof...(Parameters)> arguments;
    for (std::size_t i = 0; i < expected_inputs; ++i) {
        input_values[i] = inputs[i];
        arguments[i] = &input_values[i];
    }
    arguments[expected_inputs] = &result;
    for (std::size_t i = 0; i < expected_scalars; ++i) {
        scalar_values[i] = scalars[i];
        arguments[expected_inputs + 1 + i] = &scalar_values[i];
    }

    const dim3 grid_dimensions(grid[0], grid[1], grid[2]);
    const dim3 block_dimensions(block[0], block[1], block[2]);
    const cudaError_t status = cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid_dimensions,
                                               block_dimensions, arguments.data(), 0, stream);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

}  // namespace cuda_bridge

#define EXPORT_KERNEL(name)                                                                      \
    extern "C" const char* launch_##name##_v3(const float* const* inputs, std::size_t input_count, \
                                             float* result, const int* scalars,                  \
                                             std::size_t scalar_count, const unsigned int* grid, \
                                             const unsigned int* block, cudaStream_t stream) {  \
        return cuda_bridge::launch(name, inputs, input_count, result, scalars, scalar_count,    \
                                   grid, block, stream);                                         \
    }
