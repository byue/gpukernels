#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <tuple>
#include <type_traits>

namespace cuda_bridge {

template <typename... Parameters>
const char* launch_elementwise(void (*kernel)(Parameters...), const float* const* inputs,
                               std::size_t input_count, float* result, int size,
                               int blocks, int threads, cudaStream_t stream) {
    using Signature = std::tuple<Parameters...>;
    constexpr std::size_t expected_inputs = (std::size_t{0} + ... + std::is_same_v<Parameters, const float*>);
    static_assert(sizeof...(Parameters) == expected_inputs + 2 &&
                      std::is_same_v<std::tuple_element_t<expected_inputs, Signature>, float*> &&
                      std::is_same_v<std::tuple_element_t<expected_inputs + 1, Signature>, int>,
                  "Expected const float* inputs followed by float* output and int size");

    if (input_count != expected_inputs) {
        thread_local char message[96];
        std::snprintf(message, sizeof(message), "expected %zu input tensor%s, got %zu",
                      expected_inputs, expected_inputs == 1 ? "" : "s", input_count);
        return message;
    }

    // cudaLaunchKernel copies each kernel argument from its address in this array.
    std::array<const float*, expected_inputs> input_values;
    std::array<void*, expected_inputs + 2> arguments;
    for (std::size_t i = 0; i < expected_inputs; ++i) {
        input_values[i] = inputs[i];
        arguments[i] = &input_values[i];
    }
    arguments[expected_inputs] = &result;
    arguments[expected_inputs + 1] = &size;

    const cudaError_t status = cudaLaunchKernel(reinterpret_cast<const void*>(kernel), blocks, threads,
                                               arguments.data(), 0, stream);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

}  // namespace cuda_bridge

#define EXPORT_ELEMENTWISE_KERNEL(name)                                                        \
    extern "C" const char* launch_##name##_v2(const float* const* inputs, std::size_t input_count, \
                                             float* result, int size, int blocks, int threads,   \
                                             cudaStream_t stream) {                               \
        return cuda_bridge::launch_elementwise(name, inputs, input_count, result, size,           \
                                               blocks, threads, stream);                         \
    }
