# GPU kernels

This repository contains GPU kernel examples in CUDA C++ (`cuda/`) and Python Triton (`triton_kernels/`). The `runner/` package holds the shared runner, example registry, and CUDA export helper.

Run `make run` to check every completed kernel on both backends. Use `make run-cuda` or `make run-triton` to check one backend, or `make run EXAMPLE=relu` to check one kernel on both. The runner compares each output against its reference and checks sentinel values after the logical output. Benchmarks run the same checks before timing.

## Benchmarks

After setting up both implementations below, run `make bench` to benchmark all completed kernels on CUDA and then Triton. Run `make bench-cuda` or `make bench-triton` to measure one backend. Set `EXAMPLE` to select a specific kernel. A failed check skips timing for that kernel, and the command exits with an error after attempting the remaining kernels.

Each benchmark checks the result for the registered benchmark shape, warms up with 10 launches, and uses GPU events on the launch stream to time 100 more launches. The measured interval excludes buffer allocation, data transfers, correctness checks, and Triton compilation. It can include GPU idle time between launches. Effective bandwidth divides the logical input and output bytes by the mean time per launch. The elementwise benchmarks use 4,194,307 `float32` elements.

FLOPs per launch are counted from the kernel algorithm. GFLOP/s divides that count by the measured time, and arithmetic intensity divides it by the logical bytes read and written. Vector add does one floating-point addition per element, giving 1 FLOP per 12 bytes for `float32`. ReLU reports one comparison per element separately from its zero arithmetic FLOPs.

## Memory report

Run `make memory` for both backends, `make memory-cuda` or `make memory-triton` for one backend, or `make memory EXAMPLE=relu` for one kernel. This uses `cuobjdump` from the CUDA Toolkit and the same input size as the benchmark.

Logical global payload is the byte count of the input and output tensors per launch. Static load and store counts come from the compiled instructions for global, shared, and local memory. Registers per thread describes allocation. Measuring actual transactions or bytes transferred between DRAM, caches, and shared memory requires hardware profiling counters. Local memory instructions can expose register spills.

## Checking ReLU

Both backends compare every ReLU output against `torch.relu` using the same input vector, which contains negative, zero, and positive values.

```sh
make run-cuda EXAMPLE=relu
make run-triton EXAMPLE=relu
make bench EXAMPLE=relu
```

## Matrix multiplication exercise

The `matmul` example passes `M`, `N`, and `K` to a 2D launch for two contiguous `float32` inputs shaped `(M, K)` and `(K, N)`. The runner compares the `(M, N)` output against `torch.matmul` with an absolute and relative tolerance of `1e-4`. It uses `(M, N, K) = (37, 53, 29)` for correctness and `(513, 769, 257)` for benchmarks, with `2 × M × N × K` FLOPs per launch.

```sh
make run EXAMPLE=matmul
```

The empty CUDA and Triton exercise stubs fail the reference check. Set `include_in_all` to `True` in `runner/kernel_examples.py` once both implementations pass to include them in default runs.

## Matrix addition and transpose exercises

Both exercises use rectangular row-major `float32` inputs and a 2D grid over the input rows and columns. Matrix addition checks an output shaped `(M, N)` against `torch.add`. Matrix transpose checks a contiguous `(N, M)` output against `torch.t`. Both comparisons are exact.

```sh
make run EXAMPLE=matrix_add
make run EXAMPLE=matrix_transpose
```

Matrix transpose is included in default runs. Examples marked `include_in_all=False` run when selected by name.

## CUDA C++

Use GNU Make, the NVIDIA CUDA Toolkit with `nvcc`, and a compatible C++17 host compiler. Running the example uses the shared Python runner and requires an NVIDIA GPU, a compatible driver, and a CUDA-enabled PyTorch build. See the Python environment setup below.

```sh
make cuda       # Build the CUDA shared library
make run-cuda   # Build and check all registered CUDA kernels
make clean      # Remove CUDA build outputs for all architectures
```

The build targets the first GPU reported by `nvidia-smi` and falls back to `sm_80` if GPU detection is unavailable. Set `CUDA_ARCH` to override the target, for example `make run-cuda CUDA_ARCH=sm_86`. The library is written to `build/cuda/<architecture>/libkernels.so`.

To add a float32 kernel, define a `__global__` function in `cuda/<kernel>.cu` with the same name as the file stem. The function takes `const float*` inputs, a `float*` output, and integer dimensions. Make generates the launcher and its argument-count checks automatically. Register the inputs, reference function, and launch geometry in `runner/kernel_examples.py`.

## Python Triton

Use Linux and a Python version supported by your chosen CUDA-enabled PyTorch build. Current Triton releases list NVIDIA compute capability 8.0 or newer. A tested setup for the TITAN X (Pascal) is below. See the [Triton compatibility list](https://github.com/triton-lang/triton#compatibility).

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Install a CUDA-enabled PyTorch build in the virtual environment using the [PyTorch install selector](https://pytorch.org/get-started/locally/), then install the example dependencies and run the check.

```sh
python -m pip install -r requirements.txt
make run-triton
```

To add a Triton kernel, define it in `triton_kernels/<kernel>.py` with the same function name as the module. Add the inputs and reference function once in `runner/kernel_examples.py` for either backend. The direct commands below run vector add on the TITAN X after `make cuda`.

```sh
python -m runner --backend cuda --cuda-library build/cuda/sm_61/libkernels.so vector_add
python -m runner --backend triton vector_add
```

### TITAN X (Pascal)

The Triton example passed on this GPU with Python 3.10, PyTorch 2.1.2 (CUDA 12.1), and Triton 2.1.0. To recreate that environment, create and activate the virtual environment above with Python 3.10 and install these versions. See the [PyTorch previous-version install guide](https://pytorch.org/get-started/previous-versions/#v212).

```sh
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install triton==2.1.0
make run-triton
```
