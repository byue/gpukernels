import argparse
import ctypes
import sys
from importlib import import_module
from math import prod
from pathlib import Path

import torch

from .kernel_examples import EXAMPLES, ceil_div
from .memory import global_payload_bytes, report_memory


def cuda_dimensions(dimensions):
    padded = dimensions + (1,) * (3 - len(dimensions))
    return (ctypes.c_uint * 3)(*padded)


def cuda_launcher(library_path, name, inputs, result, dimensions, geometry):
    try:
        library = ctypes.CDLL(str(library_path.resolve()))
        launch_kernel = getattr(library, f"launch_{name}_v3")
    except (OSError, AttributeError) as error:
        raise RuntimeError(f"Could not load CUDA kernel {name} from {library_path}: {error}") from error

    pointer = ctypes.c_void_p
    launch_kernel.argtypes = [
        ctypes.POINTER(pointer), ctypes.c_size_t, pointer,
        ctypes.POINTER(ctypes.c_int), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint), pointer,
    ]
    launch_kernel.restype = ctypes.c_char_p
    input_count = len(inputs)
    input_pointers = (pointer * input_count)(*(tensor.data_ptr() for tensor in inputs))
    output_pointer = result.data_ptr()
    scalars = (ctypes.c_int * len(dimensions))(*dimensions)
    grid = cuda_dimensions(geometry.grid)
    block = cuda_dimensions(geometry.cuda_block)
    stream = torch.cuda.current_stream(result.device).cuda_stream

    def launch():
        error = launch_kernel(input_pointers, input_count, output_pointer, scalars, len(scalars), grid, block, stream)
        if error is not None:
            raise RuntimeError(f"CUDA launch failed for {name}: {error.decode()}")

    return launch


def triton_launcher(name, inputs, result, dimensions, geometry):
    try:
        kernel = getattr(import_module(f"triton_kernels.{name}"), name)
    except (ImportError, AttributeError) as error:
        raise RuntimeError(f"Could not load Triton kernel {name}: {error}") from error
    def launch():
        return kernel[geometry.grid](*inputs, result, *dimensions, **geometry.triton_options)

    return launch


def check_output(launch, result, expected, output_tail, *, rtol, atol):
    sentinel = -12345.0
    result.fill_(float("nan"))
    output_tail.fill_(sentinel)
    compiled = launch()
    torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)
    overwritten = torch.count_nonzero(output_tail != sentinel).item()
    if overwritten:
        raise AssertionError(f"Kernel overwrote {overwritten} values past the end of its output.")
    return compiled


def benchmark(name, launch, payload_bytes, flops, comparisons):
    warmup_runs = 10
    measured_runs = 100
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)

    for _ in range(warmup_runs):
        launch()
    start.record()
    for _ in range(measured_runs):
        launch()
    stop.record()
    stop.synchronize()

    mean_ms = start.elapsed_time(stop) / measured_runs
    bandwidth = payload_bytes / (mean_ms * 1e6)
    gflops_per_second = flops / (mean_ms * 1e6)
    arithmetic_intensity = flops / payload_bytes
    comparison_summary = f", {comparisons:,} comparisons/launch" if comparisons else ""
    print(
        f"{name} ({measured_runs} launches): "
        f"{mean_ms:.3f} ms/launch, {bandwidth:.3f} GB/s effective bandwidth, "
        f"{flops:,} FLOPs/launch, {gflops_per_second:.3f} GFLOP/s, "
        f"{arithmetic_intensity:.4f} FLOP/B{comparison_summary}",
        flush=True,
    )


def padded_capacity(shape, tile):
    return prod(ceil_div(dimension, tile) * tile for dimension in shape)


def pad_input(tensor, tile):
    padding = padded_capacity(tensor.shape, tile) - tensor.numel()
    if not padding:
        return tensor
    # Preserve the logical shape and its contiguous strides while backing the tail with memory.
    return torch.nn.functional.pad(tensor.flatten(), (0, padding))[:tensor.numel()].view(tensor.shape)


def run_example(args, kernel):
    example = EXAMPLES[kernel]
    shape = example.benchmark_shape if args.benchmark or args.memory else example.check_shape
    inputs = example.make_inputs(shape)
    expected = example.reference(*inputs)
    geometry = example.geometry(shape)
    inputs = tuple(pad_input(tensor, geometry.padding_tile) for tensor in inputs)
    capacity = padded_capacity(expected.shape, geometry.padding_tile)
    output = torch.empty(capacity, dtype=expected.dtype, device=expected.device)
    size = expected.numel()
    result = output[:size].view(expected.shape)
    if args.backend == "cuda":
        label = f"CUDA {example.name}"
        launch = cuda_launcher(args.cuda_library, kernel, inputs, result, shape, geometry)
    else:
        label = f"Triton {example.name}"
        launch = triton_launcher(kernel, inputs, result, shape, geometry)

    compiled = check_output(launch, result, expected, output[size:], rtol=example.rtol, atol=example.atol)

    if args.benchmark:
        read_bytes, write_bytes = global_payload_bytes(inputs, result)
        benchmark(label, launch, read_bytes + write_bytes, example.flop_count(shape),
                  example.comparisons_per_element * size)
    elif args.memory:
        report_memory(label, kernel, args.cuda_library, compiled, inputs, result)
    else:
        print(f"{label} passed for {result.numel()} elements", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Check, benchmark, or inspect CUDA C++ and Triton kernels.")
    parser.add_argument("kernel", nargs="?", choices=("all", *EXAMPLES), default="all",
                        help="Select a kernel (default: all completed examples).")
    parser.add_argument("--backend", choices=("cuda", "triton"), default="triton")
    parser.add_argument("--cuda-library", type=Path, help="Path to the CUDA shared library built by make cuda.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="Time repeated launches after checking the result.")
    mode.add_argument("--memory", action="store_true", help="Report logical global payload and static memory instructions.")
    args = parser.parse_args()
    if args.backend == "cuda" and args.cuda_library is None:
        parser.error("--cuda-library is required for the CUDA backend. Use make run-cuda to build and run it.")

    if not torch.cuda.is_available():
        raise SystemExit("The runner requires an accessible CUDA GPU and a CUDA-enabled PyTorch build.")

    kernels = tuple(name for name, example in EXAMPLES.items() if example.include_in_all)
    if args.kernel != "all":
        kernels = (args.kernel,)
    failed = False
    for kernel in kernels:
        try:
            run_example(args, kernel)
        except (AssertionError, RuntimeError) as error:
            print(f"{args.backend} {kernel} failed\n{error}", file=sys.stderr)
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
