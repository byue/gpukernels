import argparse
import ctypes
import sys
from importlib import import_module
from pathlib import Path

import torch

from .kernel_examples import EXAMPLES
from .memory import global_payload_bytes, report_memory


def cuda_launcher(library_path, name, inputs, result, blocks, threads):
    try:
        library = ctypes.CDLL(str(library_path.resolve()))
        launch_kernel = getattr(library, f"launch_{name}_v2")
    except (OSError, AttributeError) as error:
        raise RuntimeError(f"Could not load CUDA kernel {name} from {library_path}: {error}") from error

    pointer = ctypes.c_void_p
    launch_kernel.argtypes = [
        ctypes.POINTER(pointer), ctypes.c_size_t, pointer, ctypes.c_int, ctypes.c_int, ctypes.c_int, pointer,
    ]
    launch_kernel.restype = ctypes.c_char_p
    input_count = len(inputs)
    input_pointers = (pointer * input_count)(*(tensor.data_ptr() for tensor in inputs))
    output_pointer = result.data_ptr()
    size = result.numel()
    stream = torch.cuda.current_stream(result.device).cuda_stream

    def launch():
        error = launch_kernel(input_pointers, input_count, output_pointer, size, blocks, threads, stream)
        if error is not None:
            raise RuntimeError(f"CUDA launch failed for {name}: {error.decode()}")

    return launch


def triton_launcher(name, inputs, result, blocks, threads):
    try:
        kernel = getattr(import_module(f"triton_kernels.{name}"), name)
    except (ImportError, AttributeError) as error:
        raise RuntimeError(f"Could not load Triton kernel {name}: {error}") from error
    size = result.numel()

    def launch():
        return kernel[(blocks,)](*inputs, result, size, BLOCK_SIZE=threads)

    return launch


def check_output(launch, result, expected, output_tail):
    sentinel = -12345.0
    result.fill_(float("nan"))
    output_tail.fill_(sentinel)
    compiled = launch()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    overwritten = torch.count_nonzero(output_tail != sentinel).item()
    if overwritten:
        raise AssertionError(f"Kernel overwrote {overwritten} values past the end of its output.")
    return compiled


def benchmark(name, launch, size, payload_bytes, example):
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
    flops = example.flops_per_element * size
    gflops_per_second = flops / (mean_ms * 1e6)
    arithmetic_intensity = flops / payload_bytes
    comparisons = example.comparisons_per_element * size
    comparison_summary = f", {comparisons:,} comparisons/launch" if comparisons else ""
    print(
        f"{name} ({measured_runs} launches): "
        f"{mean_ms:.3f} ms/launch, {bandwidth:.3f} GB/s effective bandwidth, "
        f"{flops:,} FLOPs/launch, {gflops_per_second:.3f} GFLOP/s, "
        f"{arithmetic_intensity:.4f} FLOP/B{comparison_summary}",
        flush=True,
    )


def run_example(args, kernel):
    example = EXAMPLES[kernel]
    size = 4 * 1024 * 1024 + 3 if args.benchmark or args.memory else 4099
    indices = torch.arange(size, device="cuda", dtype=torch.float32)
    inputs = example.make_inputs(indices)
    expected = example.reference(*inputs)
    threads = 256
    blocks = (size + threads - 1) // threads
    capacity = blocks * threads
    padding = capacity - size
    if padding:
        # Keep stray lanes inside allocated memory while the launch still sees the logical size.
        inputs = tuple(torch.nn.functional.pad(tensor, (0, padding))[:size] for tensor in inputs)
    output = torch.empty(capacity, dtype=indices.dtype, device=indices.device)
    result = output[:size]
    if args.backend == "cuda":
        label = f"CUDA {example.name}"
        launch = cuda_launcher(args.cuda_library, kernel, inputs, result, blocks, threads)
    else:
        label = f"Triton {example.name}"
        launch = triton_launcher(kernel, inputs, result, blocks, threads)

    compiled = check_output(launch, result, expected, output[size:])

    if args.benchmark:
        read_bytes, write_bytes = global_payload_bytes(inputs, result)
        benchmark(label, launch, size, read_bytes + write_bytes, example)
    elif args.memory:
        report_memory(label, kernel, args.cuda_library, compiled, inputs, result)
    else:
        print(f"{label} passed for {result.numel()} elements", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Check, benchmark, or inspect CUDA C++ and Triton kernels.")
    parser.add_argument("kernel", nargs="?", choices=("all", *EXAMPLES), default="all",
                        help="Select a kernel (default: all).")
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

    kernels = tuple(EXAMPLES) if args.kernel == "all" else (args.kernel,)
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
