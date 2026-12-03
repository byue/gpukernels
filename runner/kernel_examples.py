from collections.abc import Callable
from dataclasses import dataclass

import torch


Shape = tuple[int, ...]


@dataclass(frozen=True)
class LaunchGeometry:
    grid: Shape
    cuda_block: Shape
    triton_options: dict[str, int]
    padding_tile: int


def ceil_div(size, tile):
    return (size + tile - 1) // tile


def elementwise_geometry(shape):
    (size,) = shape
    tile = 256
    return LaunchGeometry((ceil_div(size, tile),), (tile,), {"BLOCK_SIZE": tile}, tile)


def matrix_geometry(shape):
    rows, columns = shape[:2]
    tile = 16
    return LaunchGeometry(
        (ceil_div(columns, tile), ceil_div(rows, tile)),
        (tile, tile),
        {"BLOCK_M": tile, "BLOCK_N": tile},
        tile,
    )


def vector_add_inputs(shape):
    (size,) = shape
    indices = torch.arange(size, device="cuda", dtype=torch.float32)
    return indices, 3 * indices - 7


def relu_inputs(shape):
    (size,) = shape
    indices = torch.arange(size, device="cuda", dtype=torch.float32)
    return (indices - size // 2,)


def matmul_inputs(shape):
    rows, columns, inner = shape
    generator = torch.Generator(device="cuda").manual_seed(0)
    left = torch.rand((rows, inner), dtype=torch.float32, device="cuda", generator=generator) - 0.5
    right = torch.rand((inner, columns), dtype=torch.float32, device="cuda", generator=generator) - 0.5
    return left, right


def matrix_add_inputs(shape):
    rows, columns = shape
    left, right = vector_add_inputs((rows * columns,))
    return left.view(shape), right.view(shape)


def matrix_transpose_inputs(shape):
    rows, columns = shape
    values = torch.arange(rows * columns, device="cuda", dtype=torch.float32)
    return (values.view(shape),)


@dataclass(frozen=True)
class KernelExample:
    name: str
    make_inputs: Callable[[Shape], tuple[torch.Tensor, ...]]
    reference: Callable[..., torch.Tensor]
    flop_count: Callable[[Shape], int]
    comparisons_per_element: int = 0
    check_shape: Shape = (4099,)
    benchmark_shape: Shape = (4 * 1024 * 1024 + 3,)
    geometry: Callable[[Shape], LaunchGeometry] = elementwise_geometry
    rtol: float = 0.0
    atol: float = 0.0
    include_in_all: bool = True


# Both backends use these inputs and references.
EXAMPLES = {
    "vector_add": KernelExample(
        name="vector add",
        make_inputs=vector_add_inputs,
        reference=torch.add,
        flop_count=lambda shape: shape[0],
    ),
    "relu": KernelExample(
        name="ReLU",
        make_inputs=relu_inputs,
        reference=torch.relu,
        flop_count=lambda shape: 0,
        comparisons_per_element=1,
    ),
    "matmul": KernelExample(
        name="matrix multiplication",
        make_inputs=matmul_inputs,
        reference=torch.matmul,
        flop_count=lambda shape: 2 * shape[0] * shape[1] * shape[2],
        check_shape=(37, 53, 29),
        benchmark_shape=(513, 769, 257),
        geometry=matrix_geometry,
        rtol=1e-4,
        atol=1e-4,
        include_in_all=False,
    ),
    "matrix_add": KernelExample(
        name="matrix addition",
        make_inputs=matrix_add_inputs,
        reference=torch.add,
        flop_count=lambda shape: shape[0] * shape[1],
        check_shape=(37, 53),
        benchmark_shape=(2049, 2047),
        geometry=matrix_geometry,
    ),
    "matrix_transpose": KernelExample(
        name="matrix transpose",
        make_inputs=matrix_transpose_inputs,
        reference=torch.t,
        flop_count=lambda shape: 0,
        check_shape=(37, 53),
        benchmark_shape=(2049, 2047),
        geometry=matrix_geometry,
    ),
}
