import triton
import triton.language as tl


@triton.jit
def relu(input_ptr, result_ptr, size, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offsets < size
    x = tl.load(input_ptr + offsets, mask=in_bounds, other=0)
    x = tl.maximum(x, 0.0)
    tl.store(result_ptr + offsets, x, mask=in_bounds)
