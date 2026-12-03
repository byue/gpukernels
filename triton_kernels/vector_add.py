import triton
import triton.language as tl


@triton.jit
def vector_add(x_ptr, y_ptr, result_ptr, size, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offsets < size
    x = tl.load(x_ptr + offsets, mask=in_bounds, other=0)
    y = tl.load(y_ptr + offsets, mask=in_bounds, other=0)
    tl.store(result_ptr + offsets, x + y, mask=in_bounds)
