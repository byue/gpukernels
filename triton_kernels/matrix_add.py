import triton
import triton.language as tl


@triton.jit
def matrix_add(left_ptr, right_ptr, result_ptr, m, n, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offset_x = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N) # (BLOCK_N,)
    offset_y = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M) # (BLOCK_M,)
    rows = offset_y[:, None] # (BLOCK_M,1)
    cols = offset_x[None, :] # (1, BLOCK_N)
    offsets = rows * n + cols # (BLOCK_M, BLOCK_N)
    x_bounds = offset_x < n # (BLOCK_N,)
    y_bounds = offset_y < m # (BLOCK_M,)
    mask = y_bounds[:, None] & x_bounds[None, :] # (BLOCK_M, BLOCK_N)
    left = tl.load(left_ptr + offsets, mask=mask, other=0) # (BLOCK_M, BLOCK_N)
    right = tl.load(right_ptr + offsets, mask=mask, other=0) # (BLOCK_M, BLOCK_N)
    result = left + right
    tl.store(result_ptr + offsets, result, mask=mask)