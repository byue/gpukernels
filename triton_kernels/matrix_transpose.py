import triton
import triton.language as tl


@triton.jit
def matrix_transpose(input_ptr, result_ptr, m, n, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offset_x = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N) # (BLOCK_N,)
    offset_y = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M) # (BLOCK_M,)
    rows = offset_y[:, None] # (BLOCK_M,1)
    cols = offset_x[None, :] # (1, BLOCK_N)
    input_offsets = rows * n + cols # (BLOCK_M, BLOCK_N)
    x_bounds = offset_x < n # (BLOCK_N,)
    y_bounds = offset_y < m # (BLOCK_M,)
    mask = y_bounds[:, None] & x_bounds[None, :] # (BLOCK_M, BLOCK_N)
    input = tl.load(input_ptr + input_offsets, mask=mask, other=0) # (BLOCK_M, BLOCK_N)
    transposed_tile = tl.trans(input) # swap tile axes, (BLOCK_N, BLOCK_M)
    output_offsets = offset_x[:, None] * m + offset_y[None, :]  # shape: (BLOCK_N, BLOCK_M)
    output_mask = x_bounds[:, None] & y_bounds[None, :]          # shape: (BLOCK_N, BLOCK_M)
    tl.store(result_ptr + output_offsets, transposed_tile, mask=output_mask)






