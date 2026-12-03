import triton
import triton.language as tl


@triton.jit
def matmul(left_ptr, right_ptr, result_ptr, m, n, k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pass
