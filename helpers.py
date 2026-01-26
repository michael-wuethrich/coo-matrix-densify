import cupy as cp
import numpy as np

import raw_kernels as rk


def ravel_idx(t1: tuple, t2: tuple) -> int:
    if len(t1) != len(t2):
        raise ValueError("Input tuples must have the same length.")
    
    prefix_product_right = 1
    prod = 0
    for i in range(len(t1)-1, -1, -1):
        prod += t1[i] * prefix_product_right
        prefix_product_right *= t2[i]
    return prod


def flush_GPU_L2_cache():
    attr = cp.cuda.Device().attributes
    L2_size = cp.cuda.Device().attributes['L2CacheSize']
    
    n = int(1.05 * (L2_size / cp.dtype(cp.int32).itemsize))
    A = cp.full(shape=(n,), fill_value=42, dtype=cp.int32)
    B = cp.empty_like(A)
    
    rk._flush_L2_kernel((132,), (1024,), (A, B, n))
    
    del A; del B
    mem_pool = cp.get_default_memory_pool()
    mem_pool.free_all_blocks()


def format_number(x: float) -> str:
    """Format numbers with dynamic width rules and k/M/G suffixes."""
    abs_x = abs(x)
    sign = -1 if x < 0 else 1

    # Determine scale and suffix
    if abs_x < 1_000:
        scale = 1
        suffix = ""
    elif abs_x < 1_000_000:
        scale = 1_000
        suffix = "k"
    elif abs_x < 1_000_000_000:
        scale = 1_000_000
        suffix = "M"
    else:
        scale = 1_000_000_000
        suffix = "G"

    # Signed scaled value
    v = (abs_x / scale) * sign
    
    # Determine output format
    abs_v = abs(v)
    if abs_v < 10:
        return f"{v:0.2f}{suffix}"     # d.dd / d.ddk / d.ddM / d.ddG
    elif abs_v < 100:
        return f"{v:0.1f}{suffix}"     # dd.d / dd.dk / dd.dM / dd.dG
    else:
        return f"{v:0.0f}{suffix}"     # ddd / dddk / dddM / dddG
