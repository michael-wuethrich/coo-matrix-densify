import numpy as np
import cupy as cp

from abc import ABC, abstractmethod
from datastructures import SparseMatrixConfig, CooMatrix
import raw_kernels as rk

import cuda.compute
from cuda.compute import OpKind


divCeil = lambda x, y: (x + y - 1) // y


class KernelWrapper(ABC):
    def __init__(self):
        self._kernel: cp.RawKernel = None
        self._matrix_config: SparseMatrixConfig = None
        self._n_threads: tuple = None
        self._n_blocks: tuple = None

    @abstractmethod
    def set_matrix_config(self, matrix_config: SparseMatrixConfig) -> None:
        pass
    
    @abstractmethod
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray) -> None:
        pass
    
    @abstractmethod
    def to_str(self) -> str:
        pass
    
    def check_kernel_inputs(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray): 
        assert(self._matrix_config is not None), "Matrix configuration not set. Call set_matrix_config() before run()."
        cfg = self._matrix_config
        assert (cfg.__dict__ == coo_matrix.matrix_cfg.__dict__), "Matrix configuration of COO matrix does not match the matrix configuration set in the kernel wrapper."
        assert(dense_matrix.shape == (cfg.stack_size, cfg.n_rows, cfg.n_cols)), f"Dense matrix shape {dense_matrix.shape} does not match expected shape {(cfg.stack_size, cfg.n_rows, cfg.n_cols)}."
        
    def _make_args(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray) -> tuple:
        cfg = self._matrix_config
        fn_args = (
            dense_matrix.reshape(-1),
            coo_matrix.rows,
            coo_matrix.cols,
            coo_matrix.values.reshape(-1),
            np.int32(cfg.stack_size),
            np.int32(cfg.stack_stride),
            np.int32(cfg.nnz_per_block),
            np.int32(cfg.n_rows),
            np.int32(cfg.n_cols),
            np.int32(0),
            np.int32(cfg.row_offset),
            np.int32(cfg.col_offset),
        )
        return (self._n_blocks, self._n_threads, fn_args)


class AlexKernelWrapper(KernelWrapper):
    def __init__(self):
        super().__init__()
        self._kernel = rk._alex
        self._n_threads = (1024, 1, 1)
        
    def set_matrix_config(self, matrix_config: SparseMatrixConfig):
        self._matrix_config = matrix_config
        self._n_blocks = (divCeil(self._matrix_config.stack_size * self._matrix_config.nnz_per_block, self._n_threads[0]), 1, 1)
        
    def to_str(self):
        return "alex"
    
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):
        dense_matrix.fill(0)
        self._kernel(*self._make_args(coo_matrix, dense_matrix)) 


class MinGmemLoadsKernelWrapper(KernelWrapper):
    def __init__(self):
        super().__init__()
        self._kernel = rk._min_gmem_loads
        self._n_threads = (1024, 1, 1)
        
    def set_matrix_config(self, matrix_config: SparseMatrixConfig): 
        self._matrix_config = matrix_config
        self._n_blocks = (divCeil(self._matrix_config.nnz_per_block, self._n_threads[0]), 1, 1)
        
    def to_str(self):
        return "min_gmem_loads"
    
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):
        dense_matrix.fill(0)
        self._kernel(*self._make_args(coo_matrix, dense_matrix))


class GeneralizedGmemLoadsKernelWrapper(KernelWrapper):
    """
    Params: 
        stacks_per_thread (int): The number of stacks a single thread loads. Set to -1 if a single thread should load all stacks.
        unroll_factor (int): The unroll factor by which to unroll the for-loop within the generalized_gmem_loads CUDA code. Set to -1 if no unrolling should be done
        n_regs (int): The maximum number of registers the kernel should use. Set to 32 if 2048 threads should fit onto a single GH200 streaming multiprocessor
        store_cache_streaming (bool): Indicates caching behaviour of stores to 'block' matrix. Must be '0' or '1' exactly.
        load_cache_all (bool): Indicates caching behaviour of loads from 'rows' and 'cols' arrays. Must be '0' or '1' exactly.
        n_threads_x (int): Number of threads per block in x-dimension
        n_threads_y (int): Number of threads per block in y-dimension
    """
    def __init__(self, 
                 stacks_per_thread: int=1, 
                 unroll_factor: int=-1, 
                 n_regs: int=32, 
                 store_cache_streaming: bool=False, 
                 load_cache_all: bool=False, 
                 n_threads_x: int=128, 
                 n_threads_y: int=8):
        
        super().__init__()
        if not isinstance(stacks_per_thread, int): 
            raise ValueError(f"type(stacks_per_thread) is {type(stacks_per_thread)}, but must be 'int'.")
        if stacks_per_thread != -1 and stacks_per_thread < 1: 
            raise ValueError(f"stacks_per_thread is {stacks_per_thread}, but must be >= 1 or -1 if a single thread should load the entire stack.")
        if not isinstance(unroll_factor, int): 
            raise ValueError(f"type(unroll_factor) is {type(unroll_factor)}, but must be 'int'.")
        if not isinstance(n_regs, int): 
            raise ValueError(f"type(n_regs) is {type(n_regs)}, but must be 'int'.")
        if n_regs <= 16: 
            raise ValueError(f"n_regs is {n_regs}, but must be >= 16.")
        if not isinstance(store_cache_streaming, bool): 
            raise ValueError(f"type(store_cache_streaming) is {type(store_cache_streaming)}, but must be 'bool'.")
        if not isinstance(load_cache_all, bool): 
            raise ValueError(f"type(store_cache_streaming) is {type(load_cache_all)}, but must be 'bool'.")
        if not isinstance(n_threads_x, int):
            raise ValueError(f"type(n_threads_x) is {type(n_threads_x)}, but should be 'int'.")
        if not isinstance(n_threads_y, int):
            raise ValueError(f"type(n_threads_y) is {type(n_threads_y)}, but should be 'int'.")
        if n_threads_x * n_threads_y < 1 or n_threads_x * n_threads_y > 1024: 
            raise ValueError("Product n_threads_x * n_threads_y must be in interval [1, 1024].")
        
        self._stacks_per_thread = stacks_per_thread
        self._unroll_factor = unroll_factor
        self._n_regs = n_regs
        self._stcs = 1 if store_cache_streaming else 0
        self._ldca = 1 if store_cache_streaming else 0
        self._n_threads_x = n_threads_x
        self._n_threads_y = n_threads_y

        self._kernel_name = f"generalized_gmem_loads<{self._stacks_per_thread}, {self._unroll_factor}, {self._n_regs}, {self._stcs}, {self._ldca}>"
        self._kernel = rk._get_generalized_gmem_loads_raw_kernel(name_expression=(self._kernel_name,))
        
        self._n_threads = (n_threads_x, n_threads_y, 1)
        self._stacks_per_thread = stacks_per_thread
    
    def set_matrix_config(self, matrix_config: SparseMatrixConfig):
        self._matrix_config = matrix_config
        
        # Some workaround to allow unlogical value of stacks_per_thread = -1
        if self._stacks_per_thread == -1: 
            self._stacks_per_thread = matrix_config.stack_size
            ker_name = f"generalized_gmem_loads<{self._stacks_per_thread}, {self._unroll_factor}, {self._n_regs}, {self._stcs}, {self._ldca}>"
            self._kernel = rk._get_generalized_gmem_loads_raw_kernel(name_expression=(ker_name,))
        
        # n_threads = (Tx, Ty)
        # n_blocks = (divCeil(nnz_per_block, Tx), divCeil(stack_size, Ty * S))
        self._n_blocks = (divCeil(self._matrix_config.nnz_per_block, self._n_threads[0]), 
                         divCeil(self._matrix_config.stack_size, self._n_threads[1] * self._stacks_per_thread), 1)
        
    def to_str(self):
        return f"{self._kernel_name}_{self._n_threads[0]}x{self._n_threads[1]}x{self._n_threads[2]}"
        
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray):        
        dense_matrix.fill(0)
        self._kernel(*self._make_args(coo_matrix, dense_matrix))
        

class DensifyBM1LKernelWrapper(KernelWrapper): 
    pass

class MemsetKernelWrapper(KernelWrapper): 
    def __init__(self):
        super().__init__()
        
    def set_matrix_config(self, matrix_config: SparseMatrixConfig):
        self._matrix_config = matrix_config
        
    def to_str(self):
        return "memset_zero"
    
    def run(self, coo_matrix: CooMatrix, dense_matrix: cp.ndarray): 
        dense_matrix.fill(0)


class SparsifyBM1L: 
    
    # TODO: Rework this, it is just a sketch so far!
    def sparsify(): 
        T = cp.empty(shape=Bx * 32, dtype=cp.uint32)
        nnz64 = cp.empty(shape=Bx * 16 + 1, dtype=cp.int32)
        nnz64[-1] = 0
        dense = dense
        
        
        rk._binarification()
        
        baseptr_data = cp.empty(shape=Bx * 16 + 1, dtype=cp.int32)
        h_init = np.array([0], dtype=cp.int32)
        cuda.compute.exclusive_scan(d_in=nnz64, d_out=baseptr_data, op=OpKind.PLUS, h_init=h_init)
        nnz = baseptr_data[-1]
        
        data = cp.empty(shape=nnz * stack_size, dtype=cp.complex128)
        num_selected = cp.empty(shape=1, dtype=cp.int64)
        
        def is_zero(a):
            return a == 0
        
        cuda.compute.algorithms.select(d_in=dense, 
                                       d_out=data, 
                                       d_num_selected_out=num_selected, 
                                       cond=is_zero, 
                                       num_items=len(dense))
        
        return T, baseptr_data, data
        
        
        

    
        
    