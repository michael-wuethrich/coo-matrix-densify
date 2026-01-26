import cupy as cp
import numpy as np

class SparseMatrixConfig: 
    def __init__(self,
                 sparsity, 
                 stack_size,
                 n_rows,
                 n_cols, 
                 row_offset=1610, 
                 col_offset=2000):
        
        self.sparsity = sparsity
        self.stack_size = stack_size
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.row_offset = row_offset
        self.col_offset = col_offset
        
        self.density = 1 - self.sparsity
        self.nnz_per_block = int(self.n_rows * self.n_cols * self.density)
        # Attention: stack_stride = len(rows) = len(cols) =(in this program!)= nnz_per_per_block
        # This only holds because rows, cols arrays only store a single block! 
        # In quatrex, they store multiple blocks and their location is indicated with the 'block_start' and 'nnz_per_block' parameters
        self.stack_stride = int(self.n_rows * self.n_cols * self.density)
        
    

class CooMatrix:
    def __init__(self, matrix_cfg: SparseMatrixConfig):
        self.matrix_cfg = matrix_cfg
        self.rows: cp.ndarray = None
        self.cols: cp.ndarray = None
        self.values: cp.ndarray = None
            
    def make_uniform(self, 
                     a=-1610, 
                     b=1610, 
                     sorted=True):
        """
        Initialize the COO arrays (rows, cols, values) with uniformly distributed random values in the range [a, b].
        If sorted=True, the rows and cols arrays are sorted in row-major order.
        Params:
            a (float): Lower bound of the uniform distribution. Default: -1610
            b (float): Upper bound of the uniform distribution. Default: 1610
            sorted (bool): Whether to sort the rows and cols arrays in row-major order. Default: True
        """
        cfg = self.matrix_cfg
        indices = cp.arange(cfg.n_rows * cfg.n_cols, dtype=cp.int32)
        sparse_indices = cp.random.choice(indices, size=cfg.nnz_per_block, replace=False)
        if sorted: 
            sparse_indices = cp.sort(sparse_indices)
        self.rows = sparse_indices // cfg.n_cols + cfg.row_offset
        self.cols = sparse_indices % cfg.n_cols + cfg.col_offset
        assert cp.all((self.cols >= cfg.col_offset) & (self.cols < cfg.col_offset + cfg.n_cols))

        rng = cp.random.default_rng()
        real = rng.uniform(low=-a, high=b, size=cfg.nnz_per_block * cfg.stack_size, dtype=np.float64)
        imag = rng.uniform(low=-a, high=b, size=cfg.nnz_per_block * cfg.stack_size, dtype=np.float64)
        self.values = real + 1j * imag
        print("\tn_rows=", self.rows.shape, "n_cols=", self.cols.shape, "n_values=", self.values.shape)
        print("\tvalues dtype:", self.values.dtype, ", values[0]:", self.values[0])


class Result:
    def __init__(self, cpu_times_ms: np.ndarray, gpu_times_ms: np.ndarray):
        self.cpu_times_ms = cpu_times_ms
        self.gpu_times_ms = gpu_times_ms
    
    def reduce_cpu(self, reduce: str) -> float:
        return self._reduce(reduce, self.cpu_times_ms)
            
    def reduce_gpu(self, reduce: str) -> float: 
        return self._reduce(reduce, self.gpu_times_ms) 
        
    def _reduce(self, reduce: str, a: np.ndarray) -> float:
        if reduce == "mean":
            return np.mean(a)
        elif reduce == "median":
            return np.median(a)
        elif reduce == "min":
            return np.min(a)
        elif reduce == "max":
            return np.max(a)
        else: 
            raise ValueError("Parameter 'reduce' must be one of 'mean', 'median', 'min', 'max'.")