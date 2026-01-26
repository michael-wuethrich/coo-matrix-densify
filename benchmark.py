import os
import numpy as np
import cupy as cp
from cupyx.profiler import benchmark

import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors

from datetime import datetime

from datastructures import SparseMatrixConfig, CooMatrix, Result
import kernelWrappers
from helpers import ravel_idx, flush_GPU_L2_cache, format_number

divCeil = lambda x, y: (x + y - 1) // y

class Benchmark:
    
    def __init__(self,
                 kernels: dict, # was dict of Kernels(Enum): KernelWrapper -> make it dict { str:KernelWrapper}
                 n_warmup: int = 2, 
                 n_repeat: int = 10,
                 device_id = 0):
        """
        Create uninitialized instance of class Benchmark. 
        Parameters:
            n_warmup (int): Number of warmup runs before timing. Default: 2
            n_repeat (int): Number of timed runs. Default: 10
            device_id (int): ID of the GPU device to use. Default: 0
        """
        cp.cuda.Device(device_id).use()
        
        # Check kernels input
        if not isinstance(kernels, dict):
            raise ValueError("Parameter 'kernels' must be of type dict.")
        if not all(isinstance(key, str) for key in kernels.keys()):
            raise ValueError("All keys of dict kernels must be of type 'str'")
        
        self.kernels = kernels
        self.n_warmup = n_warmup
        self.n_repeat = n_repeat
        self.device_id = device_id
        self.matrix_cfgs: np.ndarray = None
        self.results = {} # dict of np.ndarrays of Result objects
        
        self.sparsities: np.ndarray = None
        self.stack_sizes: np.ndarray = None
        self.n_rows: np.ndarray = None
        self.n_cols: np.ndarray = None
        
        self.out_dir: str = None
        
        
    def generate_matrix_configs_cartesian(self, 
                                          sparsities: np.ndarray, 
                                          stack_sizes: np.ndarray, 
                                          n_rows: np.ndarray, 
                                          n_cols: np.ndarray):
        """
        Generate benchmark configurations according to the cartesian product between all input parameter lists.
        Parameters:
            sparsities (np.ndarray): 1D array of sparsity values to benchmark.
            stack_sizes (np.ndarray): 1D array of stack sizes to benchmark.
            n_rows (np.ndarray): 1D array of number of rows to benchmark.
            n_cols (np.ndarray): 1D array of number of columns to benchmark.
        """ 
        if sparsities.ndim != 1 or stack_sizes.ndim != 1 or n_rows.ndim != 1 or n_cols.ndim != 1:
            raise ValueError("All input arrays must be one dimensional.")
        if len(n_rows) != len(n_cols):
            raise ValueError("Arrays 'n_rows' and 'n_cols' must be arrays of equal size.")
        
        # Create SparseMatrixConfig objects according to cartesian product between 'sparsities', 'stack_sizes', 'row_col_pairs'  
        cfg_shape = (len(sparsities), len(stack_sizes), len(n_rows))
        row_col_pairs = np.vstack((n_rows, n_cols)).T
        self.matrix_cfgs = np.array( [ [ [SparseMatrixConfig(sp, ss, nr, nc) for (nr, nc) in row_col_pairs] for ss in stack_sizes] for sp in sparsities])
        assert self.matrix_cfgs.shape == cfg_shape, "Shape mismatch in generated matrix configurations."
        assert self.matrix_cfgs.dtype == np.object_, f"Output type should be object"
        
        self.results = { name : np.empty(shape=cfg_shape, dtype=object) for name in self.kernels.keys() } 
        
        self.sparsities = sparsities
        self.stack_sizes = stack_sizes
        self.n_rows = n_rows
        self.n_cols = n_cols
    
    def verify_correctness_all(self, golden: str, verbose=False): 
        for idx, cfg in np.ndenumerate(self.matrix_cfgs): 
            if (verbose):
                print(f"\nVerifying Correctness {ravel_idx(idx, self.matrix_cfgs.shape)+1}/{np.prod(self.matrix_cfgs.shape)}:", flush=True)
                print(f"\tidx={idx}\tsparsity={cfg.sparsity}\tstack_size={cfg.stack_size}\tn_rows={cfg.n_rows}\tn_cols={cfg.n_cols}", flush=True)
            self.verify_correctness(golden, idx)
    
    def verify_correctness(self, golden: str, idx: tuple = None) -> None: 
        """
        Compares the dense output matrices to verify output of all kernels in self.kernels. If at least one kernel implementation is wrong, the program exits.
        
        Params: 
            golden (str): Name of the kernel whose output is assumed as the ground truth.
            idx (tuple): Index of matrix configuration for which to test. If none is specified, an index is chosen at random.
        """
        
        if idx is None: 
            i = np.random.randint(arr.size)
            idx = np.unravel_index(i, self.matrix_cfgs.shape)
        
        if not self._is_gpu_gmem_large_enough(idx, verify=True) or not self._no_int32_overflow_dense_matrix(idx):
            print(f"\tCannot verify correctness for idx={idx}")
            return
        
        cfg = self.matrix_cfgs[idx]
        coo_matrix = CooMatrix(cfg)
        coo_matrix.make_uniform()
        dense_matrices = {}
        
        # Compute output for all kernels
        for name, kernel_wrapper in self.kernels.items():
            if name == "sol":
                continue
            
            dense_matrix = cp.empty(shape=(cfg.stack_size, cfg.n_rows, cfg.n_cols), dtype=cp.complex128)
            kernel_wrapper.set_matrix_config(cfg)
            kernel_wrapper.run(coo_matrix, dense_matrix)
            dense_matrices[name] = dense_matrix
        
        # Compare output matrices
        golden = dense_matrices[golden]
        are_outputs_equal = { name:cp.all(golden == dense).item() for name, dense in dense_matrices.items()}
        for name, is_equal in are_outputs_equal.items():
            if not is_equal:
                print(f"\tError: Output for kernel {name} is not equal to kernel {golden}")
                
        # Exit if any mismatch
        if not all(are_outputs_equal.values()):
            exit(1)
        else:
            print(f"\tSuccess: All kernel outputs match for config idx={idx}, sparsity={cfg.sparsity}, stack_size={cfg.stack_size}, n_rows={cfg.n_rows}, n_cols={cfg.n_cols}")
        
    
    def run_single(self, idx: tuple, verbose=False):
        """
        Run all kernels + speed-of-light estimation for a single matrix configuration specified by idx.
        
        Params: 
            idx (tuple): Index to select matrix configuration within self.matrix_cfg
        Side effects:
            Stores instances of class Result() in self.results[all_kernels][idx]
        """    
        # Free all unused blocks inside cupys's memory pool
        mem_pool = cp.get_default_memory_pool()
        mem_pool.free_all_blocks()
        
        # Only run for sparse matrix configs which 1.) fit onto the GPU and 2.) whose dense matrix can be indexed with an int
        if self._is_gpu_gmem_large_enough(idx) and self._no_int32_overflow_dense_matrix(idx): 
            cfg = self.matrix_cfgs[idx]
            coo_matrix = CooMatrix(cfg)
            coo_matrix.make_uniform()
            
            # Run all kernels inside kernels dict
            for name, kernel_wrapper in self.kernels.items():
                if verbose: 
                    print(f"\trunning '{name}'", flush=True)
                if name == "sol": 
                    t_sol = self.estimate_speed_of_light_ms(idx)
                    cpu_times_ms = np.full(shape=(self.n_repeat,), fill_value=t_sol, dtype=np.float64)
                    gpu_times_ms = np.full(shape=(self.n_repeat,), fill_value=t_sol, dtype=np.float64)
                    self.results[name][idx] = Result(cpu_times_ms, gpu_times_ms)
                else:
                    kernel_wrapper.set_matrix_config(cfg)
                    cpu_times_ms = np.empty(shape=(self.n_repeat,), dtype=np.float64)
                    gpu_times_ms = np.empty(shape=(self.n_repeat,), dtype=np.float64)
                    
                    # Warmup runs
                    for _ in range(self.n_warmup):
                        dense_matrix = cp.empty(shape=(cfg.stack_size, cfg.n_rows, cfg.n_cols), dtype=cp.complex128)
                        kernel_wrapper.check_kernel_inputs(coo_matrix, dense_matrix)
                        kernel_wrapper.run(coo_matrix, dense_matrix)
                        del dense_matrix
                        flush_GPU_L2_cache()
                    
                    # Timed runs
                    for i in range(self.n_repeat):
                        dense_matrix = cp.empty(shape=(cfg.stack_size, cfg.n_rows, cfg.n_cols), dtype=cp.complex128)
                        results_s = benchmark(kernel_wrapper.run, args=(coo_matrix, dense_matrix), n_repeat=1, n_warmup=0)
                        del dense_matrix
                        flush_GPU_L2_cache()
                        cpu_times_ms[i] = results_s.cpu_times[0] * 1000
                        gpu_times_ms[i] = results_s.gpu_times[0] * 1000
                        
                    self.results[name][idx] = Result(cpu_times_ms, gpu_times_ms)
                    cp.cuda.runtime.deviceSynchronize()
            del coo_matrix  
        
        # If a sparse matrix config is "illegal", store NaN values in results array
        else:
            if verbose:
                print(f"\tskipping idx={idx} due to insufficient GPU memory or int32 overflow risk.", flush=True)
            cpu_times_ms = np.full(shape=(self.n_repeat,), fill_value=np.nan, dtype=np.float64)
            gpu_times_ms = np.full(shape=(self.n_repeat,), fill_value=np.nan, dtype=np.float64)
            for name in self.kernels.keys():  
                self.results[name][idx] = Result(cpu_times_ms, gpu_times_ms)
    
    def run_all(self, verbose=False):
        for idx, cfg in np.ndenumerate(self.matrix_cfgs):
            if (verbose):
                print(f"\nRunning Benchmark {ravel_idx(idx, self.matrix_cfgs.shape)+1}/{np.prod(self.matrix_cfgs.shape)}:", flush=True)
                print(f"\tidx={idx}\tsparsity={cfg.sparsity}\tstack_size={cfg.stack_size}\tn_rows={cfg.n_rows}\tn_cols={cfg.n_cols}", flush=True)
            self.run_single(idx, verbose=verbose)

            
    def estimate_speed_of_light_ms(self, idx: tuple) -> float:  
        """
        Estimate the theoretical lower bound on execution time (speed of light) in miliseconds as:
            t_sol = t_mem_transfer = (bytes_load + bytes_store) / bandwidth
        This execution time model is heavily simplified and holds best for large input sizes. 
            
        Parameters:
            idx (tuple): Index of the configuration in matrix_cfgs.
            unit (str): Unit of the returned value. Possible values are "ms", "us" and "ns". Default is "us".
        Returns:
            float: Estimated speed of light in the specified unit.
        """
        cfg = self.matrix_cfgs[idx]
        
        dev_prop = cp.cuda.Device().attributes
        mem_clock_rate_khz = dev_prop['MemoryClockRate']
        mem_bus_width_bytes = dev_prop['GlobalMemoryBusWidth'] // 8 
        mem_bandwidth_bytes_per_ms = mem_bus_width_bytes * mem_clock_rate_khz * 2  # DDR
        
        n_bytes_load = 2 * cfg.nnz_per_block * np.dtype(np.int32).itemsize + cfg.stack_size * cfg.nnz_per_block * np.dtype(np.complex128).itemsize
        n_bytes_store = cfg.stack_size * cfg.n_rows * cfg.n_cols * np.dtype(np.complex128).itemsize
        
        t_sol_ms = (n_bytes_load + n_bytes_store) / mem_bandwidth_bytes_per_ms
        return t_sol_ms
    
      
    def _is_gpu_gmem_large_enough(self, idx: tuple, verify: bool=False) -> bool:
        cfg = self.matrix_cfgs[idx]
        
        size_rows = cfg.nnz_per_block * np.dtype(np.int32).itemsize
        size_cols = size_rows
        size_values = cfg.stack_size * cfg.nnz_per_block * np.dtype(np.complex128).itemsize
        size_dense = cfg.stack_size * cfg.n_rows * cfg.n_cols * np.dtype(np.complex128).itemsize
        
        free_mem, total_mem = cp.cuda.runtime.memGetInfo()
        
        required_mem = None
        if verify == True: 
            n_dense = sum(map(lambda k: k != "sol", self.kernels.keys()))
            required_mem = size_rows + size_cols + size_values + n_dense * size_dense   
        else: 
            required_mem = size_rows + size_cols + size_values + size_dense
        
        print(f"\tRequired GPU memory: {required_mem / 1e9:.2f} GB, Free GPU memory: {free_mem / 1e9:.2f} GB, 95% of free GPU memory: {0.95*free_mem / 1e9:.2f} GB")
        return 0.95*free_mem >= required_mem
    
    
    def _no_int32_overflow_dense_matrix(self, idx: tuple): 
        cfg = self.matrix_cfgs[idx]
        return cfg.stack_size * cfg.n_rows * cfg.n_cols <= 2**31-1
    
    
    def plot_heatmap_all(self, reduce="mean"):
        
        # Plot all GPU and CPU times (except speed-of-light) vs. alex_baseline
        for kernel_name in self.results.keys():
            if kernel_name == "alex" or kernel_name == "sol":
                continue
            else:
                self.plot_heatmap(kernel=kernel_name, 
                                  baseline="alex",
                                  plot_cpu_time=True,
                                  plot_gpu_time=True, 
                                  reduce=reduce,)
        
        # Plot all GPU times vs. speed-of-light
        for kernel_name in self.results.keys():
            if kernel_name == "sol":
                continue
            else:
                self.plot_heatmap(kernel=kernel_name, 
                                  baseline="sol", 
                                  plot_cpu_time=False, 
                                  plot_gpu_time=True,
                                  reduce=reduce,)
                
        
    def plot_heatmap(self, 
                     kernel: str,
                     baseline: str,
                     plot_cpu_time: bool, 
                     plot_gpu_time: bool,
                     reduce="mean"):
        
        if not plot_cpu_time and not plot_gpu_time:
            print("Nothing to plot.")
            return
        
        # Reduce results; compute speedup; plot heatmaps
        if plot_cpu_time:
            kernel_cpu = np.vectorize(lambda result: result.reduce_cpu(reduce))(self.results[kernel])
            baseline_cpu = np.vectorize(lambda result: result.reduce_cpu(reduce))(self.results[baseline])
            assert kernel_cpu.shape == baseline_cpu.shape, "Shape mismatch between kernel and baseline results."
            speedup_cpu = baseline_cpu / kernel_cpu
            
            out_name = f"speedup_cpu_{kernel}_vs_{baseline}__reduce_{reduce}.png"
            self._plot_heatmap(speedup_cpu, out_name)
            
        if plot_gpu_time: 
            kernel_gpu = np.vectorize(lambda result: result.reduce_gpu(reduce))(self.results[kernel])
            baseline_gpu = np.vectorize(lambda result: result.reduce_gpu(reduce))(self.results[baseline])
            assert kernel_gpu.shape == baseline_gpu.shape, "Shape mismatch between kernel and baseline results."
            speedup_gpu = baseline_gpu / kernel_gpu
            
            out_name = f"speedup_gpu_{kernel}_vs_{baseline}__reduce_{reduce}.png"
            self._plot_heatmap(speedup_gpu, out_name)
        

    def _plot_heatmap(self, 
                      speedup: np.ndarray, 
                      out_name: str,):
        
        ma_speedup = np.ma.masked_invalid(speedup)
        
        # Build a red→white→green diverging colormap centered at 1
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "red_white_green",
            [
                (0.0, "#8b0000"),   # dark red
                (0.4, "#ff6666"),   # red
                (0.5, "white"),       # center
                (0.6, "#66ff66"),   # green
                (1.0, "#006400"),   # dark green
            ]       
        )
        
        vmin = ma_speedup.min()
        vmax = ma_speedup.max()
        
        # Symmetrize around 1.0
        max_dev = max(abs(vmin - 1.0), abs(vmax - 1.0))
        norm = mcolors.TwoSlopeNorm(vcenter=1.0, vmin=1.0 - max_dev, vmax=1.0 + max_dev)
        
        plt_n_cols = 4
        plt_n_rows = divCeil(len(self.stack_sizes), plt_n_cols)
        # TODO: redo this do dynamically scale width and heigth according to how many elements there are on the axis
        fig_width = 5 * plt_n_cols 
        fig_height = 5 * plt_n_rows
        fig, axes = plt.subplots(plt_n_rows, plt_n_cols, figsize=(fig_width, fig_height), squeeze=False)

        for i, sparsity in enumerate(self.sparsities):
            ax = axes.flat[i]
            speedup = ma_speedup[i, :, :]
            annot_matrix = np.vectorize(format_number)(speedup)
            
            sns.heatmap(
                speedup,
                ax=ax,
                cmap=cmap, 
                norm=norm,
                cbar=True,
                annot=annot_matrix,            
                fmt="",             
                annot_kws={"fontsize": 8},)
            
            
            ax.set_xlabel("(n_rows, n_cols)")
            ax.set_xticks(ticks = np.arange(len(self.n_rows)) + 0.5, 
                          labels = list(zip(self.n_rows.tolist(), self.n_cols.tolist())), 
                          rotation = 45, 
                          ha = "right", 
                          rotation_mode = "anchor")
            
            ax.set_ylabel("stack_size")
            ax.set_yticks(ticks = np.arange(len(self.stack_sizes)) + 0.5, 
                          labels = self.stack_sizes, 
                          rotation = 0, 
                          ha = "right", 
                          rotation_mode = "anchor")
            
            ax.set_title(f"sparsity={sparsity:.2f}")


        plt.tight_layout()
        
        # Save output. If out_dir does not exist –> create it
        try:
            fig.savefig(f"{self.out_dir}/{out_name}", dpi=300)
        except FileNotFoundError:
            self._create_out_dir()
            os.makedirs(self.out_dir, exist_ok=True)
            fig.savefig(f"{self.out_dir}/{out_name}", dpi=300)
      
    
    def save_results_to_csv(self):
        # Output: sparsity, stack_size, n_rows, n_cols, kernel_i_cpu [ms], kernel_i_gpu [ms]
        
        # Create and open csv file at results/results_date_xxx_time_xxx/results_n_repeat_xx_n_warmup_xx
        # For each kernel in self.kernels, do: 
        #   get cfg from self.matrix_cfgs
        #   based on cfg: compute string for sparsity, stack_size, n_rows, n_cols
        #   get corresponding result from result dict
        #   based on result: for each i in result.cpu_time, gpu_time, do:
        #       compute final output string
        #       save to csv file
        if self.out_dir == None: 
            self._create_out_dir()
        
        with open(f"{self.out_dir}/raw_results_n_repeat_{self.n_repeat}_n_warmup_{self.n_warmup}.csv", "w") as f:
            
            # Write header to csv file
            header = "sparsity, stack_size, n_rows, n_cols"
            for name in self.kernels.keys():
                header += f",{name}_cpu_ms,{name}_gpu_ms"
            f.write(header + "\n")
            
            # Iterate over all matrix configs
            for idx, cfg in np.ndenumerate(self.matrix_cfgs):
                inp = f"{cfg.sparsity},{cfg.stack_size},{cfg.n_rows},{cfg.n_cols}"
                
                # Collect execution times of all kernels
                t_kernels = None
                for i, kernel in enumerate(self.kernels.keys()):
                    t_cpu_ms = self.results[kernel][idx].cpu_times_ms
                    t_gpu_ms = self.results[kernel][idx].gpu_times_ms
                    if i == 0: 
                        t_kernels = np.vstack((t_cpu_ms, t_gpu_ms))
                    else: 
                        t_kernels = np.vstack((t_kernels, t_cpu_ms, t_gpu_ms))
                
                # Iterate over all execution times    
                for times in t_kernels.T:
                    # Write each execution time 
                    out = inp
                    for time in times: 
                        out += f",{time}"
                    f.write(out + "\n")
        
    
    def _create_out_dir(self) -> None:
        time_stamp = datetime.now().strftime("date-%d-%m-%Y-time-%H-%M")
        self.out_dir = f"results/results_{time_stamp}"

     