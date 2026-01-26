import cupy as cp

_flush_L2_kernel = cp.RawKernel(
    r"""
    extern "C" __global__
    void flush_L2_kernel(
        int* __restrict__ A, 
        int* __restrict__ B,
        int n
    ) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int grid_stride = blockDim.x * gridDim.x;
        
        for (int i = tid; i < n; i += grid_stride)
        {
            B[i] = A[i];
        }
    }
    """, 
    "flush_L2_kernel", 
    options=("-std=c++20",),
)


_alex = cp.RawKernel(
    r"""
        #include <cupy/complex.cuh>
        extern "C" __global__
        void alex(
            complex<double>* block,
            int* rows,
            int* cols,
            complex<double>* data,
            int stack_size,
            int stack_stride,
            int nnz_per_block,
            int n_rows,
            int n_cols,
            int block_start,
            int row_offset,
            int col_offset
        ) {
            int tid = blockIdx.x * blockDim.x + threadIdx.x;
            int nnz_total = stack_size * nnz_per_block;

            if (tid < nnz_total) {
                int stack_idx = tid / nnz_per_block;
                int stack_start = stack_idx * stack_stride;
                int nnz_idx = tid % nnz_per_block + block_start;
                int block_size = n_rows * n_cols;

                int row = rows[nnz_idx];
                int col = cols[nnz_idx];

                block[stack_idx * block_size + (row - row_offset) * n_cols + (col - col_offset)] = data[stack_start + nnz_idx];
            } 
        }
    """,
    "alex",
    options=("-std=c++20",),
)


_min_gmem_loads = cp.RawKernel(
    code = r"""
        #include <cupy/complex.cuh>
        
        extern "C" __global__ void 
        min_gmem_loads(
            complex<double>* __restrict__ block,
            const int* __restrict__ rows,
            const int* __restrict__ cols,
            const complex<double>* __restrict__ data,
            const int stack_size,             
            const int stack_stride,           
            const int nnz_per_block,
            const int n_rows, 
            const int n_cols,
            const int block_start,
            const int row_offset,
            const int col_offset
        ) {
            int tid = blockIdx.x * blockDim.x + threadIdx.x;
            
            if (tid < nnz_per_block)
            {
                int row = rows[block_start + tid] - row_offset;
                int col = cols[block_start + tid] - col_offset; 
                
                #pragma unroll
                for (int s = 0; s < stack_size; s++)
                {
                    complex<double> val = data[block_start + s * stack_stride + tid];
                    block[(s * n_rows * n_cols) + (row * n_cols) + (col)] = val;
                }
            }
        }
    """,
    name="min_gmem_loads",
    options=("-std=c++20", "--generate-line-info"),
)


# Let: 
#   - S = number of stacks processed by each thread
#   - U = unroll factor
#   - R = number of registers to use per thread
#   - STCS = store cache streaming (cache in L1 and L2 with 'evict_first' eviction priority)
#   - LDCA = load cache all (cache in L1 and L2 with 'evict_normal' eviction priority)
# Spawn grid with: 
#   - n_blocks = (divCeil(nnz_per_block, Tx), divCeil(stack_size, Ty * S))
#   - n_threads = (Tx, Ty)
_generalized_gmem_loads = r"""
        #include <cupy/complex.cuh>
        
        template<int S, int U, int R, int STCS, int LDCA> 
        __global__ void __maxnreg__(R)
        generalized_gmem_loads(
            complex<double>* __restrict__ block,
            const int* __restrict__ rows,
            const int* __restrict__ cols,
            const complex<double>* __restrict__ data,
            const int stack_size,             
            const int stack_stride,           
            const int nnz_per_block,
            const int n_rows, 
            const int n_cols,
            const int block_start,
            const int row_offset,
            const int col_offset
        )
        {
            int nz_idx = blockIdx.x * blockDim.x + threadIdx.x;                // nz_idx = non-zero element index             
            int stack_start = blockIdx.y * blockDim.y * S + threadIdx.y * S;
            
            if (nz_idx < nnz_per_block && stack_start < stack_size)
            {
                // Elements in arrays 'rows' and 'cols' exhibit spatial AND temporal locality among threads. Indicate to cache via load cache-all that it should evict elements from arrays 'rows', 'cols' very late 
                int row, col; 
                if constexpr(LDCA) 
                {
                    row = __ldca(&rows[block_start + nz_idx]) - row_offset;
                    col = __ldca(&cols[block_start + nz_idx]) - col_offset;
                }
                else 
                {
                    row = rows[block_start + nz_idx] - row_offset;
                    col = cols[block_start + nz_idx] - col_offset; 
                }
                
                #pragma unroll U
                for (int s = stack_start; s < stack_start + S && s < stack_size; s++)
                {
                    // Elements in arrays 'data' and 'block' are exhibit only spatial locality -> should evict 'data' and 'block' cache lines before any 'rows', 'cols' cache lines
                    if constexpr(STCS)
                    {
                        complex<double> val = data[s * stack_stride + block_start + nz_idx];
                        double2 dval = make_double2(val.real(), val.imag());
                        __stcs((double2*) &block[(s * n_rows * n_cols) + (row * n_cols) + (col)], dval);
                    }
                    else
                    {
                        complex<double> val = data[s * stack_stride + block_start + nz_idx];
                        block[s * n_rows * n_cols + row * n_cols + col] = val;  
                    }  
                }
            }
        }
"""

def _get_generalized_gmem_loads_raw_kernel(name_expression: tuple) -> cp.RawKernel:
    if type(name_expression) != tuple: 
        raise ValueError(f"name_expression is of type {type(name_expression)}, but should be of type 'tuple'.")
    if len(name_expression) != 1: 
        raise ValueError(f"len(name_expression) = {len(name_expression)}, but should be 1.")
    if type(name_expression[0]) != str: 
        raise ValueError(f"type(name_expression[0]) is {type(name_expression[0])}, but should be 'str'.")
    
    _generalized_gmem_loads_module = cp.RawModule(code=_generalized_gmem_loads,
                                                  options=("-std=c++20", "--generate-line-info"),
                                                  name_expressions=name_expression,)
    
    return _generalized_gmem_loads_module.get_function(name_expression[0])






_min_gmem_loads_fused = cp.RawKernel(
    r"""
        #include <cupy/complex.cuh>
        #include <cooperative_groups.h>
        namespace cg = cooperative_groups;
        
        extern "C" __global__
        void min_gmem_loads_fused(
            complex<double>* block,
            int* rows,
            int* cols,
            complex<double>* data,
            int stack_size,
            int stack_stride,
            int nnz_per_block,
            int n_rows,
            int n_cols,
            int block_start,
            int row_offset,
            int col_offset
        ) {
            int tid = threadIdx.x + blockIdx.x * blockDim.x;
            cg::grid_group grid = cg::this_grid();

            int grid_stride = gridDim.x * blockDim.x;
            int out_block_size = n_rows * n_cols * stack_size;

            // Do grid-stride loop over output block to initialize output block to zero
            for (int i = tid; i < out_block_size; i += grid_stride)
            {
                block[i] = complex<double>(0.0, 0.0);
            }

            // Asynchronous barrier among entire grid
            auto token = grid.barrier_arrive();

            // Proceed with independnet work here -> load row, col + X vals from global memory
            if (tid < nnz_per_block)
            {
                int r = rows[block_start + tid] - row_offset;
                int c = cols[block_start + tid] - col_offset;
                complex<double> val_0 = data[block_start + tid];

                // Hard point of sync here -> from this point on, we know all elements of array 'block' are set to 0
                grid.barrier_wait(std::move(token));

                // Proceed with regular implementation
                block[r * n_cols + c] = val_0;

                for (int s = 1; s < stack_size; s++)
                {
                    complex<double> val = data[block_start + s * stack_stride + tid];
                    block[s * n_rows * n_cols + r * n_cols + c] = val;
                }
            }
            else 
            {
                grid.barrier_wait(std::move(token));
            }
        } 
    """, 
    "min_gmem_loads_fused",
    options=("-std=c++20",),
    backend='nvcc',
    enable_cooperative_groups=True,
)



_sparsify_bm1l_adj_block_sync = cp.RawKernel()



_binarification = cp.RawKernel(
    r"""
    // Execution configuration: (Bx, 1024), Bx = divCeil(n_elems, 1024)
    // PRE: 
    // - T: 	len = Bx * 32
    // - nnz64: len = Bx * 16 + 1, nnz64[-1] = 0
    // - dense: len = n_elems * stack_size
    // POST: 
    // - returns populated arrays T and nnz64
    
    #include <cupy/complex.cuh>
    typedef unsigned int uint32_t;

    __global__ void 
    binarification(
        uint32_t* __restrict__ T,
        int* __restrict__ nnz64, 
        const complex<double>* __restrict__ dense, 
        const int n_elems
    )
    {
        __shared__ uint32_t T_s[32];

        int tid = threadIdx.x + blockIdx.x * blockDim.x;
        int wid = threadIdx.x >> 5;
        int lid = threadIdx.x & 0x1F;
        uint32_t ti_thread = 0x00000000;

        // Check if load is out-of-bounds
        if (tid < n_elems)
        {
            // Load element from dense array
            complex<double> val = dense[tid];

            // If (element is not 0): Set bit lid to 1
            if (val != 0)
            {
                ti_thread = 0x1 << lid;
            }
        }

        // Perform a warp bitwise-or reduction on ti_thread
        uint32_t ti = __reduce_or_sync(0xFFFFFFFF, ti_thread);

        // A single thread per warp stores ti to smem: T_s[threadIdx.x / 32] = ti
        if (lid == 0)
        {
            T_s[wid] = ti;
        }

        __syncthreads();

        // Warp 0: 
        // Compute nnz64i = nnz for i-th block of 64 elements
        if (wid == 0)
        {
            ti = T_s[lid];
            int nnz32i = __popc(ti);
            int nnz64i = nnz32i + __shfl_down_sync(0xFFFFFFFF, 1);

            // Only threads with even threadIdx write to output
            if (threadIdx.x & 0x1 == 0)
            {
                int out_idx = (blockIdx.x << 4) + (threadIdx.x >> 1);	// out_idx = blockIdx * 16 + threadIdx / 2
                nnz64[out_idx] = nnz64i;
            }
        } 

        // Warp 1: Write T_s out to T in global memory
        if (wid == 1)
        {
            ti = T_s[lid];
            int out_idx = (blockIdx.x << 5) + lid; 	// out_idx = blockIdx * 32 + threadIdx % 32
            T[out_idx] = ti;
        }
    }
    """, 
    "binarification", 
    options=("-std=c++20", "--generate-line-info")
)

