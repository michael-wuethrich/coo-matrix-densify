uenv start prgenv-gnu/25.6:v2 --view=modules

module load cuda
module load gcc
module load ninja
module load nccl
module load cray-mpich
module load cmake
module load aws-ofi-nccl
module load libfabric

conda create -y -n densify-env python=3.13

conda activate densify-env

python -m pip install --no-binary=mpi4py mpi4py

export PATH=$CUDA_HOME/bin:$PATH
export NCCL_ROOT=/user-environment/linux-neoverse_v2/nccl-2.27.5-1-w5qb4kc6ku5zzojjw7ttke5govudnopp
export NCCL_LIB_DIR=$NCCL_ROOT/lib
export NCCL_INCLUDE_DIR=$NCCL_ROOT/include
export CUDA_DIR=$CUDA_HOME
export CUDA_PATH=$CUDA_HOME
export CPATH=$CUDA_HOME/include:$CPATH
export LIBRARY_PATH=$CUDA_HOME/lib64:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CPATH=$NCCL_ROOT/include:$CPATH
export LIBRARY_PATH=$NCCL_ROOT/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=$NCCL_ROOT/lib:$LD_LIBRARY_PATH

export CFLAGS="-I$CUDA_HOME/include -I$NCCL_ROOT/include"
export LD_PRELOAD=/usr/lib64/libstdc++.so.6

export CUPY_NVCC_GENERATE_CODE="arch=compute_90,code=sm_90"

pip install cupy-cuda12x

pip freeze | grep cupy

pip install matplotlib seaborn