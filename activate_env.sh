uenv start prgenv-gnu/25.6:v2 --view=modules

module load cuda
module load gcc
module load ninja
module load nccl
module load cray-mpich
module load cmake
module load aws-ofi-nccl
module load libfabric

conda activate densify-env
