#!/bin/bash
#SBATCH --job-name=smaas-dynamics
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --partition=gpu
#SBATCH --time=02:00:00
#SBATCH --output=/work/results/smaas-dynamics-%j.out
#SBATCH --error=/work/results/smaas-dynamics-%j.err
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p /work/results

srun apptainer exec --nv \
  --env SMAAS_NATIVE_RK4=/opt/smaas/native/librk4.so \
  --env SMAAS_NATIVE_FORTRAN=/opt/smaas/native/librotor_thermal.so \
  --bind /work/results:/results \
  /work/containers/smaas-dynamics.sif \
  python3 /opt/smaas/run.py --domain both --mpi --work-dir /results --device cuda
