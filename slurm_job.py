from __future__ import annotations

from pathlib import Path


def render_sbatch(
    image: Path | str,
    work_dir: Path | str,
    *,
    nodes: int = 1,
    tasks_per_node: int = 4,
    time: str = "02:00:00",
    partition: str = "gpu",
) -> str:
    if nodes < 1 or tasks_per_node < 1:
        raise ValueError("nodes and tasks_per_node must be positive")
    output = Path(work_dir).resolve()
    return f"""#!/bin/bash
#SBATCH --job-name=smaas-dynamics
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node={tasks_per_node}
#SBATCH --partition={partition}
#SBATCH --time={time}
#SBATCH --output={output.as_posix()}/smaas-dynamics-%j.out
#SBATCH --error={output.as_posix()}/smaas-dynamics-%j.err
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p "{output.as_posix()}"

srun apptainer exec --nv \\
  --env SMAAS_NATIVE_RK4=/opt/smaas/native/librk4.so \\
  --env SMAAS_NATIVE_FORTRAN=/opt/smaas/native/librotor_thermal.so \\
  --bind "{output.as_posix()}:/results" \\
  "{Path(image).as_posix()}" \\
  python3 /opt/smaas/run.py --domain both --mpi --work-dir /results --device cuda
"""
