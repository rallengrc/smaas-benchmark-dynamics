from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))


@pytest.mark.parametrize("domain", ["rotor", "reactor"])
def test_reference_trajectories_are_deterministic_and_finite(domain: str) -> None:
    from dynamics import generate_trajectory

    first = generate_trajectory(domain, case_id=7, steps=16, seed=11)
    repeated = generate_trajectory(domain, case_id=7, steps=16, seed=11)
    changed = generate_trajectory(domain, case_id=8, steps=16, seed=11)

    assert first.times.shape == (16,)
    assert first.states.shape == (16, 3)
    assert first.derivatives.shape == (16, 3)
    assert np.array_equal(first.times, repeated.times)
    assert np.array_equal(first.states, repeated.states)
    assert np.isfinite(first.states).all()
    assert np.isfinite(first.derivatives).all()
    assert not np.array_equal(first.states, changed.states)


def test_deeponet_predicts_state_derivatives_with_expected_shape() -> None:
    pytest.importorskip("torch")

    import torch

    from model import TIDeepONet

    model = TIDeepONet(branch_input_dim=6, trunk_input_dim=1, output_dim=3, width=8)
    branch = torch.zeros((5, 6), dtype=torch.float32)
    trunk = torch.zeros((5, 1), dtype=torch.float32)
    prediction = model(branch, trunk)

    assert prediction.shape == (5, 3)
    assert torch.isfinite(prediction).all()


def test_training_and_rollout_produce_finite_losses() -> None:
    pytest.importorskip("torch")

    from dynamics import generate_dataset
    from model import TrainingConfig, train_model

    dataset = generate_dataset("rotor", cases=8, steps=12, seed=3)
    result = train_model(dataset, TrainingConfig(epochs=2, batch_size=8, width=8, seed=3))

    assert result.train_loss >= 0
    assert np.isfinite(result.validation_loss)
    assert result.train_samples > 0
    assert result.validation_samples > 0
    assert result.parameters > 0


def test_partition_cases_is_complete_and_disjoint() -> None:
    from mpi_sweep import partition_cases

    cases = list(range(17))
    shards = [partition_cases(cases, rank, 4) for rank in range(4)]

    assert sorted(case for shard in shards for case in shard) == cases
    assert sum(map(len, shards)) == len(cases)


def test_slurm_script_contains_apptainer_and_mpi_contract(tmp_path: Path) -> None:
    from slurm_job import render_sbatch

    script = render_sbatch(
        image=Path("/work/containers/smaas-dynamics.sif"),
        work_dir=tmp_path,
        nodes=2,
        tasks_per_node=4,
    )

    assert "#SBATCH --nodes=2" in script
    assert "#SBATCH --ntasks-per-node=4" in script
    assert "srun apptainer exec" in script
    assert "run.py --domain both --mpi" in script


def test_cli_smoke_test_writes_reactor_and_rotor_report(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("scipy")

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "run.py"),
            "--smoke-test",
            "--work-dir",
            str(tmp_path),
            "--device",
            "cpu",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "ok"
    assert set(report["domains"]) == {"rotor", "reactor"}
    assert Path(report["report_path"]).is_file()
    assert all(Path(checkpoint).is_file() for checkpoint in report["checkpoints"].values())
    assert all(domain["finite"] for domain in report["domains"].values())
