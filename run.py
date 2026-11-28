#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dynamics import Domain, generate_dataset
from model import TrainingConfig, save_checkpoint, train_model
from mpi_sweep import gather_reports, mpi_rank_size, partition_cases
from native_bindings import fortran_thermal_rate, native_library_path, rk4_native_probe
from slurm_job import render_sbatch


def selected_domains(selection: str) -> list[Domain]:
    if selection == "both":
        return ["rotor", "reactor"]
    if selection == "rotor":
        return ["rotor"]
    if selection == "reactor":
        return ["reactor"]
    raise ValueError(f"unsupported domain selection: {selection}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rotor and SMR time-integrated DeepONet benchmark.")
    parser.add_argument("--domain", choices=("rotor", "reactor", "both"), default="both")
    parser.add_argument("--work-dir", type=Path, default=Path("results"))
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--emit-sbatch", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.cases = min(args.cases, 8)
        args.steps = min(args.steps, 12)
        args.epochs = 2
        args.width = min(args.width, 8)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    rank, size, communicator = mpi_rank_size(args.mpi)
    local_cases = partition_cases(list(range(args.cases)), rank, size)
    if not local_cases:
        local_cases = [0]

    domains = selected_domains(args.domain)
    domain_reports: dict[str, dict[str, object]] = {}
    checkpoints: dict[str, str] = {}
    for domain in domains:
        dataset = generate_dataset(domain, cases=max(2, len(local_cases)), steps=args.steps, seed=args.seed + rank)
        result = train_model(
            dataset,
            TrainingConfig(
                epochs=args.epochs,
                batch_size=max(2, len(dataset.targets) // 8),
                width=args.width,
                seed=args.seed + rank,
                device=args.device,
            ),
        )
        checkpoint = save_checkpoint(
            dataset,
            TrainingConfig(
                epochs=args.epochs,
                batch_size=max(2, len(dataset.targets) // 8),
                width=args.width,
                seed=args.seed + rank,
                device=args.device,
            ),
            result,
            work_dir / f"{domain}-rank-{rank}.pt",
        )
        checkpoints[domain] = checkpoint.as_posix()
        native: dict[str, float | str] = {"mode": "portable"}
        if domain == "rotor" and native_library_path() is not None:
            native_state = rk4_native_probe(
                dataset.branch_inputs[0, :3].astype(np.float64),
                dataset.branch_inputs[0, 3:6].astype(np.float64),
                float(dataset.trunk_inputs[0, 0]),
                1e-4,
            )
            native = {
                "mode": "native",
                "rk4_max_abs": float(np.abs(native_state).max()),
                "thermal_rate": fortran_thermal_rate(
                    float(native_state[1]),
                    float(dataset.branch_inputs[0, 3]),
                    float(native_state[2]),
                ),
            }
        domain_reports[domain] = {
            "train_loss": result.train_loss,
            "validation_loss": result.validation_loss,
            "train_samples": result.train_samples,
            "validation_samples": result.validation_samples,
            "parameters": result.parameters,
            "device": result.device,
            "rank": rank,
            "cases": len(local_cases),
            "finite": bool(np.isfinite(result.train_loss) and np.isfinite(result.validation_loss)),
            "native": native,
        }

    report = {
        "status": "ok",
        "benchmark": "smaas-benchmark-dynamics",
        "domains": domain_reports,
        "checkpoints": checkpoints,
        "mpi": {"rank": rank, "size": size},
    }
    gathered = gather_reports(report, communicator)
    if rank == 0:
        output = report if len(gathered) == 1 else {**report, "distributed_reports": gathered}
        report_path = work_dir / "run-report.json"
        output["report_path"] = report_path.as_posix()
        report_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", errors="replace")
        if args.emit_sbatch:
            (work_dir / "job.sbatch").write_text(
                render_sbatch("/work/containers/smaas-dynamics.sif", work_dir),
                encoding="utf-8",
                errors="replace",
            )
        print(json.dumps(output))


if __name__ == "__main__":
    main()
