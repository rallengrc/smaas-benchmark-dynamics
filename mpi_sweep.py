from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeVar

T = TypeVar("T")


def partition_cases(cases: Sequence[T], rank: int, size: int) -> list[T]:
    if rank < 0 or size < 1 or rank >= size:
        raise ValueError("rank must be in [0, size)")
    return list(cases[rank::size])


def mpi_rank_size(enabled: bool) -> tuple[int, int, Any | None]:
    if not enabled:
        return 0, 1, None
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise RuntimeError("--mpi requires mpi4py and an MPI launcher") from exc
    communicator = MPI.COMM_WORLD
    return communicator.Get_rank(), communicator.Get_size(), communicator


def gather_reports(report: dict[str, Any], communicator: Any | None) -> list[dict[str, Any]]:
    return communicator.allgather(report) if communicator is not None else [report]
