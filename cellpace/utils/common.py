"""Stage labels, count matrices and distributed process identity."""

import os
from collections.abc import Iterable

import numpy as np
import torch.distributed as dist
from scipy.sparse import issparse


def is_main_process() -> bool:
    """Check the global rank, including before distributed initialization."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0


def _extract_stage_number(stage: str | int | float) -> float:
    """Read a finite numeric time or the numeric suffix of a stage label."""
    time = float(stage.rsplit("_", 1)[-1] if isinstance(stage, str) else stage)
    if not np.isfinite(time):
        raise ValueError(f"Invalid stage time {stage!r}.")
    return time


def _get_stage_range(stages: Iterable[str | int | float]) -> tuple[float, float]:
    times = [_extract_stage_number(s) for s in stages]
    if len(set(times)) < 2:
        raise ValueError("Training requires at least two distinct time points.")
    return min(times), max(times)


def to_dense(matrix) -> np.ndarray:
    """Return a dense array for a selected batch of cells."""
    return matrix.toarray() if issparse(matrix) else np.asarray(matrix)
