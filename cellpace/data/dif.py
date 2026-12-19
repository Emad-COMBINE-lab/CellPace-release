"""Sample temporal windows of encoded cells for diffusion training."""

import os
from collections.abc import Iterator
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler
from tqdm import trange

from ..utils.common import _extract_stage_number
from ..utils.logging import log_print


class StepBatchSampler(Sampler[list[int]]):
    """Yield deterministic per-step, per-rank batches across passes for exact resume."""

    def __init__(
        self,
        dataset_len: int,
        batch_size: int,
        seed: int,
        start_step: int,
        max_steps: int,
        world_size: int = 1,
    ) -> None:
        self.dataset_len = dataset_len
        self.batch_size = batch_size
        self.seed = seed
        self.start_step = start_step
        self.max_steps = max_steps
        self.world_size = world_size
        self._next_step = start_step

    def __len__(self) -> int:
        return self.max_steps

    def __iter__(self) -> Iterator[list[int]]:
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        global_batch = self.batch_size * self.world_size
        steps_per_pass = max(1, self.dataset_len // global_batch)
        cached_pass = -1
        order = np.arange(self.dataset_len)
        while self._next_step < self.max_steps:
            step = self._next_step
            self._next_step += 1
            pass_idx, slot = divmod(step, steps_per_pass)
            if pass_idx != cached_pass:
                cached_pass = pass_idx
                order = (
                    np.arange(self.dataset_len)
                    if pass_idx == 0
                    else np.random.RandomState(self.seed + pass_idx).permutation(self.dataset_len)
                )
            if global_batch <= self.dataset_len:
                start = (slot * self.world_size + rank) * self.batch_size
                yield order[start : start + self.batch_size].tolist()
            else:
                rng = np.random.RandomState(self.seed + step * 1009 + rank)
                yield rng.choice(self.dataset_len, size=self.batch_size, replace=True).tolist()


class DiFPregenDataset(Dataset):
    """Cache sampled row indices and keep one copy of the latent vectors."""

    def __init__(
        self,
        adata: ad.AnnData,
        seq_len: int,
        n_sequences: int,
        cache_dir: Path,
        regenerate: bool,
        seed: int,
        min_cells_threshold: int,
        stage_col: str,
        stage_min: float,
        stage_max: float,
    ):
        if not stage_min < stage_max:
            raise ValueError("Training requires at least two distinct time points.")
        if min(seq_len, n_sequences, min_cells_threshold) < 1:
            raise ValueError("Sequence length, sample count and stage threshold must be positive.")

        self.latents = np.asarray(adata.obsm["X_latent"], dtype=np.float32)
        labels = pd.Series(adata.obs[stage_col])
        counts = labels.value_counts()
        eligible: list = [stage for stage, count in counts.items() if count >= min_cells_threshold]
        stages = sorted(eligible, key=_extract_stage_number)
        if len(stages) < seq_len:
            raise ValueError(
                f"Cannot create a sequence of length {seq_len} from {len(stages)} eligible stages."
            )

        cell_times = np.array([_extract_stage_number(s) for s in labels], dtype=np.float32)
        cell_times_tensor = torch.from_numpy(cell_times)
        params = {
            "seed": int(seed),
            "seq_len": int(seq_len),
            "n_sequences": int(n_sequences),
            "min_cells_threshold": int(min_cells_threshold),
            "stage_col": str(stage_col),
            "stage_times": [float(_extract_stage_number(s)) for s in stages],
        }
        cache_path = cache_dir / f"seq_{seq_len}_gap.pt"
        cached_indices = None
        if cache_path.is_file() and not regenerate:
            cached = torch.load(cache_path, weights_only=True)
            if (
                isinstance(cached, dict)
                and cached.get("params") == params
                and isinstance(cached.get("cell_times"), torch.Tensor)
                and torch.equal(cached["cell_times"], cell_times_tensor)
            ):
                cached_indices = cached["indices"].numpy()

        if cached_indices is not None:
            self.indices = cached_indices
            log_print(f"Loaded sampled cell indices from {cache_path}")
        else:
            self.indices = self._sample_indices(labels, stages, seq_len, n_sequences, seed)
            cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "indices": torch.from_numpy(self.indices),
                    "params": params,
                    "cell_times": cell_times_tensor,
                },
                cache_path,
            )

        times = cell_times[self.indices]
        self.stage_positions = ((times - stage_min) / (stage_max - stage_min)).astype(np.float32)
        self.time_gaps = np.diff(times, axis=1, prepend=times[:, :1]).astype(np.float32)

    @staticmethod
    def _sample_indices(labels, stages, seq_len, n_sequences, seed) -> np.ndarray:
        """Draw forward geometric jumps, resampling windows that finish too early."""
        rng = np.random.RandomState(seed)
        cells = [np.flatnonzero(labels == stage) for stage in stages]
        times = [_extract_stage_number(s) for s in stages]
        p = 1.0 / max(1.0, float(np.mean(np.diff(times)))) if len(times) > 1 else 1.0
        indices = np.empty((n_sequences, seq_len), dtype=np.int32)
        for row in trange(n_sequences, desc="Sampling sequences"):
            if len(stages) == seq_len:
                window = list(range(seq_len))
            else:
                for _ in range(10_000):
                    current = rng.randint(len(stages) - seq_len + 1)
                    window = [current]
                    for _ in range(seq_len - 1):
                        if current == len(stages) - 1:
                            break
                        current = min(current + rng.geometric(p), len(stages) - 1)
                        window.append(current)
                    if len(window) == seq_len:
                        break
                else:
                    raise ValueError(
                        "Could not sample full-length windows within 10,000 attempts; "
                        "reduce data.sequences.length."
                    )
            indices[row] = [rng.choice(cells[i]) for i in window]
        return indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "sequence": torch.from_numpy(self.latents[self.indices[idx]]),
            "stage_positions": torch.from_numpy(self.stage_positions[idx]),
            "time_gaps": torch.from_numpy(self.time_gaps[idx]),
        }
