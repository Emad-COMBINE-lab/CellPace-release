"""Generate temporal single-cell trajectories in sliding windows."""

from itertools import pairwise
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from scvi.distributions import NegativeBinomial, ZeroInflatedNegativeBinomial
from scvi.model import MULTIVI, SCVI

from ...utils.common import _extract_stage_number, to_dense
from ...utils.config import Stage
from ...utils.logging import log_print
from ..vae.base import VAEUtils
from .core import DiffusionForcing, validate_checkpoint_filename
from .utils import GenerationConfig, GenerationData, ModelConfig


class DiFInference:
    """Sample from a DiF checkpoint in the latent space of its fitted encoder."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: torch.device,
        vae_dir: str | Path,
        diffusion_cfg: DictConfig | None = None,
    ):
        self.device = device
        ckpt_path = Path(checkpoint_path)
        vae_dir = Path(vae_dir)
        metadata = VAEUtils.load_metadata(vae_dir)
        fitted = (
            DiffusionForcing.load_from_checkpoint(
                ckpt_path,
                map_location=device,
                weights_only=False,
                vae_id=metadata["vae_id"],
                run_spec=None,
            )
            .to(device)
            .eval()
        )
        validate_checkpoint_filename(ckpt_path, fitted.checkpoint_step)
        if diffusion_cfg is not None:
            fitted.diffusion_model.configure_sampling(diffusion_cfg)
        self.iteration = fitted.checkpoint_step
        self.model = fitted.diffusion_model
        self.architecture = fitted.cfg.architecture
        self.seq_len = self.architecture.sequence_length

        self.stage_min = float(metadata["stage_min"])
        self.stage_max = float(metadata["stage_max"])
        if "stage_to_lib_sizes" in metadata:
            self.stage_to_lib_sizes: dict[Any, torch.Tensor] = metadata["stage_to_lib_sizes"]
            self.stage_to_atac_lib_sizes: dict[Any, torch.Tensor] | None = None
        else:
            self.stage_to_lib_sizes = metadata["stage_to_rna_lib_sizes"]
            self.stage_to_atac_lib_sizes = metadata["stage_to_atac_lib_sizes"]

    @torch.no_grad()
    def generate_future_cells(
        self,
        context_cells: torch.Tensor | None,
        context_stages: list[Stage] | None,
        target_stages: list[Stage],
        num_samples: int,
        uncertainty_scale: float,
        verbose: bool,
        chunk_size: int,
        scheduling_type: str,
    ) -> dict[Stage, torch.Tensor]:
        """Generate one (samples, latent dimensions) tensor per target stage."""
        if num_samples < 1 or not target_stages:
            raise ValueError("Positive num_samples and at least one target stage are required.")
        if not 1 <= chunk_size <= self.seq_len:
            raise ValueError("chunk_size must be between 1 and the trained sequence length.")
        if (context_cells is None) != (context_stages is None):
            raise ValueError("Provide context_cells and context_stages together.")
        dim = self.architecture.input_dim
        if context_cells is None:
            context_stages = []
            seq = torch.empty(0, num_samples, dim, device=self.device)
        else:
            if not context_stages or context_cells.shape != (len(context_stages), num_samples, dim):
                raise ValueError(
                    "Expected context_cells of shape (context stages, samples, latent dimensions)."
                )
            if min(chunk_size, len(target_stages)) == self.seq_len:
                raise ValueError("chunk_size leaves no room for context in the trained window.")
            seq = context_cells.to(self.device)

        stages = context_stages + target_stages
        times = [_extract_stage_number(stage) for stage in stages]
        if any(b <= a for a, b in pairwise(times)):
            raise ValueError("Context and target stages must be strictly increasing.")
        positions = [(t - self.stage_min) / (self.stage_max - self.stage_min) for t in times]

        pos = len(context_stages)
        clip = self.model.diffusion_cfg.noise_clip
        while pos < len(stages):
            # A noise start fills the first training window before sliding forward.
            horizon = min(self.seq_len if pos == 0 else chunk_size, len(stages) - pos)
            end = pos + horizon
            start = max(0, end - self.seq_len)
            window_gaps = [0.0] + [b - a for a, b in pairwise(times[start:end])]
            features = (
                torch.tensor(
                    list(zip(positions[start:end], window_gaps, strict=True)),
                    dtype=torch.float32,
                    device=self.device,
                )
                .unsqueeze(1)
                .expand(-1, num_samples, -1)
            )
            schedule = self.generate_scheduling_matrix(horizon, scheduling_type, uncertainty_scale)
            if verbose:
                log_print(
                    f"Context {stages[start:pos]} → {stages[pos:end]} "
                    f"({len(schedule) - 1} {scheduling_type} updates)"
                )
            # Context positions stay at level zero throughout the window.
            levels = torch.from_numpy(np.pad(schedule, ((0, 0), (pos - start, 0)))).to(self.device)
            levels = levels.unsqueeze(-1).expand(-1, -1, num_samples)
            noise = torch.randn(horizon, num_samples, dim, device=self.device)
            seq = torch.cat([seq, noise.clamp(-clip, clip)], dim=0)
            for current, following in pairwise(levels):
                seq[start:] = self.model.sample_step(seq[start:], features, current, following)
            pos = end

        generated = seq[len(context_stages) :].cpu()
        return dict(zip(target_stages, generated, strict=True))

    def generate_scheduling_matrix(
        self, horizon: int, scheduling_type: str, uncertainty_scale: float
    ) -> np.ndarray:
        """Return noise levels at both ends of every update, including the clean endpoint."""
        if horizon < 1 or not np.isfinite(uncertainty_scale) or uncertainty_scale < 0:
            raise ValueError(
                "Expected a positive horizon and a finite non-negative uncertainty_scale."
            )
        steps = self.model.diffusion_cfg.sampling_timesteps
        if uncertainty_scale > steps:
            raise ValueError("uncertainty_scale cannot exceed sampling_timesteps.")
        positions = np.arange(horizon)
        match scheduling_type:
            case "pyramid":
                offsets = positions * uncertainty_scale
            case "full_sequence":
                offsets = np.zeros(horizon)
            case "autoregressive":
                offsets = positions * steps
            case "trapezoid":
                offsets = np.minimum(positions, positions[::-1]) * uncertainty_scale
            case _:
                raise ValueError(f"Unknown scheduling type {scheduling_type!r}.")
        offsets = offsets.astype(np.int64)
        updates = np.arange(steps + offsets.max() + 1)[:, None]
        return np.clip(steps + offsets - updates, 0, steps)

    @torch.no_grad()
    def _decode_all_latents(
        self,
        latents: np.ndarray,
        library_sizes: torch.Tensor,
        batch_size: int,
        vae_model: SCVI | MULTIVI,
        atac_library_sizes: torch.Tensor | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Draw RNA counts and, for MultiVI, binary peak accessibility."""
        module: Any = vae_model.module
        device = next(module.parameters()).device
        genes, peaks = [], []
        for i in range(0, len(latents), batch_size):
            batch = slice(i, i + batch_size)
            z = torch.as_tensor(latents[batch], dtype=torch.float32, device=device)
            batch_index = torch.zeros(len(z), dtype=torch.int64, device=device)
            library = library_sizes[batch].to(device)
            if isinstance(vae_model, MULTIVI):
                if atac_library_sizes is None:
                    raise ValueError("MultiVI decoding requires ATAC library sizes.")
                outputs = module.generative(
                    z=z,
                    qz_m=None,
                    use_z_mean=False,
                    batch_index=batch_index,
                    cont_covs=None,
                    cat_covs=None,
                    libsize_expr=library,
                    label=None,
                )
                rate = outputs["px_rate"]
                match module.gene_likelihood:
                    case "zinb":
                        px = ZeroInflatedNegativeBinomial(
                            mu=rate, theta=outputs["px_r"], zi_logits=outputs["px_dropout"]
                        )
                    case "nb":
                        px = NegativeBinomial(mu=rate, theta=outputs["px_r"])
                    case "poisson":
                        px = torch.distributions.Poisson(rate)
                    case _:
                        raise ValueError(f"Unknown MultiVI likelihood {module.gene_likelihood!r}.")
                genes.append(px.sample().cpu().numpy())
                reg_factor = (
                    module.region_factors.sigmoid() if module.region_factors is not None else 1.0
                )
                probability = outputs["p"] * atac_library_sizes[batch].to(device) * reg_factor
                peaks.append(torch.bernoulli(probability).cpu().numpy())
            elif isinstance(vae_model, SCVI):
                outputs = module.generative(z=z, batch_index=batch_index, library=library)
                genes.append(outputs["px"].sample().cpu().numpy())
            else:
                raise TypeError(f"Unsupported VAE model {type(vae_model).__name__}.")
        return np.vstack(genes), np.vstack(peaks) if peaks else None

    def _prepare_context_cells(
        self, context_stages, train_stages, num_samples, verbose, data_manager
    ) -> torch.Tensor:
        """Sample real latents for each context stage, with replacement for small stages."""
        context = []
        stage_col = data_manager.data_cfg.columns.stage_real
        for stage in context_stages:
            adata = data_manager.train_adata if stage in train_stages else data_manager.test_adata
            mask = adata.obs[stage_col] == stage
            if not mask.any():
                raise ValueError(f"No context cells for stage {stage!r}.")
            cells = torch.as_tensor(
                adata.obsm["X_latent"][mask], dtype=torch.float32, device=self.device
            )
            if len(cells) >= num_samples:
                idx = torch.randperm(len(cells))[:num_samples]
            else:
                idx = torch.randint(0, len(cells), (num_samples,))
            context.append(cells[idx])
        if verbose:
            log_print(f"Using real cells as context for {len(context)} stages.")
        return torch.stack(context)

    def generate_and_save_samples(
        self,
        gen_config: GenerationConfig,
        model_config: ModelConfig,
        gen_data: GenerationData,
    ) -> Path:
        """Save real and generated latents, gene expression and optional ATAC as H5AD pairs."""
        data = gen_data.data_manager
        model = gen_data.vae_model
        output_dir = gen_data.output_dir
        multiome = isinstance(model, MULTIVI)
        if not multiome and not isinstance(model, SCVI):
            raise TypeError(f"Unsupported VAE model {type(model).__name__}.")
        if data.vae_type != ("multivi" if multiome else "scvi") or multiome != (
            self.stage_to_atac_lib_sizes is not None
        ):
            raise ValueError(
                "The VAE, data and library size metadata must have matching modalities."
            )

        stage_col = data.data_cfg.columns.stage_real
        train_stages = set(data.train_adata.obs[stage_col].unique())
        test_stages = set(data.test_adata.obs[stage_col].unique())
        stages = sorted(train_stages | test_stages, key=_extract_stage_number)
        chunk_size = model_config.chunk_size
        n = gen_config.num_samples
        if min(n, gen_config.batch_size, gen_config.decode_batch_size) < 1:
            raise ValueError("Sample count and batch sizes must be positive.")
        if gen_config.mode == "noise_start":
            context_cells = context_stages = None
            targets = stages
        elif gen_config.mode == "data_start":
            if not 0 < chunk_size < min(len(stages), self.seq_len):
                raise ValueError(
                    "data_start requires chunk_size to leave room for at least one context stage."
                )
            context_stages, targets = stages[:-chunk_size], stages[-chunk_size:]
            context_cells = self._prepare_context_cells(
                context_stages, train_stages, n, gen_config.verbose, data
            )
        else:
            raise ValueError(f"Unknown mode {gen_config.mode!r}.")

        batches = {stage: [] for stage in targets}
        for start in range(0, n, gen_config.batch_size):
            end = min(start + gen_config.batch_size, n)
            generated = self.generate_future_cells(
                context_cells=context_cells[:, start:end] if context_cells is not None else None,
                context_stages=context_stages,
                target_stages=targets,
                num_samples=end - start,
                uncertainty_scale=model_config.uncertainty_scale,
                verbose=gen_config.verbose and start == 0,
                chunk_size=chunk_size,
                scheduling_type=model_config.scheduling_matrix,
            )
            for stage, cells in generated.items():
                batches[stage].append(cells)
        generated_latents = torch.cat([torch.cat(batches[s]) for s in targets]).numpy()

        def sample_libraries(pools: dict) -> torch.Tensor:
            draws = []
            for stage in targets:
                pool = pools[stage]
                draws.append(pool[torch.randint(len(pool), (n,))])
            return torch.cat(draws).reshape(-1, 1)

        atac_libs = (
            sample_libraries(self.stage_to_atac_lib_sizes)
            if self.stage_to_atac_lib_sizes is not None
            else None
        )
        generated_genes, generated_atac = self._decode_all_latents(
            generated_latents,
            sample_libraries(self.stage_to_lib_sizes),
            gen_config.decode_batch_size,
            model,
            atac_libs,
        )

        real_latents, real_genes, real_atac, observations = [], [], [], []
        for stage in targets:
            adata = data.train_adata if stage in train_stages else data.test_adata
            indices = np.flatnonzero(adata.obs[stage_col] == stage)
            observations.append(adata.obs.iloc[indices])
            real_latents.append(adata.obsm["X_latent"][indices])
            if adata.X is None:
                raise ValueError("Missing RNA expression matrix.")
            real_genes.append(to_dense(adata.X[indices]))
            if multiome:
                mdata = data.train_mdata if stage in train_stages else data.test_mdata
                if mdata is None or mdata.mod["atac"].X is None:
                    raise ValueError("Missing ATAC count matrix.")
                accessibility = to_dense(mdata.mod["atac"].X[indices])
                real_atac.append((accessibility > 0).astype(np.float32))

        generated_obs = pd.DataFrame({stage_col: pd.Categorical(np.repeat(targets, n))})
        generated_obs.index = generated_obs.index.astype(str)
        real_obs = pd.concat(observations)
        gene_metadata = pd.DataFrame(data.train_adata.var)
        matrices: list[tuple[str, np.ndarray, np.ndarray, pd.DataFrame | None]] = [
            ("latents", generated_latents, np.vstack(real_latents), None),
            ("gex", generated_genes, np.vstack(real_genes), gene_metadata),
        ]
        if multiome and generated_atac is not None and data.train_mdata is not None:
            atac_var = pd.DataFrame(data.train_mdata.mod["atac"].var)
            matrices.append(("atac", generated_atac, np.vstack(real_atac), atac_var))
        for name, generated_x, real_x, var in matrices:
            ad.AnnData(generated_x, obs=generated_obs, var=var).write_h5ad(
                output_dir / f"generated_{name}.h5ad"
            )
            ad.AnnData(real_x, obs=real_obs, var=var).write_h5ad(output_dir / f"real_{name}.h5ad")
        return output_dir
