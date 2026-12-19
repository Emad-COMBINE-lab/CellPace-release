"""Tests for diffusion objectives, scheduling matrices, and DDIM/DDPM sampling."""

import pickle
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from cellpace.model.dif.core import DiffusionForcing
from cellpace.model.dif.inference import DiFInference
from cellpace.utils.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "demo" / "configs"


def _checkpoint(tmp_path: Path, steps: int) -> tuple[Path, DictConfig]:
    config = load_config(CONFIGS / "retinal.yaml")
    config.dif.diffusion.timesteps = 8
    config.dif.diffusion.sampling_timesteps = steps
    config.dif.diffusion.stabilization_level = 2
    config.scvi.architecture.n_latent = 8
    config.data.sequences.length = 3
    config.dif.architecture.transformer.hidden_dim = 32
    config.dif.architecture.transformer.feedforward_dim = 64
    metadata = {
        "vae_id": "test-vae",
        "train": [0, 5],
        "test": [],
        "stage_min": 0.0,
        "stage_max": 5.0,
        "stage_to_lib_sizes": {0: torch.ones(1), 5: torch.ones(1)},
    }
    (tmp_path / "metadata.pkl").write_bytes(pickle.dumps(metadata))
    model = DiffusionForcing(config.dif, vae_id="test-vae")
    path = tmp_path / "step.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.6.0",
            "global_step": 123,
        },
        path,
    )
    return path, config


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_release_pyramids_include_clean_endpoint(path: Path):
    cfg = load_config(path)
    steps = cfg.dif.diffusion.sampling_timesteps
    model = DiffusionForcing(cfg.dif)
    inference = DiFInference.__new__(DiFInference)
    inference.model = model.diffusion_model
    for horizon in range(1, cfg.data.sequences.length + 1):
        schedule = inference.generate_scheduling_matrix(
            horizon,
            cfg.dif.generation.scheduling_matrix,
            cfg.dif.generation.uncertainty_scale,
        )
        expected = steps + np.arange(horizon) - np.arange(steps + horizon)[:, None]
        np.testing.assert_array_equal(schedule, expected.clip(0, steps))


@pytest.mark.parametrize("mode", ["pyramid", "trapezoid", "autoregressive", "full_sequence"])
def test_schedule_modes(mode: str, tmp_path: Path):
    ckpt, _ = _checkpoint(tmp_path, steps=5)
    inference = DiFInference(ckpt, torch.device("cpu"), tmp_path)
    for horizon in (1, 2, 3):
        schedule = inference.generate_scheduling_matrix(horizon, mode, 0.5)
        assert (schedule[0] == 5).all()
        assert (schedule[-1] == 0).all()
        assert np.isin(np.diff(schedule, axis=0), [-1, 0]).all()


@pytest.mark.parametrize("objective", ["pred_x0", "pred_noise", "pred_v"])
def test_diffusion_objectives_and_gradients(objective: str):
    cfg = load_config(CONFIGS / "retinal.yaml")
    cfg.dif.diffusion.objective = objective
    model = DiffusionForcing(cfg.dif).diffusion_model
    torch.manual_seed(2)
    x = torch.randn(3, 2, 256)
    noise = torch.randn_like(x)
    times = torch.tensor([[25, 150], [100, 750], [200, 900]])
    noised = model.q_sample(x, times, noise)
    torch.testing.assert_close(
        model.predict_start_from_noise(noised, times, noise), x, atol=2e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        model.predict_start_from_v(noised, times, model.predict_v(x, times, noise)), x
    )
    loss = model(x, torch.zeros(3, 2, 2), times).mean()
    loss.backward()
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()
    )


@torch.no_grad()
def test_ddim_ddpm_and_sampling_override(tmp_path: Path):
    path, config = _checkpoint(tmp_path, steps=1)
    inference = DiFInference(path, torch.device("cpu"), tmp_path)
    assert inference.iteration == 123
    misnamed = tmp_path / "checkpoint_step=999.ckpt"
    misnamed.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="does not match internal global_step"):
        DiFInference(misnamed, torch.device("cpu"), tmp_path)

    seen_first_gaps: list[float] = []
    orig_step = inference.model.sample_step

    def spy_step(x, feat, curr, nxt):
        seen_first_gaps.append(float(feat[0, 0, 1]))
        return orig_step(x, feat, curr, nxt)

    inference.model.sample_step = spy_step  # type: ignore[method-assign]
    inference.generate_future_cells(None, None, [0, 2, 5, 9, 12], 2, 1.0, False, 1, "pyramid")
    assert seen_first_gaps
    assert all(g == 0.0 for g in seen_first_gaps)
    inference.model.sample_step = orig_step  # type: ignore[method-assign]
    torch.manual_seed(7)
    noise = torch.randn(1, 2, 8)
    expected = inference.model.model_predictions(
        noise, torch.full((1, 2), 7), torch.zeros(1, 2, 2)
    ).pred_x_start
    torch.manual_seed(7)
    result = inference.generate_future_cells(None, None, [0], 2, 1.0, False, 1, "pyramid")
    torch.testing.assert_close(result[0], expected[0])

    # Override sampling_timesteps to full DDPM (8 steps) at inference time.
    override_cfg = config.dif.diffusion.copy()
    override_cfg.sampling_timesteps = 8
    ddpm_inf = DiFInference(path, torch.device("cpu"), tmp_path, diffusion_cfg=override_cfg)
    assert not ddpm_inf.model.is_ddim_sampling
    x = torch.randn(3, 1, 8)
    features = torch.zeros(3, 1, 2)
    levels = torch.from_numpy(ddpm_inf.generate_scheduling_matrix(3, "pyramid", 1.0)).unsqueeze(-1)
    for current, following in pairwise(levels):
        y = ddpm_inf.model.sample_step(x, features, current, following)
        held = current == following
        assert torch.equal(y[held], x[held])
        x = y


def test_data_start_draws_context_from_matching_split():
    def cells(stage: str, value: float) -> ad.AnnData:
        adata = ad.AnnData(np.zeros((2, 1), dtype=np.float32))
        adata.obs["time"] = stage
        adata.obsm["X_latent"] = np.full((2, 3), value, dtype=np.float32)
        return adata

    data = SimpleNamespace(
        data_cfg=OmegaConf.create({"columns": {"stage_real": "time"}}),
        train_adata=cells("stage_1", 1.0),
        test_adata=cells("stage_2", 2.0),
    )
    inference = DiFInference.__new__(DiFInference)
    inference.device = torch.device("cpu")
    result = inference._prepare_context_cells(["stage_1", "stage_2"], ["stage_1"], 3, False, data)
    assert result.shape == (2, 3, 3)
    assert bool((result[0] == 1).all())
    assert bool((result[1] == 2).all())


def test_exact_step_resume_matches_continuous_training(tmp_path: Path):
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader

    from cellpace.data.dif import StepBatchSampler

    class _SeqDataset(torch.utils.data.Dataset):
        def __init__(self, n: int = 11):
            rng = torch.Generator().manual_seed(0)
            self.seq = torch.randn(n, 3, 8, generator=rng)
            self.pos = torch.linspace(0, 1, 3).repeat(n, 1)
            self.gaps = torch.tensor([0.0, 0.5, 0.5]).repeat(n, 1)

        def __len__(self) -> int:
            return len(self.seq)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "sequence": self.seq[idx],
                "stage_positions": self.pos[idx],
                "time_gaps": self.gaps[idx],
            }

    ckpt_dir = tmp_path / "ckpts"
    _, cfg = _checkpoint(tmp_path, steps=2)
    cfg.dif.training.max_steps = 6
    cfg.dif.training.batch_size = 4
    cfg.dif.training.optimizer.warmup_steps = 2
    ds = _SeqDataset(11)  # 11 % 4 != 0, crosses multiple passes in 6 steps

    pl.seed_everything(42)
    full_model = DiffusionForcing(cfg.dif, vae_id="v1", seed=42)
    pl.Trainer(
        max_steps=6,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    ).fit(
        full_model,
        DataLoader(ds, batch_sampler=StepBatchSampler(len(ds), 4, 42, 0, 6)),
    )

    pl.seed_everything(42)
    part_model = DiffusionForcing(cfg.dif, vae_id="v1", seed=42)
    cb1 = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="checkpoint_{step}",
        every_n_train_steps=3,
        save_last=True,
        save_on_train_epoch_end=False,
    )
    pl.Trainer(
        max_steps=3,
        accelerator="cpu",
        devices=1,
        logger=False,
        callbacks=[cb1],
        enable_progress_bar=False,
    ).fit(part_model, DataLoader(ds, batch_sampler=StepBatchSampler(len(ds), 4, 42, 0, 6)))

    pl.seed_everything(999)  # Deliberately perturb global RNG before resume
    resumed_model = DiffusionForcing(cfg.dif, vae_id="v1", seed=42)
    cb2 = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="checkpoint_{step}",
        every_n_train_steps=3,
        save_last=True,
        save_on_train_epoch_end=False,
    )
    pl.Trainer(
        max_steps=6,
        accelerator="cpu",
        devices=1,
        logger=False,
        callbacks=[cb2],
        enable_progress_bar=False,
    ).fit(
        resumed_model,
        DataLoader(ds, batch_sampler=StepBatchSampler(len(ds), 4, 42, 3, 6)),
        ckpt_path=ckpt_dir / "last.ckpt",
        weights_only=False,
    )

    for k, v in full_model.state_dict().items():
        assert torch.equal(v, resumed_model.state_dict()[k]), f"Resume diverged on {k}"
