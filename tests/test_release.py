"""Core checks for configurations, stage holdouts, and sequence caching."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scvi
import torch

from cellpace.data.manager import DataManager
from cellpace.model.vae.base import VAEUtils
from cellpace.utils.common import _extract_stage_number, to_dense
from cellpace.utils.config import StageHoldout, load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "demo" / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_configs_and_relative_paths(path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config(path)
    validate_config(cfg, "train", cfg.experiment.vae_to_use)
    validate_config(cfg, "train", "dif")
    validate_config(cfg, "generate", "dif")
    assert Path(cfg.data.paths.input).is_absolute()
    cfg.experiment.output_root = "custom-out"
    assert Path(cfg.data.paths.preprocess_cache) == Path("custom-out/data_cache")


def test_demo_splits_and_sequence_cache(tmp_path: Path):
    cfg = load_config(CONFIGS / "retinal.yaml")
    cfg.experiment.output_root = str(tmp_path)
    cfg.data.sequences.n_sequences = 8
    data = DataManager(cfg.data, cfg.experiment.seed, "scvi")
    assert scvi.settings.seed == cfg.experiment.seed
    assert data.train_adata.n_vars == data.test_adata.n_vars == cfg.data.n_genes == 100
    assert cfg.dif.training.max_steps == 10_000

    stage = str(cfg.data.columns.stage_real)
    counts = pd.concat(
        [pd.Series(data.train_adata.obs[stage]), pd.Series(data.test_adata.obs[stage])]
    ).value_counts()
    assert len(counts) == 31
    assert counts.min() == 50
    assert float(to_dense(data.train_adata.X).sum(axis=1).min()) >= 1.0
    assert float(to_dense(data.test_adata.X).sum(axis=1).min()) >= 1.0

    train_stages = data.train_adata.obs[stage].unique().tolist()
    test_stages = data.test_adata.obs[stage].unique().tolist()
    from cellpace.model.vae.base import _data_signature, _model_digest

    model_dir = Path(cfg.experiment.vae_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.pt").write_bytes(b"vae-weights-v1")
    metadata = {
        "vae_id": "test-vae",
        "model_digest": _model_digest(model_dir),
        "data_signature": _data_signature(data),
        "train": train_stages,
        "test": test_stages,
        "stage_min": 0.0,
        "stage_max": 32.0,
        "stage_to_lib_sizes": {label: torch.ones(50) for label in train_stages + test_stages},
    }
    (model_dir / "metadata.pkl").write_bytes(pickle.dumps(metadata))
    VAEUtils.validate_stage_split(model_dir, data)

    swapped = DataManager(cfg.data, cfg.experiment.seed, "scvi")
    obs_labels = swapped.train_adata.obs[stage].astype(object).to_numpy().copy()
    obs_labels[0], obs_labels[-1] = obs_labels[-1], obs_labels[0]
    swapped.train_adata.obs[stage] = obs_labels
    with pytest.raises(ValueError, match="input data differs"):
        VAEUtils.validate_stage_split(model_dir, swapped)

    (model_dir / "model.pt").write_bytes(b"vae-weights-v2")
    with pytest.raises(ValueError, match="do not match metadata"):
        VAEUtils.load_metadata(model_dir)
    (model_dir / "model.pt").write_bytes(b"vae-weights-v1")

    bad_libs = {train_stages[0]: torch.tensor([1.0, float("-inf")])}
    bad_meta = dict(metadata, stage_to_lib_sizes=bad_libs)
    (model_dir / "metadata.pkl").write_bytes(pickle.dumps(bad_meta))
    with pytest.raises(ValueError, match="Non-finite"):
        VAEUtils.load_metadata(model_dir)

    from cellpace.model.vae.scvi import train_scvi

    (model_dir / "metadata.pkl").unlink()
    with pytest.raises(ValueError, match="Incomplete VAE directory"):
        train_scvi(cfg, data)
    (model_dir / "metadata.pkl").write_bytes(pickle.dumps(metadata))

    data.train_adata.obsm["X_latent"] = np.ones((data.train_adata.n_obs, 4), dtype=np.float32)
    original = data.create_dif_dataset()
    cached = data.create_dif_dataset()
    np.testing.assert_array_equal(original.stage_positions, cached.stage_positions)

    split = cfg.data.split.stage_holdout
    split.train[split.train.index("somite_09")] = "somite_12"
    split.test_interp[split.test_interp.index("somite_12")] = "somite_09"
    updated = DataManager(cfg.data, cfg.experiment.seed, "scvi")
    with pytest.raises(ValueError, match="different stage split"):
        VAEUtils.validate_stage_split(model_dir, updated)


def test_stage_ordering_and_overlap_check():
    labels = ["stage_10", "stage_4.9", "stage_4.1"]
    assert sorted(labels, key=_extract_stage_number) == ["stage_4.1", "stage_4.9", "stage_10"]
    with pytest.raises(ValueError, match="somite_09"):
        StageHoldout(
            train=["somite_09"],
            val_interp=[],
            val_extrap=[],
            test_interp=["somite_09"],
            test_extrap=[],
        )


def test_cache_row_order_nullable_int_and_checkpoint_guards(tmp_path: Path):
    import anndata as ad
    from pydantic import ValidationError

    from cellpace.cli.commands import _resolve_dif_checkpoint
    from cellpace.data.dif import DiFPregenDataset
    from cellpace.data.vae import _check_counts
    from cellpace.model.dif.core import DiffusionForcing, build_run_spec

    cfg = load_config(CONFIGS / "retinal.yaml")
    cfg.dif.architecture.causal = "false"
    with pytest.raises(ValidationError):
        validate_config(cfg, "train", "dif")

    with pytest.raises(ValueError, match="integer counts"):
        _check_counts(np.array([[0.0, 1.5]], dtype=np.float32), "raw_counts")

    stages = pd.Series(np.repeat(np.arange(0, 216, 24), 4), dtype="Int64")
    adata = ad.AnnData(
        np.zeros((len(stages), 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"t": stages.to_numpy()}, index=pd.Index([str(i) for i in range(len(stages))])
        ),
    )
    adata.obs["t"] = adata.obs["t"].astype("Int64")
    adata.obsm["X_latent"] = np.ones((len(stages), 4), dtype=np.float32)
    ds1 = DiFPregenDataset(adata, 9, 6, tmp_path, False, 42, 2, "t", 0.0, 192.0)
    ds2 = DiFPregenDataset(adata, 9, 6, tmp_path, False, 42, 2, "t", 0.0, 192.0)
    np.testing.assert_array_equal(ds1.indices, ds2.indices)
    reversed_adata = adata[::-1].copy()
    ds3 = DiFPregenDataset(reversed_adata, 9, 6, tmp_path, False, 42, 2, "t", 0.0, 192.0)
    assert bool((np.diff(ds3.stage_positions, axis=1) > 0).all())

    cfg = load_config(CONFIGS / "retinal.yaml")
    saved_model = DiffusionForcing(cfg.dif, vae_id="vae-a", run_spec=build_run_spec(cfg))
    trainable = [p for p in saved_model.diffusion_model.parameters() if p.requires_grad]
    opt_state = {
        i: {
            "step": torch.tensor(10.0),
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.zeros_like(p),
        }
        for i, p in enumerate(trainable)
    }
    ckpt = {
        "global_step": 10,
        "state_dict": saved_model.state_dict(),
        "hyper_parameters": dict(saved_model.hparams),
        "optimizer_states": [{"state": opt_state, "param_groups": [{"lr": 1e-3}]}],
        "lr_schedulers": [{"last_epoch": 10}],
    }
    with pytest.raises(ValueError, match="VAE"):
        DiffusionForcing(cfg.dif, vae_id="vae-b", run_spec=build_run_spec(cfg)).on_load_checkpoint(
            ckpt
        )
    with pytest.raises(ValueError, match="VAE"):
        DiffusionForcing(cfg.dif, vae_id=None).on_load_checkpoint(ckpt)

    bad_snr = cfg.copy()
    bad_snr.dif.training.loss.snr_clip = 2.0
    with pytest.raises(ValueError, match="Training parameters"):
        DiffusionForcing(
            bad_snr.dif, vae_id="vae-a", run_spec=build_run_spec(bad_snr)
        ).on_load_checkpoint(ckpt)

    with pytest.raises(ValueError, match="optimizer state"):
        saved_model.on_load_checkpoint(
            dict(ckpt, optimizer_states=[{"state": {}, "param_groups": []}])
        )
    with pytest.raises(ValueError, match="LR scheduler"):
        saved_model.on_load_checkpoint(dict(ckpt, lr_schedulers=[{}]))

    first_key = next(iter(ckpt["state_dict"]))
    nan_sd = dict(ckpt["state_dict"])
    nan_tensor = nan_sd[first_key].clone()
    nan_tensor.view(-1)[0] = float("nan")
    nan_sd[first_key] = nan_tensor
    with pytest.raises(ValueError, match="non-finite"):
        saved_model.on_load_checkpoint(dict(ckpt, state_dict=nan_sd))

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    torch.save(ckpt, ckpt_dir / "last.ckpt")
    resolved_path, step = _resolve_dif_checkpoint(ckpt_dir, 20, saved_model)
    assert resolved_path == ckpt_dir / "last.ckpt"
    assert step == 10
    torch.save(ckpt, ckpt_dir / "checkpoint_step=20.ckpt")
    with pytest.raises(ValueError, match="does not match internal global_step"):
        _resolve_dif_checkpoint(ckpt_dir, 20, saved_model)

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "subsample_data", ROOT / "demo" / "data" / "subsample_data.py"
    )
    assert spec is not None
    assert spec.loader is not None
    sub_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub_mod)
    test_only = ad.AnnData(
        np.ones((4, 101), dtype=np.float32),
        obs=pd.DataFrame({"author_somite_count": ["somite_12"] * 4}),
        layers={"raw_counts": np.ones((4, 101), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="no non-test cells"):
        sub_mod.retinal_subset(test_only)
