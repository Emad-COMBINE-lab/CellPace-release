"""Fit the RNA encoder and save its per-stage decoding metadata."""

from pathlib import Path

import scvi
from omegaconf import DictConfig

from cellpace.data import DataManager
from cellpace.model.vae.base import VAEUtils
from cellpace.utils.logging import log_print


def train_scvi(config: DictConfig, data_manager: DataManager) -> Path:
    """Train scVI or reuse the encoder fitted on the same stage split."""
    output_dir = Path(config.experiment.vae_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = config.scvi.training
    has_model = (output_dir / "model.pt").is_file()
    has_meta = (output_dir / "metadata.pkl").is_file()
    if not train_cfg.retrain and (has_model or has_meta):
        if not (has_model and has_meta):
            raise ValueError(
                f"Incomplete VAE directory {output_dir}: expected both model.pt and metadata.pkl."
            )
        VAEUtils.load_model(config, data_manager)
        log_print(f"Loaded existing scVI model from {output_dir}")
        return output_dir

    arch_cfg = config.scvi.architecture
    model = scvi.model.SCVI(
        adata=data_manager.train_adata,
        n_hidden=arch_cfg.n_hidden,
        n_latent=arch_cfg.n_latent,
        n_layers=arch_cfg.n_layers,
        dropout_rate=arch_cfg.dropout_rate,
        gene_likelihood=arch_cfg.gene_likelihood,
    )
    model.train(
        max_epochs=train_cfg.max_epochs,
        batch_size=train_cfg.batch_size,
        accelerator="cuda",
        devices=1,
        early_stopping=train_cfg.early_stopping.enabled,
        early_stopping_patience=train_cfg.early_stopping.patience,
        plan_kwargs={"lr": train_cfg.learning_rate, "weight_decay": train_cfg.weight_decay},
    )
    (output_dir / "metadata.pkl").unlink(missing_ok=True)
    model.save(str(output_dir), overwrite=True)
    VAEUtils.save_metadata_with_per_stage_libs(model, data_manager, output_dir, config=config)
    return output_dir
