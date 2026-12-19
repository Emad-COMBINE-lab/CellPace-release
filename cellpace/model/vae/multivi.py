"""Fit the paired RNA and ATAC encoder and save its decoding metadata."""

from pathlib import Path

import scvi
from omegaconf import DictConfig
from pytorch_lightning.callbacks import EarlyStopping

from cellpace.data import DataManager
from cellpace.model.vae.base import VAEUtils
from cellpace.utils.logging import log_print


def train_multivi(config: DictConfig, data_manager: DataManager) -> Path:
    """Train MultiVI or reuse the encoder fitted on the same stage split."""
    multivi_cfg = config.multivi
    output_dir = Path(config.experiment.vae_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    has_model = (output_dir / "model.pt").is_file()
    has_meta = (output_dir / "metadata.pkl").is_file()
    if not multivi_cfg.training.retrain and (has_model or has_meta):
        if not (has_model and has_meta):
            raise ValueError(
                f"Incomplete VAE directory {output_dir}: expected both model.pt and metadata.pkl."
            )
        VAEUtils.load_model(config, data_manager)
        log_print(f"Loaded existing MultiVI model from {output_dir}")
        return output_dir

    if data_manager.train_mdata is None:
        raise ValueError("MultiVI requires paired MuData splits.")

    log_print("\nInitializing MultiVI model...")
    arch_cfg = multivi_cfg.architecture
    model = scvi.model.MULTIVI(
        data_manager.train_mdata,
        n_hidden=arch_cfg.n_hidden,
        n_latent=arch_cfg.n_latent,
        n_layers_encoder=arch_cfg.n_layers,
        n_layers_decoder=arch_cfg.n_layers,
        dropout_rate=arch_cfg.dropout_rate,
        gene_likelihood=arch_cfg.gene_likelihood,
        modality_weights=arch_cfg.modality_weights,
        modality_penalty=arch_cfg.modality_penalty,
    )

    train_cfg = multivi_cfg.training
    train_kwargs: dict = {
        "max_epochs": train_cfg.max_epochs,
        "batch_size": train_cfg.batch_size,
        "early_stopping": False,
        "n_epochs_kl_warmup": train_cfg.n_epochs_kl_warmup,
        "accelerator": "cuda",
        "devices": 1,
        "lr": train_cfg.lr,
        "weight_decay": train_cfg.weight_decay,
    }

    if train_cfg.early_stopping:
        train_kwargs["callbacks"] = [
            EarlyStopping(
                monitor="reconstruction_loss_validation",
                mode="min",
                patience=train_cfg.early_stopping_patience,
            )
        ]
        train_kwargs["check_val_every_n_epoch"] = 1

    if train_cfg.check_val_every_n_epoch is not None:
        train_kwargs["check_val_every_n_epoch"] = train_cfg.check_val_every_n_epoch

    model.train(**train_kwargs)
    (output_dir / "metadata.pkl").unlink(missing_ok=True)
    model.save(str(output_dir), overwrite=True)
    VAEUtils.save_metadata_with_per_stage_libs(model, data_manager, output_dir, config=config)
    return output_dir
