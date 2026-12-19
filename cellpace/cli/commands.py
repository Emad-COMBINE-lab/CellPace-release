"""Train and generate commands for CellPace CLI."""

import shutil
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from pytorch_lightning.callbacks import ModelCheckpoint
from scvi.model import MULTIVI
from torch.utils.data import DataLoader

from cellpace import (
    DataManager,
    DiffusionForcing,
    DiFInference,
    GenerationConfig,
    GenerationData,
    ModelConfig,
    log_print,
    train_multivi,
    train_scvi,
)
from cellpace.data.dif import StepBatchSampler
from cellpace.model.dif.core import build_run_spec, validate_checkpoint_filename
from cellpace.model.vae.base import VAEUtils
from cellpace.utils.config import validate_config
from cellpace.utils.logging import run_log


def _prepare_gpu_run(config: DictConfig, command: str, model: str) -> None:
    validate_config(config, command, model)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training and generation.")
    torch.set_float32_matmul_precision("high")


def _mode_abbrev(mode: str) -> str:
    """Return the mode component of an inference directory name."""
    match mode:
        case "noise_start":
            return "ns"
        case "data_start":
            return "ds"
        case _:
            raise ValueError(f"Unknown generation mode {mode!r}.")


def _resolve_dif_checkpoint(
    checkpoint_dir: Path, max_steps: int, model: DiffusionForcing
) -> tuple[Path | None, int]:
    """Validate existing DiF checkpoints and select the furthest valid step."""
    candidates = sorted(checkpoint_dir.glob("*.ckpt"))
    if not candidates:
        return None, 0

    expected_keys = set(model.state_dict())
    best_path: Path | None = None
    best_step = -1
    for path in candidates:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid checkpoint file: {path}")
        model.on_load_checkpoint(raw)
        if set(raw["state_dict"]) != expected_keys:
            raise ValueError(f"Checkpoint state_dict keys do not match model: {path}")
        step = int(raw["global_step"])
        validate_checkpoint_filename(path, step)
        if step > best_step or (step == best_step and path.name != "last.ckpt"):
            best_step = step
            best_path = path

    if best_step > max_steps:
        raise ValueError(
            f"Existing checkpoint at step {best_step} exceeds max_steps={max_steps}. "
            "Use a separate output directory."
        )
    if best_step == max_steps and best_path is not None:
        final_checkpoint = checkpoint_dir / f"checkpoint_step={max_steps}.ckpt"
        if not final_checkpoint.is_file():
            shutil.copy2(best_path, final_checkpoint)
        return final_checkpoint, max_steps
    return best_path, best_step


def train(config: DictConfig, model_type: str) -> None:
    """Fit an encoder or train the diffusion model on its latents."""
    _prepare_gpu_run(config, "train", model_type)
    exp_cfg = config.experiment
    data_manager = DataManager(config.data, seed=exp_cfg.seed, vae_type=exp_cfg.vae_to_use)
    if model_type == "scvi":
        train_scvi(config, data_manager)
        return
    if model_type == "multivi":
        train_multivi(config, data_manager)
        return

    train_cfg = config.dif.training
    vae_model, vae_meta = VAEUtils.load_model(config, data_manager)
    model = DiffusionForcing(
        config.dif,
        vae_id=vae_meta["vae_id"],
        run_spec=build_run_spec(config),
        seed=exp_cfg.seed,
    )
    checkpoint_dir = Path(exp_cfg.dif_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    max_steps = train_cfg.max_steps
    final_checkpoint = checkpoint_dir / f"checkpoint_step={max_steps}.ckpt"
    ckpt_path, resume_step = _resolve_dif_checkpoint(checkpoint_dir, max_steps, model)
    if resume_step == max_steps:
        log_print(f"Training already complete at {final_checkpoint}.")
        return
    if ckpt_path is not None:
        log_print(f"Resuming training from {ckpt_path} (step {resume_step})")

    data_manager.train_adata.obsm["X_latent"] = vae_model.get_latent_representation()
    dataset = data_manager.create_dif_dataset()
    num_devices = exp_cfg.num_gpus
    sampler = StepBatchSampler(
        dataset_len=len(dataset),
        batch_size=train_cfg.batch_size,
        seed=exp_cfg.seed,
        start_step=resume_step,
        max_steps=max_steps,
        world_size=num_devices,
    )
    dataloader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=exp_cfg.num_workers,
        pin_memory=exp_cfg.pin_memory,
    )
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="checkpoint_{step}",
        save_top_k=-1,
        every_n_train_steps=train_cfg.checkpoint_every,
        save_last=True,
        save_on_train_epoch_end=False,
        verbose=True,
        enable_version_counter=False,
    )

    strategy = exp_cfg.strategy
    log_print(f"\nStarting DiF training on {num_devices} GPU(s) (strategy: {strategy})...")

    trainer = pl.Trainer(
        max_steps=train_cfg.max_steps,
        accelerator="gpu",
        devices=num_devices,
        strategy=strategy,
        use_distributed_sampler=False,
        precision="16-mixed",
        gradient_clip_val=train_cfg.optimizer.gradient_clip_val,
        gradient_clip_algorithm="norm",
        default_root_dir=exp_cfg.dif_dir,
        logger=False,
        callbacks=[checkpoint_callback],
        enable_progress_bar=True,
    )

    trainer.fit(model, train_dataloaders=dataloader, ckpt_path=ckpt_path, weights_only=False)
    if trainer.global_step == max_steps and max_steps % train_cfg.checkpoint_every:
        trainer.save_checkpoint(final_checkpoint)
        trainer.save_checkpoint(checkpoint_dir / "last.ckpt")
    log_print("\nTraining complete!")
    log_print(f"Checkpoints saved in: {checkpoint_dir}/")


def generate(config: DictConfig, checkpoint_path: str | None = None) -> str:
    """Generate samples and return the output directory."""
    _prepare_gpu_run(config, "generate", "dif")
    data_cfg, exp_cfg, dif_cfg = config.data, config.experiment, config.dif
    gen_cfg = dif_cfg.generation

    if checkpoint_path is None:
        checkpoint_dir = Path(exp_cfg.dif_dir) / "checkpoints"
        max_steps = dif_cfg.training.max_steps
        ckpt = checkpoint_dir / f"checkpoint_step={max_steps}.ckpt"
        if not ckpt.exists():
            raise ValueError(f"Checkpoint not found for max_steps={max_steps}: {ckpt}")
        resolved_ckpt = str(ckpt)
        log_print(f"Using checkpoint for max_steps={max_steps}: {resolved_ckpt}")
    else:
        resolved_ckpt = checkpoint_path

    mode = gen_cfg.mode
    base_dir = Path(exp_cfg.dif_dir)
    mode_abbrev = _mode_abbrev(mode)
    inference = DiFInference(
        resolved_ckpt,
        torch.device("cuda"),
        vae_dir=exp_cfg.vae_dir,
        diffusion_cfg=dif_cfg.diffusion,
    )
    if inference.architecture != dif_cfg.architecture:
        raise ValueError("The checkpoint architecture differs from the configuration.")
    infer_output_dir = base_dir / f"infer_{mode_abbrev}_step_{inference.iteration}"
    infer_output_dir.mkdir(parents=True, exist_ok=True)

    log_path = infer_output_dir / "generate.log"
    with run_log(log_path):
        log_print(f"Mode: {mode}, Checkpoint: {resolved_ckpt}")
        vae_type = exp_cfg.vae_to_use

        data_manager = DataManager(data_cfg, seed=exp_cfg.seed, vae_type=vae_type)
        log_print(f"Loading {vae_type.upper()} model from {exp_cfg.vae_dir}")

        vae_model, _ = VAEUtils.load_model(config, data_manager)
        data_manager.train_adata.obsm["X_latent"] = vae_model.get_latent_representation()
        if data_manager.test_adata.n_obs:
            if isinstance(vae_model, MULTIVI):
                data_manager.test_adata.obsm["X_latent"] = vae_model.get_latent_representation(
                    adata=data_manager.test_mdata
                )
            else:
                data_manager.test_adata.obsm["X_latent"] = vae_model.get_latent_representation(
                    adata=data_manager.test_adata
                )

        inference_dir = inference.generate_and_save_samples(
            gen_config=GenerationConfig(
                mode=mode,
                num_samples=gen_cfg.n_samples,
                batch_size=gen_cfg.batch_size,
                decode_batch_size=gen_cfg.decode_batch_size,
                verbose=gen_cfg.verbose,
            ),
            model_config=ModelConfig(
                uncertainty_scale=gen_cfg.uncertainty_scale,
                chunk_size=data_cfg.sequences.chunk_size,
                scheduling_matrix=gen_cfg.scheduling_matrix,
            ),
            gen_data=GenerationData(
                data_manager=data_manager,
                vae_model=vae_model,
                output_dir=infer_output_dir,
            ),
        )
        log_print(f"\nGenerated samples saved to: {inference_dir}")

    return str(inference_dir)
