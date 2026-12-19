"""Diffusion Forcing training for temporal single-cell sequences."""

import math
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.utilities.types import OptimizerLRScheduler
from torch.optim.lr_scheduler import LambdaLR

from cellpace.utils.config import DiFConfig

from .diffusion import Diffusion


def validate_checkpoint_filename(path: Path, step: int) -> None:
    """Ensure numbered checkpoint filenames match their internal global_step."""
    if path.name.startswith("checkpoint_step="):
        suffix = path.stem.removeprefix("checkpoint_step=")
        if not suffix.isdecimal() or int(suffix) != step:
            raise ValueError(
                f"Checkpoint filename {path.name} does not match internal global_step={step}."
            )


def build_run_spec(config: DictConfig) -> dict[str, Any]:
    """Capture all configuration fields that govern DiF training dynamics."""
    dif = OmegaConf.to_container(config.dif, resolve=True, throw_on_missing=True)
    assert isinstance(dif, dict)
    training = dict(dif["training"])
    training.pop("checkpoint_every", None)
    diffusion = {
        k: dif["diffusion"][k] for k in ("objective", "timesteps", "noise_clip", "schedule")
    }
    seq = OmegaConf.to_container(config.data.sequences, resolve=True, throw_on_missing=True)
    assert isinstance(seq, dict)
    for key in ("force_regenerate", "chunk_size"):
        seq.pop(key, None)
    return {
        "architecture": dif["architecture"],
        "training": training,
        "diffusion": diffusion,
        "sequences": seq,
        "seed": int(config.experiment.seed),
        "num_gpus": int(config.experiment.num_gpus),
    }


class DiffusionForcing(pl.LightningModule):
    def __init__(
        self,
        cfg: DictConfig,
        vae_id: str | None = None,
        run_spec: dict[str, Any] | None = None,
        seed: int = 42,
    ):
        super().__init__()
        resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        DiFConfig.model_validate(resolved)
        self.cfg = OmegaConf.create(resolved)
        self.vae_id = vae_id
        self.run_spec = run_spec
        self.seed = int(seed)
        self.checkpoint_step = 0
        self.save_hyperparameters(
            {"cfg": self.cfg, "vae_id": vae_id, "run_spec": run_spec, "seed": self.seed}
        )
        self.diffusion_model = Diffusion(
            self.cfg.architecture, self.cfg.diffusion, self.cfg.training.loss.snr_clip
        )

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        step = checkpoint.get("global_step")
        if type(step) is not int or step < 0:
            raise ValueError("Checkpoint is missing a valid integer global_step.")
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, dict) or not state_dict:
            raise ValueError("Checkpoint is missing model weights (state_dict).")
        for name, tensor in state_dict.items():
            if not isinstance(tensor, torch.Tensor) or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"Checkpoint contains non-finite weights in {name!r}.")
        hparams = checkpoint.get("hyper_parameters")
        if not isinstance(hparams, dict) or hparams.get("cfg") is None:
            raise ValueError("Checkpoint is missing saved configuration (cfg).")
        self.checkpoint_step = step

        saved_vae_id = hparams.get("vae_id")
        if (self.vae_id is not None or saved_vae_id is not None) and (
            not isinstance(self.vae_id, str) or not self.vae_id or self.vae_id != saved_vae_id
        ):
            raise ValueError(
                "The VAE does not match this DiF checkpoint. Use a separate output directory."
            )

        saved_cfg = OmegaConf.create(hparams["cfg"])
        if saved_cfg.architecture != self.cfg.architecture or any(
            saved_cfg.diffusion[k] != self.cfg.diffusion[k]
            for k in ("objective", "timesteps", "schedule")
        ):
            raise ValueError(
                "Checkpoint architecture or noise schedule differs from configuration."
            )

        if self.run_spec is not None and hparams.get("run_spec") != self.run_spec:
            raise ValueError(
                "Training parameters, seed, or GPU count differ from the checkpoint. "
                "Use a separate output directory."
            )

        if self.run_spec is not None and step > 0:
            trainable = [p for p in self.diffusion_model.parameters() if p.requires_grad]
            opt_states = checkpoint.get("optimizer_states")
            if (
                not isinstance(opt_states, list)
                or len(opt_states) != 1
                or not isinstance(opt_states[0], dict)
                or not opt_states[0].get("param_groups")
                or not isinstance(opt_states[0].get("state"), dict)
                or len(opt_states[0]["state"]) != len(trainable)
            ):
                raise ValueError("Checkpoint is missing complete optimizer state for resuming.")
            for param, p_state in zip(trainable, opt_states[0]["state"].values(), strict=True):
                if not isinstance(p_state, dict):
                    raise ValueError("Checkpoint optimizer state is malformed.")
                for key in ("exp_avg", "exp_avg_sq"):
                    buf = p_state.get(key)
                    if not isinstance(buf, torch.Tensor) or buf.shape != param.shape:
                        raise ValueError("Checkpoint optimizer buffers do not match model shapes.")
                for val in p_state.values():
                    if isinstance(val, torch.Tensor) and not bool(torch.isfinite(val).all()):
                        raise ValueError("Checkpoint optimizer state contains non-finite values.")
            sched_states = checkpoint.get("lr_schedulers")
            if (
                not isinstance(sched_states, list)
                or len(sched_states) != 1
                or not isinstance(sched_states[0], dict)
                or sched_states[0].get("last_epoch") != step
            ):
                raise ValueError("Checkpoint is missing a consistent LR scheduler state.")

    def configure_optimizers(self) -> OptimizerLRScheduler:
        opt_cfg = self.cfg.training.optimizer
        optimizer = torch.optim.AdamW(
            self.diffusion_model.parameters(),
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.weight_decay,
            betas=tuple(opt_cfg.betas),
        )
        warmup = opt_cfg.warmup_steps
        minimum = opt_cfg.lr_min / opt_cfg.lr
        max_steps = self.cfg.training.max_steps

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / warmup
            if step >= max_steps:
                return minimum
            progress = (step - warmup) / (max_steps - warmup)
            return minimum + (1 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": LambdaLR(optimizer, lr_lambda), "interval": "step"},
        }

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int = 0) -> torch.Tensor:
        del batch_idx
        xs = batch["sequence"].transpose(0, 1)
        features = torch.stack([batch["stage_positions"], batch["time_gaps"]], dim=-1).transpose(
            0, 1
        )
        devices = [xs.device] if xs.is_cuda else []
        step_seed = (self.seed + self.global_step * 1_000_003 + self.global_rank * 9_176) % 2**63
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(step_seed)
            levels = torch.randint(0, self.cfg.diffusion.timesteps, xs.shape[:2], device=xs.device)
            loss = self.diffusion_model(xs, features, levels).mean()
        self.log("train/loss", loss, prog_bar=True, logger=False)
        return loss
