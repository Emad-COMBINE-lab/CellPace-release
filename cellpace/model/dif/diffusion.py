"""Per-position diffusion training and DDIM or DDPM sampling."""

from typing import NamedTuple

import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn import functional as F

from .transformer import Transformer
from .utils import (
    cosine_beta_schedule,
    extract,
    linear_beta_schedule,
    sigmoid_beta_schedule,
)


class ModelPrediction(NamedTuple):
    pred_noise: torch.Tensor
    pred_x_start: torch.Tensor


class Diffusion(nn.Module):
    """Diffusion equations adapted from lucidrains/denoising-diffusion-pytorch."""

    alphas_cumprod: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor
    sqrt_recip_alphas_cumprod: torch.Tensor
    sqrt_recipm1_alphas_cumprod: torch.Tensor
    posterior_log_variance_clipped: torch.Tensor
    posterior_mean_coef1: torch.Tensor
    posterior_mean_coef2: torch.Tensor
    clipped_snr: torch.Tensor
    snr: torch.Tensor
    sampling_steps: torch.Tensor

    def __init__(self, architecture: DictConfig, diffusion_cfg: DictConfig, snr_clip: float):
        super().__init__()
        self.diffusion_cfg = diffusion_cfg
        self.is_causal = architecture.causal
        self.clip_noise = diffusion_cfg.noise_clip
        self.is_ddim_sampling = diffusion_cfg.sampling_timesteps < diffusion_cfg.timesteps
        transformer = architecture.transformer
        self.model = Transformer(
            x_dim=architecture.input_dim,
            size=transformer.hidden_dim,
            num_layers=transformer.n_layers,
            nhead=transformer.n_heads,
            dim_feedforward=transformer.feedforward_dim,
            gap_scale=architecture.gap_modeling.gap_scale,
            dropout=transformer.dropout,
        )
        self._build_buffer(snr_clip)

    def configure_sampling(self, diffusion_cfg: DictConfig) -> None:
        """Apply inference-time DDIM/DDPM step count, eta, and stabilization overrides."""
        for key in ("objective", "timesteps", "schedule"):
            if diffusion_cfg[key] != self.diffusion_cfg[key]:
                raise ValueError(f"Checkpoint diffusion {key} differs from configuration.")
        self.diffusion_cfg = diffusion_cfg
        self.clip_noise = diffusion_cfg.noise_clip
        self.is_ddim_sampling = diffusion_cfg.sampling_timesteps < diffusion_cfg.timesteps
        self.sampling_steps = torch.linspace(
            -1,
            diffusion_cfg.timesteps - 1,
            steps=diffusion_cfg.sampling_timesteps + 1,
            device=self.alphas_cumprod.device,
        ).long()

    def _build_buffer(self, snr_clip: float) -> None:
        cfg = self.diffusion_cfg
        schedule = cfg.schedule
        match schedule.type:
            case "linear":
                betas = linear_beta_schedule(cfg.timesteps, **schedule.linear)
            case "cosine":
                betas = cosine_beta_schedule(cfg.timesteps, schedule.cosine.offset)
            case "sigmoid":
                betas = sigmoid_beta_schedule(cfg.timesteps, **schedule.sigmoid)
            case _:
                raise ValueError(f"Unknown beta schedule {schedule.type!r}.")
        if not torch.all((betas > 0) & (betas < 1)):
            raise ValueError("The noise schedule must produce betas strictly between 0 and 1.")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        def register_buffer(name, val):
            self.register_buffer(name, val.to(torch.float32))

        register_buffer("alphas_cumprod", alphas_cumprod)
        register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        # The posterior variance is zero at the clean endpoint.
        register_buffer(
            "posterior_log_variance_clipped",
            torch.log(posterior_variance.clamp(min=1e-20)),
        )
        register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

        # Min-SNR weighting (https://arxiv.org/abs/2303.09556).
        snr = alphas_cumprod / (1 - alphas_cumprod).clamp(min=1e-8)
        register_buffer("clipped_snr", snr.clamp(max=snr_clip))
        register_buffer("snr", snr)
        # Schedule index zero denotes clean data, represented by diffusion time -1.
        self.register_buffer(
            "sampling_steps",
            torch.linspace(-1, cfg.timesteps - 1, steps=cfg.sampling_timesteps + 1).long(),
            persistent=False,
        )

    def model_predictions(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        stage_positions: torch.Tensor,
    ) -> ModelPrediction:
        model_output = self.model(x, t, stage_positions, is_causal=self.is_causal)

        if self.diffusion_cfg.objective == "pred_noise":
            pred_noise = torch.clamp(model_output, -self.clip_noise, self.clip_noise)
            x_start = self.predict_start_from_noise(x, t, pred_noise)

        elif self.diffusion_cfg.objective == "pred_x0":
            x_start = model_output
            pred_noise = self.predict_noise_from_start(x, t, x_start)

        elif self.diffusion_cfg.objective == "pred_v":
            v = model_output
            x_start = self.predict_start_from_v(x, t, v)
            pred_noise = self.predict_noise_from_start(x, t, x_start)
        else:
            raise ValueError(f"Unknown objective {self.diffusion_cfg.objective!r}.")

        return ModelPrediction(pred_noise, x_start)

    def predict_start_from_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return (
            extract(self.sqrt_recip_alphas_cumprod, t) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, t) * noise
        )

    def predict_noise_from_start(
        self, x_t: torch.Tensor, t: torch.Tensor, x0: torch.Tensor
    ) -> torch.Tensor:
        return (extract(self.sqrt_recip_alphas_cumprod, t) * x_t - x0) / extract(
            self.sqrt_recipm1_alphas_cumprod, t
        )

    def predict_v(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return (
            extract(self.sqrt_alphas_cumprod, t) * noise
            - extract(self.sqrt_one_minus_alphas_cumprod, t) * x_start
        )

    def predict_start_from_v(
        self, x_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        return (
            extract(self.sqrt_alphas_cumprod, t) * x_t
            - extract(self.sqrt_one_minus_alphas_cumprod, t) * v
        )

    def q_posterior(
        self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        posterior_mean = (
            extract(self.posterior_mean_coef1, t) * x_start
            + extract(self.posterior_mean_coef2, t) * x_t
        )
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t)
        return posterior_mean, posterior_log_variance_clipped

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            extract(self.sqrt_alphas_cumprod, t) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t) * noise
        )

    def compute_loss_weights(self, noise_levels: torch.Tensor) -> torch.Tensor:
        snr = self.snr[noise_levels]
        clipped_snr = self.clipped_snr[noise_levels]

        match self.diffusion_cfg.objective:
            case "pred_noise":
                base_weights = clipped_snr / snr.clamp(min=1e-8)
            case "pred_x0":
                base_weights = clipped_snr
            case "pred_v":
                base_weights = clipped_snr / (snr + 1).clamp(min=1e-8)
            case _:
                raise ValueError(f"unknown objective {self.diffusion_cfg.objective}")

        return base_weights

    def _noise(self, x: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(x).clamp(-self.clip_noise, self.clip_noise)

    def forward(
        self,
        x: torch.Tensor,
        stage_positions: torch.Tensor,
        noise_levels: torch.Tensor,
    ) -> torch.Tensor:
        noise = self._noise(x)
        noised_x = self.q_sample(x, noise_levels, noise)
        pred = self.model(noised_x, noise_levels, stage_positions, is_causal=self.is_causal)

        if self.diffusion_cfg.objective == "pred_noise":
            target = noise
        elif self.diffusion_cfg.objective == "pred_x0":
            target = x
        elif self.diffusion_cfg.objective == "pred_v":
            target = self.predict_v(x, noise_levels, noise)
        else:
            raise ValueError(f"unknown objective {self.diffusion_cfg.objective}")

        loss = F.mse_loss(pred, target.detach(), reduction="none")
        return loss * self.compute_loss_weights(noise_levels).unsqueeze(-1)

    def sample_step(
        self,
        x: torch.Tensor,
        stage_positions: torch.Tensor,
        curr_noise_level: torch.Tensor,
        next_noise_level: torch.Tensor,
    ) -> torch.Tensor:
        """Denoise a window while preserving all positions held by the schedule."""
        if curr_noise_level.shape != x.shape[:2] or next_noise_level.shape != x.shape[:2]:
            raise ValueError("Expected noise levels of shape (T, B).")
        if not torch.all(
            (next_noise_level >= 0)
            & (next_noise_level <= curr_noise_level)
            & (curr_noise_level <= self.diffusion_cfg.sampling_timesteps)
        ):
            raise ValueError(
                "Noise levels must be non-increasing and within the sampling schedule."
            )
        current = self.sampling_steps[curr_noise_level]
        following = self.sampling_steps[next_noise_level]
        if not self.is_ddim_sampling and torch.any(current - following > 1):
            raise ValueError("DDPM requires each noise level to stay fixed or decrease by one.")

        # Apply stabilization only to the context seen by the denoiser.
        t = torch.where(current < 0, self.diffusion_cfg.stabilization_level - 1, current)
        context_noise = torch.zeros_like(x) if self.is_ddim_sampling else self._noise(x)
        stabilized = self.q_sample(x, t, context_noise)
        inputs = torch.where((current < 0).unsqueeze(-1), stabilized, x)
        pred = self.model_predictions(inputs, t, stage_positions)
        if self.is_ddim_sampling:
            updated = self._ddim_update(pred, t, following)
        else:
            mean, log_variance = self.q_posterior(pred.pred_x_start, inputs, t)
            noise = torch.where((t > 0).unsqueeze(-1), self._noise(x), 0)
            updated = mean + torch.exp(0.5 * log_variance) * noise
        return torch.where((current == following).unsqueeze(-1), x, updated)

    def _ddim_update(
        self, pred: ModelPrediction, t: torch.Tensor, following: torch.Tensor
    ) -> torch.Tensor:
        alpha = self.alphas_cumprod[t]
        alpha_next = torch.where(following < 0, 1.0, self.alphas_cumprod[following])
        sigma = (
            self.diffusion_cfg.sampling.eta
            * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
        )
        c = (1 - alpha_next - sigma**2).clamp_min(0).sqrt()
        return (
            pred.pred_x_start * alpha_next.sqrt().unsqueeze(-1)
            + pred.pred_noise * c.unsqueeze(-1)
            + sigma.unsqueeze(-1) * self._noise(pred.pred_x_start)
        )
