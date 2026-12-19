"""Noise schedules, config dataclasses, and tensor utilities for DiF."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from scvi.model import MULTIVI, SCVI

    from cellpace.data.manager import DataManager


@dataclass
class GenerationConfig:
    """Sample counts and batch sizes for generation and decoding."""

    mode: str
    num_samples: int
    batch_size: int
    decode_batch_size: int
    verbose: bool


@dataclass
class ModelConfig:
    """Parameters for denoising successive windows."""

    uncertainty_scale: float
    chunk_size: int
    scheduling_matrix: str


@dataclass
class GenerationData:
    data_manager: "DataManager"
    vae_model: "SCVI | MULTIVI"
    output_dir: Path


def extract(values: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Gather a coefficient per position and broadcast over latent dimensions."""
    return values[levels].unsqueeze(-1)


def linear_beta_schedule(
    timesteps: int, scale_factor: float, beta_start_scale: float, beta_end_scale: float
) -> torch.Tensor:
    """
    linear schedule, proposed in original ddpm paper
    """
    scale = scale_factor / timesteps
    beta_start = scale * beta_start_scale
    beta_end = scale * beta_end_scale
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float) -> torch.Tensor:
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


def sigmoid_beta_schedule(timesteps: int, start: float, end: float, tau: float) -> torch.Tensor:
    """
    sigmoid schedule
    proposed in https://arxiv.org/abs/2212.11972 - Figure 8
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
    v_start = torch.tensor(start / tau).sigmoid()
    v_end = torch.tensor(end / tau).sigmoid()
    alphas_cumprod = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (v_end - v_start)
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)
