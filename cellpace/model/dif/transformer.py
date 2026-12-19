"""Transformer denoiser with adaptive layer normalization for biological time."""

import math

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int, theta: int = 10000) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class AdaLNTransformerBlock(nn.Module):
    """Pre-norm self-attention and feed-forward layers conditioned on biological time."""

    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.0):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=False)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor (T, B, D)
            scale: Scale parameters for AdaLN (T, B, D)
            shift: Shift parameters for AdaLN (T, B, D)
            attn_mask: Optional attention mask
            is_causal: Whether to use causal attention
        """
        x_norm = self.norm1(x)
        x_norm = x_norm * (1 + scale) + shift
        attn_out, _ = self.self_attn(
            x_norm, x_norm, x_norm, attn_mask=attn_mask, is_causal=is_causal
        )
        x = x + self.dropout1(attn_out)

        x_norm = self.norm2(x)
        x_norm = x_norm * (1 + scale) + shift
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(x_norm))))
        return x + self.dropout2(ff_out)


class Transformer(nn.Module):
    def __init__(
        self,
        x_dim,
        size: int,
        num_layers: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        gap_scale: float,
    ):
        super().__init__()
        self.gap_scale = gap_scale
        self.transformer_blocks = nn.ModuleList(
            [
                AdaLNTransformerBlock(size, nhead, dim_feedforward, dropout)
                for _ in range(num_layers)
            ]
        )
        k_embed_dim = size // 2

        time_out = nn.Linear(size // 2, size * 2)
        nn.init.zeros_(time_out.weight)
        nn.init.zeros_(time_out.bias)
        self.biological_time_mlp = nn.Sequential(
            nn.Linear(2, size // 2),
            nn.SiLU(),
            time_out,
        )

        self.k_embed = SinusoidalPosEmb(dim=k_embed_dim)

        self.init_mlp = nn.Sequential(
            nn.Linear(x_dim + k_embed_dim, size),
            nn.ReLU(),
            nn.Linear(size, size),
        )
        self.out = nn.Linear(size, x_dim)

    def forward(
        self, x: torch.Tensor, k: torch.Tensor, stage_positions: torch.Tensor, is_causal: bool
    ) -> torch.Tensor:
        """Condition each (time, batch) position on its normalized time and preceding gap."""
        if stage_positions.shape != (*x.shape[:2], 2) or k.shape != x.shape[:2]:
            raise ValueError("Expected stage_positions (T, B, 2) and noise levels (T, B).")
        bio_input = torch.stack(
            [stage_positions[..., 0], stage_positions[..., 1] * self.gap_scale], dim=-1
        )
        scale, shift = self.biological_time_mlp(bio_input).chunk(2, dim=-1)
        k_embed = self.k_embed(k.flatten()).reshape(*k.shape, -1)
        x = self.init_mlp(torch.cat((x, k_embed), dim=-1))

        mask = (
            nn.Transformer.generate_square_subsequent_mask(len(x), x.device) if is_causal else None
        )

        for block in self.transformer_blocks:
            x = block(x, scale, shift, attn_mask=mask, is_causal=is_causal)

        return self.out(x)
