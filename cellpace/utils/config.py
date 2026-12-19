"""Configuration loading and validation."""

from pathlib import Path
from typing import Annotated, Literal

from omegaconf import DictConfig, OmegaConf
from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictBool,
)

from .common import _extract_stage_number

Name = Annotated[str, Field(min_length=1, pattern=r"\S")]
Probability = Annotated[float, Field(ge=0, le=1)]
Beta = Annotated[float, Field(ge=0, lt=1)]
Stage = Name | int | float


class _Section(BaseModel, extra="forbid", allow_inf_nan=False):
    pass


class _Experiment(_Section):
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    output_root: Name
    vae_to_use: Literal["scvi", "multivi"]
    vae_dir: Name
    dif_dir: Name
    num_workers: NonNegativeInt
    pin_memory: StrictBool
    num_gpus: PositiveInt
    strategy: Literal["auto", "ddp"]


class _Paths(_Section):
    input: Name
    preprocess_cache: Name
    dif_seq_cache: Name


class StageHoldout(_Section):
    train: Annotated[list[Stage], Field(min_length=1)]
    val_interp: list[Stage]
    val_extrap: list[Stage]
    test_interp: list[Stage]
    test_extrap: list[Stage]

    def model_post_init(self, _context) -> None:
        assigned: dict[float, str] = {}
        for split, stages in self.model_dump().items():
            for stage in stages:
                time = _extract_stage_number(stage)
                if time in assigned:
                    raise ValueError(
                        f"Stage {stage!r} occurs in both {assigned[time]} and {split}."
                    )
                assigned[time] = split
        if len(self.train + self.val_interp + self.val_extrap) < 2:
            raise ValueError("Training requires at least two distinct time points.")


class _Split(_Section):
    stage_holdout: StageHoldout


class _Columns(_Section):
    stage_real: Name


class _Sequences(_Section):
    length: PositiveInt
    chunk_size: PositiveInt
    min_cells_per_stage: PositiveInt
    n_sequences: PositiveInt
    force_regenerate: StrictBool

    def model_post_init(self, _context) -> None:
        if self.chunk_size > self.length:
            raise ValueError("chunk_size cannot exceed sequence length.")


class DataConfig(_Section):
    paths: _Paths
    split: _Split
    columns: _Columns
    sequences: _Sequences


class RNADataConfig(DataConfig):
    special_genes_to_include: list[Name]
    n_genes: PositiveInt
    vae_use_layer: Name


class _Encoder(_Section):
    n_hidden: PositiveInt
    n_latent: PositiveInt
    n_layers: PositiveInt
    dropout_rate: Probability
    gene_likelihood: Literal["zinb", "nb", "poisson"]


class _MultiEncoder(_Encoder):
    modality_weights: Literal["equal", "universal"]
    modality_penalty: Literal["Jeffreys", "MMD", "None"]


class _EarlyStopping(_Section):
    enabled: StrictBool
    patience: NonNegativeInt


class _SCVITraining(_Section):
    max_epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    weight_decay: NonNegativeFloat
    retrain: StrictBool
    early_stopping: _EarlyStopping


class _MultiVITraining(_Section):
    max_epochs: PositiveInt
    batch_size: PositiveInt
    lr: PositiveFloat
    weight_decay: NonNegativeFloat
    early_stopping: StrictBool
    early_stopping_patience: NonNegativeInt
    n_epochs_kl_warmup: NonNegativeInt
    check_val_every_n_epoch: PositiveInt | None
    retrain: StrictBool


class _SCVI(_Section):
    architecture: _Encoder
    training: _SCVITraining


class _MultiVI(_Section):
    architecture: _MultiEncoder
    training: _MultiVITraining


class _Transformer(_Section):
    n_layers: PositiveInt
    n_heads: PositiveInt
    hidden_dim: Annotated[int, Field(ge=8, multiple_of=4)]
    feedforward_dim: PositiveInt
    dropout: Probability


class _Gap(_Section):
    gap_scale: NonNegativeFloat


class _Architecture(_Section):
    input_dim: PositiveInt
    sequence_length: PositiveInt
    causal: StrictBool
    gap_modeling: _Gap
    transformer: _Transformer


class _Optimizer(_Section):
    lr: PositiveFloat
    lr_min: NonNegativeFloat
    weight_decay: NonNegativeFloat
    betas: Annotated[list[Beta], Field(min_length=2, max_length=2)]
    warmup_steps: NonNegativeInt
    gradient_clip_val: NonNegativeFloat


class _Loss(_Section):
    snr_clip: PositiveFloat


class _Training(_Section):
    max_steps: PositiveInt
    batch_size: PositiveInt
    checkpoint_every: PositiveInt
    loss: _Loss
    optimizer: _Optimizer


class _Cosine(_Section):
    offset: NonNegativeFloat


class _CosineSchedule(_Section):
    type: Literal["cosine"]
    cosine: _Cosine


class _Linear(_Section):
    scale_factor: PositiveFloat
    beta_start_scale: PositiveFloat
    beta_end_scale: PositiveFloat


class _LinearSchedule(_Section):
    type: Literal["linear"]
    linear: _Linear


class _Sigmoid(_Section):
    start: float
    end: float
    tau: PositiveFloat


class _SigmoidSchedule(_Section):
    type: Literal["sigmoid"]
    sigmoid: _Sigmoid


class _Sampling(_Section):
    eta: Probability


class _Diffusion(_Section):
    objective: Literal["pred_x0", "pred_v", "pred_noise"]
    timesteps: PositiveInt
    sampling_timesteps: PositiveInt
    noise_clip: PositiveFloat
    schedule: _CosineSchedule | _LinearSchedule | _SigmoidSchedule = Field(discriminator="type")
    sampling: _Sampling
    stabilization_level: PositiveInt


class _Generation(_Section):
    mode: Literal["noise_start", "data_start"]
    n_samples: PositiveInt
    batch_size: PositiveInt
    decode_batch_size: PositiveInt
    verbose: StrictBool
    scheduling_matrix: Literal["pyramid", "full_sequence", "autoregressive", "trapezoid"]
    uncertainty_scale: NonNegativeFloat


class DiFConfig(_Section):
    architecture: _Architecture
    training: _Training
    diffusion: _Diffusion
    generation: _Generation

    def model_post_init(self, _context) -> None:
        transformer = self.architecture.transformer
        if transformer.hidden_dim % transformer.n_heads:
            raise ValueError("hidden_dim must be divisible by n_heads.")
        if self.diffusion.sampling_timesteps > self.diffusion.timesteps:
            raise ValueError("sampling_timesteps cannot exceed timesteps.")
        if self.generation.uncertainty_scale > self.diffusion.sampling_timesteps:
            raise ValueError("uncertainty_scale cannot exceed sampling_timesteps.")
        if self.training.optimizer.lr_min > self.training.optimizer.lr:
            raise ValueError("lr_min cannot exceed lr.")
        if self.diffusion.stabilization_level > self.diffusion.timesteps:
            raise ValueError("stabilization_level cannot exceed timesteps.")


class _RNARun(_Section):
    experiment: _Experiment
    data: RNADataConfig
    scvi: _SCVI
    dif: DiFConfig


class _MultiomeRun(_Section):
    experiment: _Experiment
    data: DataConfig
    multivi: _MultiVI
    dif: DiFConfig


def load_config(config_file: str | Path) -> DictConfig:
    """Load a YAML configuration and resolve relative paths from its directory."""
    source = Path(config_file).expanduser().resolve(strict=True)
    config = OmegaConf.load(source)
    if not isinstance(config, DictConfig):
        raise ValueError(f"Expected a YAML mapping in {source}.")
    for section, fields in (
        (config.experiment, ("output_root", "vae_dir", "dif_dir")),
        (config.data.paths, ("input", "preprocess_cache", "dif_seq_cache")),
    ):
        for key in fields:
            if OmegaConf.is_interpolation(section, key):
                continue
            value = section[key]
            if isinstance(value, str) and value.strip() and not Path(value).is_absolute():
                section[key] = str((source.parent / value).resolve())
    return config


def validate_config(config: DictConfig, command: str, model: str) -> None:
    """Check the selected encoder, command, and shared dimensions."""
    vae = config.experiment.vae_to_use
    if vae not in ("scvi", "multivi"):
        raise ValueError(f"Unknown experiment.vae_to_use {vae!r}.")
    if command not in ("train", "generate"):
        raise ValueError(f"Unknown command {command!r}.")
    if model != "dif" and (command != "train" or model != vae):
        raise ValueError(f"Cannot {command} --model {model} with experiment.vae_to_use={vae}.")
    schema = _RNARun if vae == "scvi" else _MultiomeRun
    schema.model_validate(OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
    arch = config.dif.architecture
    if arch.input_dim != config[vae].architecture.n_latent:
        raise ValueError("dif.architecture.input_dim must match the VAE n_latent.")
    seq = config.data.sequences
    if arch.sequence_length != seq.length:
        raise ValueError("sequence_length must equal data.sequences.length.")
    if config.dif.generation.mode == "data_start" and seq.chunk_size == seq.length:
        raise ValueError("data_start requires chunk_size to leave room for context.")
