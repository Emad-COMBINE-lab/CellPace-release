"""Argument parser for CellPace CLI."""

import argparse

from rich_argparse import RawDescriptionRichHelpFormatter

from cellpace import __version__


def setup_argparse() -> argparse.ArgumentParser:
    """Setup argument parser for CellPace CLI."""

    parser = argparse.ArgumentParser(
        prog="cellpace",
        allow_abbrev=False,
        description="CellPace - Temporal Single-Cell Generation via Latent Diffusion Forcing",
        epilog="""
Requirements:
  • CUDA-capable GPU for training and generation
  • Tested with Python 3.12
  • See installation guide for dependencies

Examples:
  Train scVI encoder:
    $ cellpace train --model scvi --config-file demo/configs/retinal.yaml

  Train MultiVI encoder (for multimodal RNA+ATAC data):
    $ cellpace train --model multivi --config-file demo/configs/multiome.yaml

  Train diffusion model (requires trained scVI/MultiVI):
    $ cellpace train --model dif --config-file demo/configs/retinal.yaml

  Generate cells:
    $ cellpace generate --model dif --config-file demo/configs/retinal.yaml

  With config overrides:
    $ cellpace train --model dif --config-file demo/configs/retinal.yaml \\
        --config dif.training.max_steps=50000 experiment.num_gpus=2
""",
        formatter_class=RawDescriptionRichHelpFormatter,
    )

    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "command",
        choices=["train", "generate"],
        help="train - Train VAE or diffusion model; generate - Generate synthetic cells",
    )
    required.add_argument(
        "--model",
        required=True,
        choices=["scvi", "multivi", "dif"],
        help=(
            "Model type: scvi (VAE for RNA-only), multivi (VAE for multimodal RNA+ATAC), "
            "dif (diffusion model)"
        ),
    )

    config_group = parser.add_argument_group("configuration")
    config_group.add_argument(
        "--config-file",
        required=True,
        metavar="PATH",
        help="Path to the YAML configuration file",
    )
    config_group.add_argument(
        "--config",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="Override config parameters (e.g., dif.training.max_steps=50000)",
    )

    gen_group = parser.add_argument_group("generation options")
    gen_group.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        metavar="PATH",
        help="Use this checkpoint instead of the configured final step",
    )

    parser.add_argument("--version", action="version", version=f"CellPace {__version__}")

    return parser
