"""Package CellPace and its command-line interface."""

from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="cellpace",
    version="1.0",
    author="Chen Su and Amin Emad",
    description=(
        "CellPace: A temporal diffusion-forcing framework for simulation, interpolation "
        "and forecasting of single-cell dynamics"
    ),
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="AGPL-3.0",
    license_files=["LICENSE"],
    packages=find_packages(include=["cellpace", "cellpace.*"]),
    install_requires=[
        "anndata>=0.11",
        "mudata>=0.3",
        "numpy>=2.0",
        "omegaconf>=2.3",
        "pandas>=2.2",
        "pydantic>=2.7",
        "pytorch-lightning>=2.6",
        "rich>=13.7",
        "rich-argparse>=1.5",
        "scanpy>=1.11",
        "scipy>=1.13",
        "scvi-tools>=1.3",
        "torch>=2.5.1,<3",
        "tqdm>=4.66",
    ],
    extras_require={"test": ["pytest>=8.0"]},
    entry_points={"console_scripts": ["cellpace=cellpace.__main__:main"]},
    python_requires=">=3.12,<3.15",
)
