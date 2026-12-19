#!/bin/bash
# CellPace Installation Script for Linux
# Install the tested environment from the repository.

set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "========================================"
echo "CellPace Installation (Linux)"
echo "========================================"

if ! command -v conda &> /dev/null; then
    echo "Error: conda not found. Please install Miniconda or Anaconda first."
    exit 1
fi

ENV_NAME="cellpace"

echo ""
echo "Step 1: Setting up conda environment '$ENV_NAME'..."
if conda env list | grep -Eq "^[[:space:]]*$ENV_NAME[[:space:]]"; then
    echo "Environment '$ENV_NAME' already exists. No changes were made." >&2
    exit 1
fi
conda env create --name "$ENV_NAME" --file environment.yaml

echo ""
echo "Step 2: Installing CellPace..."
conda run --name "$ENV_NAME" python -m pip install -e .

echo ""
echo "========================================"
echo "Installation Complete!"
echo "========================================"
echo ""
echo "To use CellPace:"
echo "  conda activate $ENV_NAME"
echo "  cellpace --help"
echo ""
echo "To run tests:"
echo "  python -m pytest tests/ -v"
echo ""
