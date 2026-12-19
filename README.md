# CellPace: A temporal diffusion-forcing framework for simulation, interpolation and forecasting of single-cell dynamics

CellPace generates single-cell profiles at observed and unobserved time points, enabling simulation, temporal interpolation and forecasting of cellular dynamics. It supports both scRNA-seq and paired RNA–ATAC data.

CellPace combines a variational autoencoder (scVI or MultiVI) with a diffusion-forcing Transformer that models irregular temporal intervals.

If you find CellPace useful, please consider giving it a ⭐

## 📋 System Requirements

- **Python:** 3.12+
- **PyTorch:** 2.5.1+ with CUDA
- **Core packages:** `scvi-tools` 1.4.0.post1, `scanpy` 1.11.5, `pytorch-lightning` 2.6.0
- **Tested on:** Ubuntu 20.04 (Linux 5.4.0), NVIDIA GeForce RTX 3090, CUDA 11.8

## 🔧 Installation

### Option 1: Quick Install (Recommended)

```bash
bash install.sh
conda activate cellpace
```

Typical installation time is ~3–5 minutes on a normal Linux workstation.

### Option 2: From Environment File

```bash
conda env create -f environment.yaml
conda activate cellpace
python -m pip install -e .
```

## 📊 Data Format

**scVI (RNA-only, `.h5ad`)**
- `adata.obs[data.columns.stage_real]`: temporal stage labels (e.g., somite stages or developmental time points)
- `adata.layers['raw_counts']`: raw UMI counts (configured via `data.vae_use_layer`)
- `adata.X`: log-normalized expression used to select highly variable genes on training stages

**MultiVI (Paired RNA + ATAC, `.h5mu`)**
- `mdata['rna']` and `mdata['atac']` with raw counts in `.X`
- Matching unique cell IDs, observation order, and temporal stage labels across both modalities

### Demo Dataset

`demo/data/demo_retinal_progenitor.h5ad` contains a subsampled mouse retinal progenitor dataset (1,554 cells across 100 preselected genes; 31 modeled somite stages with 50 cells each, totaling 1,550 modeled cells). For a full-scale retinal run on an unsubsampled panel, override `data.n_genes=3000` and `dif.training.max_steps=20000` in a separate output directory. To prepare a 100-gene demo subset from a full retinal H5AD file:

```bash
python demo/data/subsample_data.py SOURCE.h5ad DESTINATION.h5ad
```

Set a separate `experiment.output_root` whenever changing the input dataset or held-out stage split.

## 🚀 Quick Start

The steps below run the included retinal progenitor demo end to end (tested on NVIDIA GeForce RTX 3090).

### 1. Train VAE Encoder

```bash
cellpace train --model scvi --config-file demo/configs/retinal.yaml
```

Saves `model.pt` and per-stage library size metadata (`metadata.pkl`) under `demo/output/retinal/scvi/` (~30 seconds on 1× RTX 3090 with early stopping).

### 2. Train Diffusion Model

```bash
cellpace train --model dif --config-file demo/configs/retinal.yaml
```

Use `--config experiment.num_gpus=2` for multi-GPU training (~25 minutes for 10,000 steps on 1× RTX 3090, or ~15 minutes on 2× RTX 3090). Sampled sequence indices (~35 MB for 1M nine-stage windows) are cached under `demo/output/retinal/dif-pred_x0/input_seq/`, and checkpoints are saved in `demo/output/retinal/dif-pred_x0/checkpoints/`.

### 3. Generate Cells

```bash
cellpace generate --model dif --config-file demo/configs/retinal.yaml
```

By default, CellPace generates 1,000 cells per stage across 31 developmental stages (31,000 cells in total) using pyramid DDIM scheduling (~1–2 minutes on 1× RTX 3090). Pass `--checkpoint PATH` to sample from a specific checkpoint, or `--config dif.generation.mode=data_start` to condition on observed context stages. Output files are written to `demo/output/retinal/dif-pred_x0/infer_ns_step_10000/`:

```text
infer_ns_step_10000/
├── generated_latents.h5ad
├── generated_gex.h5ad
├── real_latents.h5ad
└── real_gex.h5ad
```

## 🧬 Multiome Workflow

Point `data.paths.input` in `demo/configs/multiome.yaml` to a paired `.h5mu` dataset, then run:

```bash
cellpace train --model multivi --config-file demo/configs/multiome.yaml
cellpace train --model dif --config-file demo/configs/multiome.yaml
cellpace generate --model dif --config-file demo/configs/multiome.yaml
```

## 🧪 Tests

```bash
python -m pytest -q tests
```

## 📄 License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See `LICENSE` for details.

## 🙏 Acknowledgments

### Core Frameworks

- **scvi-tools** ([scverse/scvi-tools](https://github.com/scverse/scvi-tools)): Lopez, R., et al., *Deep generative modeling for single-cell transcriptomics*, Nature Methods, 2018; Ashuach, T., et al., *MultiVI: deep generative model for the integration of multimodal data*, Nature Methods, 2023.
- **Diffusion Forcing** ([buoyancy99/diffusion-forcing](https://github.com/buoyancy99/diffusion-forcing)): Chen, B., et al., *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*, NeurIPS, 2024.

Upstream attribution notice required by Diffusion Forcing:

"This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template [repo](https://github.com/buoyancy99/research-template). By its license, you must keep the above sentence in `README.md` and the `LICENSE` file to credit the author."

### Datasets

- **Mouse Prenatal Development Atlas** ([CZ CELLxGENE](https://cellxgene.cziscience.com/collections/45d5d2c3-bc28-4814-aed6-0bb6f0e11c82)): Qiu, C., et al., *A single-cell time-lapse of mouse prenatal development from gastrula to birth*, Nature, 2024, 626(8001): 1084-1093.
- **Mouse Palate Multiome** ([fangfang0906/Single_cell_multiome_palate](https://github.com/fangfang0906/Single_cell_multiome_palate)): Yan, F., et al., *Single-cell multiomics decodes regulatory programs for mouse secondary palate development*, Nature Communications, 2024, 15(1): 821.
- **Mouse Pancreas Multiome** ([GEO: GSE275562](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE275562)): Klein, D., et al., *Mapping cells through time and space with moscot*, Nature, 2025, 638(8052): 1065-1075.
- **Zebrafish Embryogenesis Perturbation Atlas (ZSCAPE)** ([GEO: GSE202639](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE202639)): Saunders, L. M., et al., *Embryo-scale reverse genetics at single-cell resolution*, Nature, 2023, 623(7988): 782-791.

### Benchmark Methods

We compare against the following methods for temporal single-cell generation:

1. [cfDiffusion](https://github.com/SuperheroBetter/cfDiffusion): Zhang, T., et al., *cfDiffusion: diffusion-based efficient generation of high quality scRNA-seq data with classifier-free guidance*, Briefings in Bioinformatics, 2025, 26(1): bbaf071.
2. [CFGen](https://github.com/theislab/CFGen): Palma, A., et al., *Multi-Modal and Multi-Attribute Generation of Single Cells with CFGen*, ICLR, 2025.
3. [ESCFD](https://github.com/JayYang133/ESCFD): Li, S., et al., *ESCFD: Probabilistic Flow Diffusion Model for Accelerated High-Quality Single-Cell RNA-seq Data Synthesis*, KDD, 2025.
4. [scDiffusion](https://github.com/EperLuo/scDiffusion): Luo, E., et al., *scDiffusion: conditional generation of high-quality single-cell data using diffusion model*, Bioinformatics, 2024, 40(9): btae518.
5. [scIMF](https://github.com/QiJiang-QJ/scIMF): Jiang, Q., et al., *Learning collective multicellular dynamics with an interacting mean field neural SDE model*, PLoS Computational Biology, 2026, 22(1): e1013916.
6. [scNODE](https://github.com/rsinghlab/scNODE): Zhang, J., et al., *scNODE: generative model for temporal single cell transcriptomic data prediction*, Bioinformatics, 2024, 40(Suppl 2): ii146-ii154.
7. [stVCR](https://github.com/QiangweiPeng/stVCR): Peng, Q., Zhou, P., and Li, T., *stVCR: spatiotemporal dynamics of single cells*, Nature Methods, 2026, 23(3): 542-553.

We thank the authors of these methods for making their code publicly available.
