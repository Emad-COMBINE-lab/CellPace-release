"""Prepare stage holdouts for scVI and MultiVI."""

import pickle
from pathlib import Path
from typing import Any

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import scanpy as sc
from omegaconf import DictConfig, OmegaConf
from scipy.sparse import issparse

from ..utils.config import DataConfig, RNADataConfig
from ..utils.logging import log_print


def _check_counts(matrix: Any, name: str) -> None:
    vals = np.asarray(matrix.data if issparse(matrix) else matrix)
    if vals.size and (
        not np.all(np.isfinite(vals))
        or bool(np.any(vals < 0))
        or not np.array_equal(vals, np.floor(vals))
    ):
        raise ValueError(f"Expected non-negative integer counts in {name!r}.")


def validate_mudata_time_labels(mdata: md.MuData, time_key: str) -> None:
    """Check cell identity and row order before applying a shared stage mask."""
    if set(mdata.mod) != {"rna", "atac"}:
        raise ValueError("MultiVI requires paired 'rna' and 'atac' modalities.")
    for name, data in mdata.mod.items():
        if not data.obs_names.is_unique or not data.obs_names.equals(mdata.obs_names):
            raise ValueError(
                f"{name} cell identifiers must be unique and in MuData observation order."
            )
        if not data.var_names.is_unique:
            raise ValueError(f"Duplicate {name} feature identifiers.")
        if time_key not in data.obs:
            raise ValueError(f"Missing stage column {time_key!r} in {name}.")
        if data.X is None:
            raise ValueError(f"Missing count matrix in {name!r}.")
        _check_counts(data.X, name)
    if not np.array_equal(mdata.mod["rna"].obs[time_key], mdata.mod["atac"].obs[time_key]):
        raise ValueError("RNA and ATAC have different stage labels for the same cells.")


def _select_genes(adata: ad.AnnData, train_indices: np.ndarray, cfg: DictConfig) -> ad.AnnData:
    """Select HVGs on log-normalized training cells before adding validation cells."""
    if cfg.vae_use_layer not in adata.layers:
        raise ValueError(f"Missing count layer {cfg.vae_use_layer!r}.")
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Expected unique cell and gene identifiers.")
    if cfg.n_genes > adata.n_vars:
        raise ValueError(f"Requested {cfg.n_genes} genes but found {adata.n_vars}.")
    special = list(cfg.special_genes_to_include)
    if missing := set(special) - set(adata.var_names):
        raise ValueError(f"Unknown special genes: {sorted(missing)}.")
    if len(special) != len(set(special)):
        raise ValueError("Duplicate genes in special_genes_to_include.")

    if cfg.n_genes == adata.n_vars:
        selected = adata
    else:
        train = adata[train_indices].copy()
        sc.pp.highly_variable_genes(train, n_top_genes=cfg.n_genes, flavor="seurat")
        hvg_mask = pd.DataFrame(train.var)["highly_variable"].to_numpy(dtype=bool)
        genes = train.var_names[hvg_mask].tolist()
        genes.extend(g for g in special if g not in genes)
        selected = adata[:, genes]
    raw_counts = selected.layers[cfg.vae_use_layer]
    _check_counts(raw_counts, str(cfg.vae_use_layer))
    return ad.AnnData(
        X=raw_counts.copy(),
        obs=pd.DataFrame(selected.obs).copy(),
        var=pd.DataFrame(selected.var).copy(),
    )


def _split_indices(
    labels: pd.Series, splits: dict[str, list[Any]], stage_col: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if bool(labels.isna().any()):
        raise ValueError(f"Missing stage labels in {stage_col!r}.")
    requested = {s for group in splits.values() for s in group}
    if missing := requested - set(labels):
        raise ValueError(f"Unknown stages in {stage_col!r}: {sorted(missing, key=str)}.")
    train_idx = np.flatnonzero(labels.isin(splits["train"]))
    val_idx = np.flatnonzero(labels.isin(splits["val_interp"] + splits["val_extrap"]))
    test_idx = np.flatnonzero(labels.isin(splits["test_interp"] + splits["test_extrap"]))
    return train_idx, val_idx, test_idx


def _splits_dict(cfg: DictConfig) -> dict[str, list[Any]]:
    raw = OmegaConf.to_container(cfg.split.stage_holdout, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError("Expected stage_holdout mapping.")
    return {str(k): list(v) for k, v in raw.items()}


def load_rna_splits(cfg: DictConfig) -> tuple[ad.AnnData, ad.AnnData]:
    """Return the RNA fitting set (train then validation) and held-out test set."""
    RNADataConfig.model_validate(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    path = Path(cfg.paths.input)
    if path.suffix != ".h5ad":
        raise ValueError(f"scvi requires .h5ad input, got {path}.")

    splits = _splits_dict(cfg)
    stage_col = str(cfg.columns.stage_real)
    cache = Path(cfg.paths.preprocess_cache)
    train_file, test_file = cache / "train.h5ad", cache / "test.h5ad"
    metadata_file = cache / "metadata.pkl"
    stat = path.stat()
    params = {
        "data_path": str(path.resolve()),
        "input_stat": (stat.st_size, stat.st_mtime_ns),
        "stage_col": stage_col,
        "stage_splits": splits,
        "n_genes": int(cfg.n_genes),
        "layer": str(cfg.vae_use_layer),
        "special_genes": list(cfg.special_genes_to_include),
    }

    if metadata_file.is_file() and train_file.is_file() and test_file.is_file():
        with metadata_file.open("rb") as f:
            if pickle.load(f) == params:
                log_print(f"Reading prepared splits from {cache}")
                return ad.read_h5ad(train_file), ad.read_h5ad(test_file)

    log_print(f"Preparing stage splits from {path}")
    data = ad.read_h5ad(path)
    labels = pd.Series(data.obs[stage_col])
    train_idx, val_idx, test_idx = _split_indices(labels, splits, stage_col)
    data = _select_genes(data, train_idx, cfg)
    train = data[np.concatenate((train_idx, val_idx))].copy()
    test = data[test_idx].copy()
    test.obs["task"] = np.where(
        pd.Series(test.obs[stage_col]).isin(splits["test_extrap"]), "extrap", "interp"
    )
    cache.mkdir(parents=True, exist_ok=True)
    train.write_h5ad(train_file)
    test.write_h5ad(test_file)
    with metadata_file.open("wb") as f:
        pickle.dump(params, f)
    return train, test


def load_multiome_splits(cfg: DictConfig) -> tuple[md.MuData, md.MuData]:
    """Return the paired RNA+ATAC fitting set and held-out test set."""
    DataConfig.model_validate(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    path = Path(cfg.paths.input)
    if path.suffix != ".h5mu":
        raise ValueError(f"multivi requires .h5mu input, got {path}.")

    splits = _splits_dict(cfg)
    stage_col = str(cfg.columns.stage_real)
    cache = Path(cfg.paths.preprocess_cache)
    train_file, test_file = cache / "train.h5mu", cache / "test.h5mu"
    metadata_file = cache / "metadata.pkl"
    stat = path.stat()
    params = {
        "data_path": str(path.resolve()),
        "input_stat": (stat.st_size, stat.st_mtime_ns),
        "stage_col": stage_col,
        "stage_splits": splits,
    }

    if metadata_file.is_file() and train_file.is_file() and test_file.is_file():
        with metadata_file.open("rb") as f:
            if pickle.load(f) == params:
                log_print(f"Reading prepared splits from {cache}")
                cached_train = md.read_h5mu(train_file)
                cached_test = md.read_h5mu(test_file)
                assert isinstance(cached_train, md.MuData)
                assert isinstance(cached_test, md.MuData)
                return cached_train, cached_test

    log_print(f"Preparing stage splits from {path}")
    data = md.read_h5mu(path)
    assert isinstance(data, md.MuData)
    validate_mudata_time_labels(data, stage_col)
    labels = pd.Series(data.mod["rna"].obs[stage_col])
    train_idx, val_idx, test_idx = _split_indices(labels, splits, stage_col)
    train = data[np.concatenate((train_idx, val_idx))].copy()
    test = data[test_idx].copy()
    assert isinstance(train, md.MuData)
    assert isinstance(test, md.MuData)
    test.mod["rna"].obs["task"] = np.where(
        pd.Series(test.mod["rna"].obs[stage_col]).isin(splits["test_extrap"]), "extrap", "interp"
    )
    cache.mkdir(parents=True, exist_ok=True)
    train.write(str(train_file))
    test.write(str(test_file))
    with metadata_file.open("wb") as f:
        pickle.dump(params, f)
    return train, test
