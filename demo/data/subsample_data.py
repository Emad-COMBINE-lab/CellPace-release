#!/usr/bin/env python3
"""Prepare a retinal demo with 100 genes and at most 50 cells per somite stage."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

HELD_OUT_TEST_STAGES = ("somite_12", "somite_15", "somite_18", "somite_33", "somite_34")


def retinal_subset(adata: ad.AnnData) -> ad.AnnData:
    """Select variable genes on non-test stages and retain up to 50 cells per stage."""
    stage = "author_somite_count"
    obs = pd.DataFrame(adata.obs)
    if bool(obs[stage].isna().any()):
        raise ValueError(f"Missing stage labels in {stage!r}.")
    if adata.n_vars < 100:
        raise ValueError("The retinal demo requires at least 100 genes.")
    counts = adata.layers["raw_counts"]
    if adata.n_vars > 100:
        fit_mask = (~obs[stage].astype(str).isin(HELD_OUT_TEST_STAGES)).to_numpy(dtype=bool)
        if not fit_mask.any():
            raise ValueError("Input dataset contains no non-test cells for gene selection.")
        normalized = ad.AnnData(counts[fit_mask].copy())
        sc.pp.normalize_total(normalized, target_sum=1e4)
        sc.pp.log1p(normalized)
        sc.pp.highly_variable_genes(normalized, n_top_genes=100, flavor="seurat")
        hvg_mask = pd.DataFrame(normalized.var)["highly_variable"].to_numpy(dtype=bool)
        adata = adata[:, hvg_mask]
        if adata.n_vars != 100:
            raise ValueError(f"Expected 100 variable genes, selected {adata.n_vars}.")
    positive = np.asarray(adata.layers["raw_counts"].sum(axis=1)).ravel() > 0
    adata = adata[positive]
    rank = pd.DataFrame(adata.obs).groupby(stage, observed=True).cumcount()
    return adata[rank < 50].copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Full retinal progenitor H5AD")
    parser.add_argument("destination", type=Path, help="Subsampled H5AD to create")
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("Source and destination must be different files.")
    demo = retinal_subset(ad.read_h5ad(args.source))
    demo.write_h5ad(args.destination, compression="gzip")
    print(f"Saved {demo.n_obs} cells and {demo.n_vars} genes.")
