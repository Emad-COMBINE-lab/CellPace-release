"""Encoder loading, stage holdout checks, and per-stage library size pools."""

import hashlib
import pickle
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from scipy.sparse import issparse
from scvi.model import MULTIVI, SCVI

from cellpace.data import DataManager
from cellpace.utils.common import _get_stage_range, to_dense


def _matrix_digest(matrix: Any) -> bytes:
    if matrix is None:
        raise ValueError("Missing count matrix.")
    h = hashlib.blake2b(digest_size=16)
    if issparse(matrix):
        csr = matrix.tocsr()
        csr.sort_indices()
        for arr in (csr.indptr, csr.indices, csr.data):
            view = np.ascontiguousarray(arr)
            h.update(str(view.dtype).encode())
            h.update(view.tobytes())
    else:
        view = np.ascontiguousarray(matrix)
        h.update(str(view.dtype).encode())
        h.update(view.tobytes())
    return h.digest()


def _adata_signature(adata: Any, stage_col: str) -> tuple[Any, ...]:
    h = hashlib.blake2b(digest_size=16)
    for seq in (adata.obs_names, adata.var_names, adata.obs[stage_col].tolist()):
        h.update("\0".join(map(str, seq)).encode())
    return (adata.n_obs, adata.n_vars, h.digest(), _matrix_digest(adata.X))


def _model_digest(model_path: Path) -> bytes:
    pt = model_path / "model.pt"
    if not pt.is_file():
        raise ValueError(f"Missing VAE weights at {pt}.")
    return hashlib.blake2b(pt.read_bytes(), digest_size=16).digest()


def _data_signature(data_manager: DataManager) -> tuple[Any, ...]:
    stage_col = str(data_manager.data_cfg.columns.stage_real)
    sig: list[Any] = [
        data_manager.vae_type,
        _adata_signature(data_manager.train_adata, stage_col),
        _adata_signature(data_manager.test_adata, stage_col),
    ]
    if data_manager.vae_type == "multivi":
        if data_manager.train_mdata is None or data_manager.test_mdata is None:
            raise ValueError("MultiVI requires paired MuData splits.")
        sig.extend(
            [
                _adata_signature(data_manager.train_mdata.mod["atac"], stage_col),
                _adata_signature(data_manager.test_mdata.mod["atac"], stage_col),
            ]
        )
    return tuple(sig)


class VAEUtils:
    @staticmethod
    def load_metadata(model_path: Path) -> dict[str, Any]:
        """Read saved stage range, VAE identity, and library size pools."""
        with (model_path / "metadata.pkl").open("rb") as f:
            metadata = pickle.load(f)
        vae_id = metadata.get("vae_id") if isinstance(metadata, dict) else None
        if not isinstance(vae_id, str) or not vae_id:
            raise ValueError(f"Invalid or incomplete VAE metadata in {model_path}.")
        if (
            "model_digest" in metadata or (model_path / "model.pt").is_file()
        ) and metadata.get("model_digest") != _model_digest(model_path):
            raise ValueError(f"VAE weights in {model_path} do not match metadata.pkl.")
        for key in ("stage_to_lib_sizes", "stage_to_rna_lib_sizes", "stage_to_atac_lib_sizes"):
            if key in metadata:
                pools = metadata[key]
                if not isinstance(pools, dict) or not pools:
                    raise ValueError(f"Invalid {key} in {model_path}.")
                for stage, pool in pools.items():
                    if (
                        not isinstance(pool, torch.Tensor)
                        or pool.numel() == 0
                        or not bool(torch.isfinite(pool).all())
                    ):
                        raise ValueError(
                            f"Non-finite or empty library sizes for stage {stage!r} in "
                            f"{model_path}."
                        )
        return metadata

    @staticmethod
    def validate_stage_split(
        model_path: Path, data_manager: DataManager, config: DictConfig | None = None
    ) -> dict[str, Any]:
        """Ensure a saved encoder matches the configured stage holdout, data, and architecture."""
        metadata = VAEUtils.load_metadata(model_path)
        stage_col = str(data_manager.data_cfg.columns.stage_real)
        for split, adata in (
            ("train", data_manager.train_adata),
            ("test", data_manager.test_adata),
        ):
            if set(metadata[split]) != set(adata.obs[stage_col].unique()):
                raise ValueError(
                    f"The VAE at {model_path} was trained with a different stage split. "
                    "Use a separate experiment.output_root for the new split."
                )
        if "data_signature" in metadata and metadata["data_signature"] != _data_signature(
            data_manager
        ):
            raise ValueError(
                f"The input data differs from the fitted VAE at {model_path}. "
                "Use a separate experiment.output_root."
            )
        if config is not None and "architecture" in metadata:
            expected_arch = OmegaConf.to_container(
                config[data_manager.vae_type].architecture, resolve=True
            )
            if metadata["architecture"] != expected_arch:
                raise ValueError(
                    f"The VAE architecture in config differs from the fitted model at {model_path}."
                )
        return metadata

    @staticmethod
    def load_model(
        config: DictConfig, data_manager: DataManager
    ) -> tuple[SCVI | MULTIVI, dict[str, Any]]:
        """Load a fitted scVI or MultiVI encoder onto the training split."""
        path = Path(config.experiment.vae_dir)
        metadata = VAEUtils.validate_stage_split(path, data_manager, config=config)
        if data_manager.vae_type == "multivi":
            if data_manager.train_mdata is None:
                raise ValueError("MultiVI requires paired MuData splits.")
            return MULTIVI.load(str(path), adata=data_manager.train_mdata), metadata
        return SCVI.load(str(path), adata=data_manager.train_adata), metadata

    @staticmethod
    @torch.no_grad()
    def save_metadata_with_per_stage_libs(
        model: SCVI | MULTIVI,
        data_manager: DataManager,
        output_dir: Path,
        config: DictConfig | None = None,
    ) -> None:
        """Infer separate library size pools for each training and test stage."""
        stage_col = str(data_manager.data_cfg.columns.stage_real)
        module: Any = model.module
        device = next(module.parameters()).device
        multiome = isinstance(model, MULTIVI)
        rna_pools: dict[Any, torch.Tensor] = {}
        atac_pools: dict[Any, torch.Tensor] = {}
        metadata: dict[str, Any] = {
            "vae_id": uuid.uuid4().hex,
            "model_digest": _model_digest(output_dir),
            "data_signature": _data_signature(data_manager),
        }
        if config is not None:
            metadata["architecture"] = OmegaConf.to_container(
                config[data_manager.vae_type].architecture, resolve=True
            )
        for split, adata in (
            ("train", data_manager.train_adata),
            ("test", data_manager.test_adata),
        ):
            stages = sorted(adata.obs[stage_col].unique())
            metadata[split] = stages
            mdata = data_manager.train_mdata if split == "train" else data_manager.test_mdata
            x_rna = adata.X
            if x_rna is None:
                raise ValueError("Missing RNA count matrix.")
            for stage in stages:
                indices = np.flatnonzero(adata.obs[stage_col] == stage)
                rna_libs, atac_libs = [], []
                for start in range(0, len(indices), 512):
                    rows = indices[start : start + 512]
                    batch = torch.zeros(len(rows), dtype=torch.long, device=device)
                    rna = torch.as_tensor(
                        to_dense(x_rna[rows]), dtype=torch.float32, device=device
                    )
                    if multiome:
                        if mdata is None or mdata.mod["atac"].X is None:
                            raise ValueError("Missing ATAC count matrix.")
                        atac = torch.as_tensor(
                            to_dense(mdata.mod["atac"].X[rows]), dtype=torch.float32, device=device
                        )
                        outputs = module.inference(
                            torch.cat([rna, atac], dim=1),
                            torch.zeros(len(rows), 1, device=device),
                            batch,
                            cont_covs=None,
                            cat_covs=None,
                            size_factor=None,
                            label=batch[:, None],
                            cell_idx=torch.as_tensor(rows, device=device),
                        )
                        rna_libs.append(outputs["libsize_expr"].cpu())
                        atac_libs.append(outputs["libsize_acc"].cpu())
                    else:
                        outputs = module.inference(rna, batch, n_samples=1)
                        rna_libs.append(outputs["library"].cpu())
                rna_pool = torch.cat(rna_libs).reshape(-1)
                rna_pool = rna_pool[torch.isfinite(rna_pool)]
                if rna_pool.numel() == 0:
                    raise ValueError(f"Stage {stage!r} has no finite RNA library sizes.")
                rna_pools[stage] = rna_pool
                if multiome:
                    atac_pool = torch.cat(atac_libs).reshape(-1)
                    atac_pool = atac_pool[torch.isfinite(atac_pool)]
                    if atac_pool.numel() == 0:
                        raise ValueError(f"Stage {stage!r} has no finite ATAC library sizes.")
                    atac_pools[stage] = atac_pool

        metadata["stage_min"], metadata["stage_max"] = _get_stage_range(metadata["train"])
        if multiome:
            metadata["stage_to_rna_lib_sizes"] = rna_pools
            metadata["stage_to_atac_lib_sizes"] = atac_pools
        else:
            metadata["stage_to_lib_sizes"] = rna_pools
        tmp_path = output_dir / "metadata.pkl.tmp"
        with tmp_path.open("wb") as f:
            pickle.dump(metadata, f)
        tmp_path.replace(output_dir / "metadata.pkl")
