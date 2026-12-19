"""Connect prepared stage splits to the encoder and diffusion dataset."""

from pathlib import Path

import anndata as ad
import mudata as md
import scvi
from omegaconf import DictConfig

from ..utils.common import _get_stage_range
from .dif import DiFPregenDataset
from .vae import load_multiome_splits, load_rna_splits

md.set_options(pull_on_update=False)


class DataManager:
    """Expose RNA observations in the same order as the encoder input."""

    train_adata: ad.AnnData
    test_adata: ad.AnnData
    train_mdata: md.MuData | None
    test_mdata: md.MuData | None

    def __init__(self, data_cfg: DictConfig, seed: int, vae_type: str) -> None:
        self.data_cfg = data_cfg
        self.seed = seed
        scvi.settings.seed = seed
        self.vae_type = vae_type
        if vae_type == "multivi":
            train_mdata, test_mdata = load_multiome_splits(data_cfg)
            self.train_mdata, self.test_mdata = train_mdata, test_mdata
            train_rna, test_rna = train_mdata.mod["rna"], test_mdata.mod["rna"]
            assert isinstance(train_rna, ad.AnnData)
            assert isinstance(test_rna, ad.AnnData)
            self.train_adata, self.test_adata = train_rna, test_rna
            for split in (train_mdata, test_mdata):
                if split.n_obs:
                    scvi.model.MULTIVI.setup_mudata(
                        split, modalities={"rna_layer": "rna", "atac_layer": "atac"}
                    )
        elif vae_type == "scvi":
            self.train_mdata = self.test_mdata = None
            self.train_adata, self.test_adata = load_rna_splits(data_cfg)
            scvi.model.SCVI.setup_anndata(self.train_adata)
        else:
            raise ValueError(f"Unknown VAE type {vae_type!r}.")

        self.train_adata.obs["data_split"] = "train"
        self.test_adata.obs["data_split"] = "test"

    def create_dif_dataset(self) -> DiFPregenDataset:
        """Build training sequences from encoded cells."""
        if "X_latent" not in self.train_adata.obsm:
            raise ValueError("DiF requires encoder output in obsm['X_latent'].")
        stage_col = str(self.data_cfg.columns.stage_real)
        stage_min, stage_max = _get_stage_range(self.train_adata.obs[stage_col].unique())
        seq = self.data_cfg.sequences
        return DiFPregenDataset(
            adata=self.train_adata,
            seq_len=seq.length,
            n_sequences=seq.n_sequences,
            min_cells_threshold=seq.min_cells_per_stage,
            stage_col=stage_col,
            stage_min=stage_min,
            stage_max=stage_max,
            cache_dir=Path(self.data_cfg.paths.dif_seq_cache),
            regenerate=seq.force_regenerate,
            seed=self.seed,
        )
