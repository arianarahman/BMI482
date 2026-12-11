"""
SCRIPT: 00_endo_preprocessing.py
PIPELINE STAGE: Endometriosis — data loading, QC, and layer-safe preprocessing

Purpose
-------
Load a public or local endometriosis single-cell dataset, apply basic QC, and
save an AnnData object that is safe for all downstream analyses.

Critical v4 fix
---------------
This script no longer saves globally scaled expression in ``adata.X``. Instead:

    adata.layers["counts"]  = raw count matrix after QC
    adata.X                 = log-normalized expression
    adata.layers["lognorm"] = log-normalized expression
    adata.raw               = log-normalized expression snapshot

Scripts 01/02 create scaled HVG copies internally for PCA/Harmony/GenoRefine.
Scripts 03/06/07 use ``layers["lognorm"]`` for module, specificity, and
communication scoring. Script 04 uses ``layers["counts"]`` for pseudobulk.

Inputs
------
MODE = "h5ad":    ../data/raw/endo_raw.h5ad
MODE = "10x_mtx": ../data/raw/10x/ or per-sample subdirectories

Outputs
-------
../data/processed/endo_preprocessed.h5ad
../results/endo/figures/00_endo_qc.png
../results/endo/tables/00_endo_preprocessing_summary.csv
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# User-editable paths
# ---------------------------------------------------------------------
MODE = "h5ad"  # "h5ad" or "10x_mtx"
DATA_RAW_H5AD = Path("./data/raw/endo-2022_global.h5ad")
DATA_10X_DIR = Path("./data/raw/10x")

OUT_H5AD = Path("./data/processed/endo_preprocessed.h5ad")
OUT_QC_FIG = Path("./results/endo/figures/00_endo_qc.png")
OUT_SUMMARY = Path("./results/endo/tables/00_endo_preprocessing_summary.csv")

for p in [OUT_H5AD, OUT_QC_FIG, OUT_SUMMARY]:
    p.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# QC parameters
# ---------------------------------------------------------------------
MIN_GENES = 200
MAX_GENES = 6000
MIN_CELLS = 3
MAX_PCT_MT = 25.0
TARGET_SUM = 1e4


def _as_csr(x):
    return x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)


def _load_h5ad() -> sc.AnnData:
    if not DATA_RAW_H5AD.exists():
        raise FileNotFoundError(
            f"Raw h5ad not found: {DATA_RAW_H5AD}\n"
            "Download the Tan et al. GSE179640/JAX atlas or set DATA_RAW_H5AD."
        )
    print(f"Loading h5ad: {DATA_RAW_H5AD}")
    return sc.read_h5ad(DATA_RAW_H5AD)


def _load_10x() -> sc.AnnData:
    if not DATA_10X_DIR.exists():
        raise FileNotFoundError(f"10x directory not found: {DATA_10X_DIR}")

    sample_dirs = sorted([d for d in DATA_10X_DIR.iterdir() if d.is_dir()])
    if not sample_dirs:
        print(f"Loading single 10x directory: {DATA_10X_DIR}")
        adata = sc.read_10x_mtx(DATA_10X_DIR, var_names="gene_symbols", make_unique=True)
        adata.obs["sample_id"] = DATA_10X_DIR.name
        return adata

    adatas = []
    print(f"Loading {len(sample_dirs)} 10x sample directories...")
    for sd in sample_dirs:
        try:
            a = sc.read_10x_mtx(sd, var_names="gene_symbols", make_unique=True)
            a.obs["sample_id"] = sd.name
            adatas.append(a)
            print(f"  loaded {sd.name}: {a.n_obs} cells")
        except Exception as e:
            print(f"  skipped {sd.name}: {e}")
    if not adatas:
        raise RuntimeError("No 10x samples loaded successfully.")
    return sc.concat(adatas, label="sample_id", keys=[a.obs["sample_id"].iloc[0] for a in adatas])


def load_data() -> sc.AnnData:
    if MODE == "h5ad":
        return _load_h5ad()
    if MODE == "10x_mtx":
        return _load_10x()
    raise ValueError("MODE must be 'h5ad' or '10x_mtx'.")


def _plot_qc(adata: sc.AnnData) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(adata.obs["n_genes_by_counts"], bins=100)
    axes[0].axvline(MIN_GENES, color="r", linestyle="--")
    axes[0].axvline(MAX_GENES, color="r", linestyle=":")
    axes[0].set_title("Genes per cell")
    axes[0].set_xlabel("n_genes_by_counts")

    axes[1].hist(adata.obs["total_counts"], bins=100)
    axes[1].set_title("Total counts")
    axes[1].set_xlabel("total_counts")

    axes[2].hist(adata.obs["pct_counts_mt"], bins=100)
    axes[2].axvline(MAX_PCT_MT, color="r", linestyle="--")
    axes[2].set_title("Mitochondrial percent")
    axes[2].set_xlabel("pct_counts_mt")

    plt.tight_layout()
    plt.savefig(OUT_QC_FIG, dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    print("--- 00: ENDOMETRIOSIS PREPROCESSING v4 ---")
    adata = load_data()
    adata.obs_names = adata.obs_names.astype(str)
    adata.var_names = adata.var_names.astype(str)
    adata.var_names_make_unique()
    adata.X = _as_csr(adata.X)

    print(f"Loaded {adata.n_obs:,} cells × {adata.n_vars:,} genes")
    print(f"obs columns: {list(adata.obs.columns)}")

    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    _plot_qc(adata)

    n_cells_before = adata.n_obs
    n_genes_before = adata.n_vars
    print(f"Filtering: min_genes={MIN_GENES}, max_genes={MAX_GENES}, max_pct_mt={MAX_PCT_MT}, min_cells={MIN_CELLS}")
    sc.pp.filter_cells(adata, min_genes=MIN_GENES)
    sc.pp.filter_cells(adata, max_genes=MAX_GENES)
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
    adata = adata[adata.obs["pct_counts_mt"] < MAX_PCT_MT].copy()

    # Store raw counts after QC for pseudobulk.
    adata.layers["counts"] = _as_csr(adata.X.copy())

    # Store log-normalized expression in X and lognorm layer.
    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = _as_csr(adata.X.copy())
    adata.raw = adata.copy()

    # Helpful flags for downstream scripts.
    adata.uns["preprocessing_v4"] = {
        "main_X": "log-normalized expression",
        "counts_layer": "raw counts after QC",
        "lognorm_layer": "log-normalized expression",
        "scaled_full_matrix_saved": False,
        "target_sum": TARGET_SUM,
        "min_genes": MIN_GENES,
        "max_genes": MAX_GENES,
        "min_cells": MIN_CELLS,
        "max_pct_mt": MAX_PCT_MT,
    }

    adata.write_h5ad(OUT_H5AD)

    summary = {
        "input_cells": n_cells_before,
        "output_cells": adata.n_obs,
        "input_genes": n_genes_before,
        "output_genes": adata.n_vars,
        "has_counts_layer": "counts" in adata.layers,
        "has_lognorm_layer": "lognorm" in adata.layers,
        "main_X": "lognorm",
        "scaled_full_matrix_saved": False,
    }
    for col in ["cell_type", "tissue_type", "donor_id", "sample_id"]:
        if col in adata.obs.columns:
            if col == "donor_id":
                summary[f"n_{col}"] = int(adata.obs[col].nunique())
            else:
                summary[f"{col}_values"] = ";".join(map(str, adata.obs[col].astype(str).unique()[:30]))
    pd.DataFrame([summary]).to_csv(OUT_SUMMARY, index=False)

    print(f"Saved: {OUT_H5AD}")
    print(f"Layers: {list(adata.layers.keys())}; X is log-normalized, not scaled.")
    print("Next: run 01_endo_pca_pipeline.py and 02_endo_genorefine_pipeline_harmony.py")


if __name__ == "__main__":
    main()
