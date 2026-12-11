#!/usr/bin/env python
# 00_prepare_GSE213216_to_h5ad.py
#
# Convert downloaded/untarred GSE213216_RAW sample folders into one AnnData h5ad.
#
# Expected folder example:
#   ./data/GSE213216_RAW/GSM6574547_sample43/sample43/outs/filtered_feature_bc_matrix.h5
#
# Outputs:
#   ./data/processed/GSE213216_external_validation_raw.h5ad
#   ./data/processed/GSE213216_external_validation_preprocessed.h5ad

from __future__ import annotations

from pathlib import Path
import re
import warnings

import pandas as pd
import scanpy as sc

warnings.filterwarnings("ignore")

RAW_ROOT = Path("./data/GSE213216_RAW")
OUT_DIR = Path("./data/processed")
OUT_RAW = OUT_DIR / "GSE213216_external_validation_raw.h5ad"
OUT_PREPROCESSED = OUT_DIR / "GSE213216_external_validation_preprocessed.h5ad"
OUT_SAMPLE_TABLE = OUT_DIR / "GSE213216_sample_file_table.csv"

MIN_GENES_PER_CELL = 200
MIN_CELLS_PER_GENE = 3
MAX_MT_PERCENT = 25.0
TARGET_SUM = 1e4


def _sample_id_from_path(path: Path) -> str:
    parts = list(path.parts)
    gsm = next((p for p in parts if str(p).startswith("GSM")), "")
    return gsm if gsm else path.parents[2].name


def _sample_number(sample_id: str) -> str:
    m = re.search(r"sample[_-]?(\d+)", sample_id, flags=re.IGNORECASE)
    return m.group(1) if m else ""


def _find_filtered_h5(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"RAW_ROOT does not exist: {root.resolve()}")
    files = sorted(root.rglob("filtered_feature_bc_matrix.h5"))
    if not files:
        raise FileNotFoundError(
            f"No filtered_feature_bc_matrix.h5 files found under: {root.resolve()}\n"
            "Check RAW_ROOT and extraction folder."
        )
    return files


def _read_one_h5(path: Path) -> sc.AnnData:
    sample_id = _sample_id_from_path(path)
    sample_num = _sample_number(sample_id)

    print(f"Reading {sample_id}: {path}")
    ad = sc.read_10x_h5(path)
    ad.var_names = ad.var_names.astype(str)
    ad.var_names_make_unique()
    ad.obs_names = ad.obs_names.astype(str)
    ad.obs_names = [f"{sample_id}_{bc}" for bc in ad.obs_names]

    ad.obs["sample_id"] = sample_id
    ad.obs["sample_number"] = sample_num
    ad.obs["geo_accession"] = sample_id.split("_")[0] if "_" in sample_id else sample_id
    ad.obs["source_dataset"] = "GSE213216"
    return ad


def _qc_and_normalize(adata: sc.AnnData) -> sc.AnnData:
    print("QC and normalization...")
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)

    n0 = adata.n_obs
    adata = adata[adata.obs["n_genes_by_counts"] >= MIN_GENES_PER_CELL].copy()
    adata = adata[adata.obs["pct_counts_mt"] <= MAX_MT_PERCENT].copy()
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS_PER_GENE)
    print(f"Cells after QC: {adata.n_obs:,}/{n0:,}; genes: {adata.n_vars:,}")

    adata.layers["counts"] = adata.X.copy()

    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()

    try:
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=2000,
            flavor="seurat_v3",
            layer="counts",
            batch_key="sample_id",
        )
    except Exception as e:
        print(f"seurat_v3 HVG skipped/fallback due to: {e}")
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=2000,
            flavor="cell_ranger",
            batch_key="sample_id",
        )

    try:
        sc.tl.pca(adata, use_highly_variable=True)
        sc.pp.neighbors(adata, n_neighbors=15, n_pcs=40)
        sc.tl.umap(adata)
        sc.tl.leiden(adata, key_added="leiden_gse213216", resolution=0.8)
    except Exception as e:
        print(f"UMAP/Leiden skipped: {e}")

    return adata


def main() -> None:
    print("--- Prepare GSE213216 external validation h5ad ---")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = _find_filtered_h5(RAW_ROOT)
    print(f"Found {len(files)} filtered h5 files.")

    table = pd.DataFrame({
        "sample_id": [_sample_id_from_path(p) for p in files],
        "sample_number": [_sample_number(_sample_id_from_path(p)) for p in files],
        "filtered_h5_path": [str(p) for p in files],
    })
    table.to_csv(OUT_SAMPLE_TABLE, index=False)
    print(f"Saved sample file table: {OUT_SAMPLE_TABLE}")

    adatas = []
    keys = []
    for p in files:
        try:
            ad = _read_one_h5(p)
            adatas.append(ad)
            keys.append(ad.obs["sample_id"].iloc[0])
        except Exception as e:
            print(f"WARNING: failed to read {p}: {e}")

    if not adatas:
        raise ValueError("No samples could be read.")

    print("Concatenating samples...")
    adata = sc.concat(
        adatas,
        join="outer",
        merge="same",
        label="batch_sample_id",
        keys=keys,
        index_unique=None,
    )
    adata.var_names_make_unique()

    print(f"Combined raw object: {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    adata.write_h5ad(OUT_RAW)
    print(f"Saved raw combined h5ad: {OUT_RAW}")

    adata_pp = _qc_and_normalize(adata)
    adata_pp.write_h5ad(OUT_PREPROCESSED)
    print(f"Saved preprocessed h5ad: {OUT_PREPROCESSED}")
    print("--- DONE ---")


if __name__ == "__main__":
    main()
