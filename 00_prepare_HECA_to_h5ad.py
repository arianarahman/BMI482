#!/usr/bin/env python
# 00_prepare_HECA_to_h5ad.py
#
# Convert HECA/HCA downloaded 10x-style folders into one AnnData h5ad
# for external cross-validation of the endometriosis neuroimmune niche.
#
# Expected:
#   ./data/HECA/<uuid_folder>/*_barcodes.tsv.gz
#   ./data/HECA/<uuid_folder>/*_features.tsv.gz
#   ./data/HECA/<uuid_folder>/*_matrix.mtx.gz
#
# Outputs:
#   ./data/processed/HECA_external_validation_raw.h5ad
#   ./data/processed/HECA_external_validation_preprocessed.h5ad

from __future__ import annotations

from pathlib import Path
import re
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
import scanpy as sc

warnings.filterwarnings("ignore")

RAW_ROOT = Path("./data/HECA")
OUT_DIR = Path("./data/processed")
OUT_RAW = OUT_DIR / "HECA_external_validation_raw.h5ad"
OUT_PREPROCESSED = OUT_DIR / "HECA_external_validation_preprocessed.h5ad"
OUT_SAMPLE_TABLE = OUT_DIR / "HECA_sample_file_table.csv"
OUT_SKIPPED_TABLE = OUT_DIR / "HECA_skipped_folders.csv"

MIN_GENES_PER_CELL = 200
MIN_CELLS_PER_GENE = 3
MAX_MT_PERCENT = 25.0
TARGET_SUM = 1e4

# Use None for all cells. If memory is a problem, set to 100000.
MAX_CELLS_TOTAL = None
RANDOM_SEED = 42


def _file_size_ok(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _find_matrix_sets(root: Path):
    if not root.exists():
        raise FileNotFoundError(f"RAW_ROOT does not exist: {root.resolve()}")

    matrix_sets = []
    skipped = []

    for folder in sorted([p for p in root.iterdir() if p.is_dir()]):
        barcodes = sorted(folder.glob("*barcodes.tsv.gz"))
        features = sorted(folder.glob("*features.tsv.gz"))
        matrices = sorted(folder.glob("*matrix.mtx.gz"))

        if not barcodes and not features and not matrices:
            skipped.append({"folder": str(folder), "reason": "no_10x_files_found"})
            continue

        if len(barcodes) != 1 or len(features) != 1 or len(matrices) != 1:
            skipped.append({
                "folder": str(folder),
                "reason": f"expected_one_each_found_barcodes={len(barcodes)}_features={len(features)}_matrices={len(matrices)}",
            })
            continue

        b, f, m = barcodes[0], features[0], matrices[0]
        if not (_file_size_ok(b) and _file_size_ok(f) and _file_size_ok(m)):
            skipped.append({
                "folder": str(folder),
                "reason": "empty_or_missing_file",
            })
            continue

        sample_id = re.sub(r"_(barcodes|features|matrix)\.(tsv|mtx)\.gz$", "", b.name)
        matrix_sets.append({
            "uuid_folder": folder.name,
            "sample_id": sample_id,
            "barcodes": str(b),
            "features": str(f),
            "matrix": str(m),
        })

    return matrix_sets, skipped


def _read_one_matrix_set(row: dict) -> sc.AnnData:
    sample_id = row["sample_id"]
    uuid_folder = row["uuid_folder"]
    print(f"Reading {sample_id} from {uuid_folder}")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shutil.copy2(row["barcodes"], td / "barcodes.tsv.gz")
        shutil.copy2(row["features"], td / "features.tsv.gz")
        shutil.copy2(row["matrix"], td / "matrix.mtx.gz")
        ad = sc.read_10x_mtx(td, var_names="gene_symbols", make_unique=True, cache=False)

    ad.var_names = ad.var_names.astype(str)
    ad.var_names_make_unique()
    ad.obs_names = ad.obs_names.astype(str)
    ad.obs_names = [f"{sample_id}_{bc}" for bc in ad.obs_names]

    ad.obs["sample_id"] = sample_id
    ad.obs["uuid_folder"] = uuid_folder
    ad.obs["source_dataset"] = "HECA"
    ad.obs["sample_prefix"] = sample_id.split("_")[0] if "_" in sample_id else sample_id
    ad.obs["heca_file_prefix"] = sample_id
    return ad


def _maybe_subsample(adata: sc.AnnData) -> sc.AnnData:
    if MAX_CELLS_TOTAL is None or adata.n_obs <= MAX_CELLS_TOTAL:
        return adata
    print(f"Subsampling from {adata.n_obs:,} to {MAX_CELLS_TOTAL:,} cells.")
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.choice(np.arange(adata.n_obs), size=MAX_CELLS_TOTAL, replace=False)
    return adata[idx].copy()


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
        try:
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=2000,
                flavor="cell_ranger",
                batch_key="sample_id",
            )
        except Exception as e2:
            print(f"cell_ranger HVG also skipped: {e2}")

    try:
        sc.tl.pca(adata, use_highly_variable=True)
        sc.pp.neighbors(adata, n_neighbors=15, n_pcs=40)
        sc.tl.umap(adata)
        sc.tl.leiden(adata, key_added="leiden_heca", resolution=0.8)
    except Exception as e:
        print(f"UMAP/Leiden skipped: {e}")

    return adata


def main() -> None:
    print("--- Prepare HECA external validation h5ad ---")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    matrix_sets, skipped = _find_matrix_sets(RAW_ROOT)
    pd.DataFrame(matrix_sets).to_csv(OUT_SAMPLE_TABLE, index=False)
    pd.DataFrame(skipped).to_csv(OUT_SKIPPED_TABLE, index=False)

    print(f"Found {len(matrix_sets)} readable 10x matrix sets.")
    print(f"Skipped {len(skipped)} folders.")
    print(f"Saved sample table: {OUT_SAMPLE_TABLE}")
    print(f"Saved skipped table: {OUT_SKIPPED_TABLE}")

    if not matrix_sets:
        raise ValueError("No readable HECA matrix sets found. Check downloads.")

    adatas = []
    keys = []
    failed = []

    for row in matrix_sets:
        try:
            ad = _read_one_matrix_set(row)
            if ad.n_obs == 0 or ad.n_vars == 0:
                failed.append({**row, "reason": "empty_AnnData_after_read"})
                continue
            adatas.append(ad)
            keys.append(row["sample_id"])
        except Exception as e:
            print(f"WARNING: failed to read {row['sample_id']}: {e}")
            failed.append({**row, "reason": str(e)})

    if failed:
        failed_path = OUT_DIR / "HECA_failed_reads.csv"
        pd.DataFrame(failed).to_csv(failed_path, index=False)
        print(f"Saved failed reads: {failed_path}")

    if not adatas:
        raise ValueError("No samples could be read.")

    print("Concatenating HECA samples...")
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

    adata = _maybe_subsample(adata)

    adata.write_h5ad(OUT_RAW)
    print(f"Saved raw combined h5ad: {OUT_RAW}")

    adata_pp = _qc_and_normalize(adata)
    adata_pp.write_h5ad(OUT_PREPROCESSED)
    print(f"Saved preprocessed h5ad: {OUT_PREPROCESSED}")
    print("--- DONE ---")


if __name__ == "__main__":
    main()
