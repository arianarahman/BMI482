#!/usr/bin/env python
# 02_a_endo_export_harmony_genorefine_outputs.py
#
# Purpose:
# Generate downstream-ready Harmony+GenoRefine files for Script 03.
# This script assumes the Harmony+GenoRefine embedding already exists:
#   ./results/endo/tables/02_endo_harmony_genorefine_embedding.csv
#
# Outputs:
#   ./results/endo/tables/02_endo_genorefine_labels_harmony.csv
#   ./results/endo/tables/02_endo_genorefine_markers_harmony.csv
#   ./results/endo/tables/02_endo_genorefine_plotting_table_harmony.csv
#   ./results/endo/tables/02_endo_genorefine_umap_harmony.csv
#   ./results/endo/tables/02_endo_harmony_genorefine_metadata.csv

from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import scanpy as sc

warnings.filterwarnings("ignore")

DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")
EMBED_PATH = Path("./results/endo/tables/02_endo_harmony_genorefine_embedding.csv")

OUT_LABELS = Path("./results/endo/tables/02_endo_genorefine_labels_harmony.csv")
OUT_MARKERS = Path("./results/endo/tables/02_endo_genorefine_markers_harmony.csv")
OUT_PLOT = Path("./results/endo/tables/02_endo_genorefine_plotting_table_harmony.csv")
OUT_UMAP = Path("./results/endo/tables/02_endo_genorefine_umap_harmony.csv")
OUT_META = Path("./results/endo/tables/02_endo_harmony_genorefine_metadata.csv")

FIG_UMAP_CLUSTER = Path("./results/endo/figures/02_endo_harmony_genorefine_umap_clusters.png")

for p in [OUT_LABELS, OUT_MARKERS, OUT_PLOT, OUT_UMAP, OUT_META, FIG_UMAP_CLUSTER]:
    p.parent.mkdir(parents=True, exist_ok=True)

EMBED_KEY = "X_harmony_genorefine"
LABEL_COL = "leiden_geno"

# Match Script 03 convention as much as possible.
ANN_COL_CANDIDATES = [
    "celltype", "cell_type", "CellType", "cell_type_fine", "annotation", "annot",
    "label", "cell_ontology_class", "Cell_Type", "author_annotation",
    "major_cell_type", "cell_type_major", "subtype",
]
BATCH_COL_CANDIDATES = [
    "batch", "study", "dataset", "sample", "sample_id", "orig.ident", "tech",
    "platform", "donor_id", "PID",
]
TISSUE_COL_CANDIDATES = [
    "sample_type_rename", "tissue_type", "tissue", "lesion_type",
    "sample_type", "condition", "group",
]

N_NEIGHBORS = 15
N_PCS = None
LEIDEN_RESOLUTION = 1.0
N_TOP_MARKERS = 100


def _find_col(adata: sc.AnnData, candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in adata.obs.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for c in adata.obs.columns:
        for cand in candidates:
            if cand.lower() in c.lower():
                return c
    return None


def _read_embedding(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing Harmony+GenoRefine embedding: {path}")

    emb = pd.read_csv(path, index_col=0)
    emb.index = emb.index.astype(str)
    emb = emb.apply(pd.to_numeric, errors="coerce")

    if emb.empty:
        raise ValueError(f"Embedding file is empty: {path}")
    if emb.isna().any().any():
        bad = int(emb.isna().sum().sum())
        raise ValueError(f"Embedding contains {bad} NaN/non-numeric values: {path}")

    return emb


def _copy_with_lognorm_X(adata: sc.AnnData) -> sc.AnnData:
    out = adata.copy()
    layer_used = "X"
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
        layer_used = "layers['lognorm']"
    elif out.raw is not None:
        raw = out.raw.to_adata()
        raw.obs = out.obs.copy()
        out = raw
        layer_used = "raw.to_adata()"
    else:
        print("   ! WARNING: using adata.X for marker DE; lognorm layer/raw not found.")
    out.uns["script02a_marker_expression_layer_used"] = layer_used
    return out


def _gene_col(df: pd.DataFrame) -> str | None:
    for c in ["names", "gene", "Gene", "symbol", "Symbol", "GENE"]:
        if c in df.columns:
            return c
    return None


def main() -> None:
    print("--- 02_a: EXPORT HARMONY+GENOREFINE DOWNSTREAM FILES ---")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data file: {DATA_PATH}")

    adata0 = sc.read_h5ad(DATA_PATH)
    adata0.obs_names = adata0.obs_names.astype(str)
    adata0.var_names = adata0.var_names.astype(str)
    adata0.var_names_make_unique()

    emb = _read_embedding(EMBED_PATH)

    common = adata0.obs_names.intersection(emb.index)
    if len(common) == 0:
        raise ValueError("No overlapping cells between AnnData and Harmony+GenoRefine embedding.")

    if len(common) < adata0.n_obs:
        print(f"   ! Using {len(common):,}/{adata0.n_obs:,} cells with matching embedding rows.")

    adata = adata0[common].copy()
    emb = emb.loc[adata.obs_names]
    adata.obsm[EMBED_KEY] = emb.to_numpy(dtype=float)

    print(f"Loaded embedding: {emb.shape[0]:,} cells × {emb.shape[1]:,} dims")

    sc.pp.neighbors(
        adata,
        n_neighbors=N_NEIGHBORS,
        n_pcs=N_PCS,
        use_rep=EMBED_KEY,
        key_added="neighbors_harmony_genorefine",
    )

    sc.tl.leiden(
        adata,
        resolution=LEIDEN_RESOLUTION,
        key_added=LABEL_COL,
        neighbors_key="neighbors_harmony_genorefine",
    )

    sc.tl.umap(
        adata,
        neighbors_key="neighbors_harmony_genorefine",
        min_dist=0.35,
        spread=1.0,
    )

    n_clusters = int(adata.obs[LABEL_COL].nunique())
    print(f"Leiden clusters: {n_clusters}")

    # Labels output expected by Script 03.
    labels = pd.DataFrame(index=adata.obs_names)
    labels[LABEL_COL] = adata.obs[LABEL_COL].astype(str).values
    labels["leiden_harmony_genodr"] = labels[LABEL_COL].values
    labels.to_csv(OUT_LABELS)

    # UMAP / plotting table output expected by Script 03.
    umap = pd.DataFrame(
        adata.obsm["X_umap"],
        index=adata.obs_names,
        columns=["UMAP1", "UMAP2"],
    )
    umap[LABEL_COL] = adata.obs[LABEL_COL].astype(str).values

    ann_col = _find_col(adata, ANN_COL_CANDIDATES)
    batch_col = _find_col(adata, BATCH_COL_CANDIDATES)
    tissue_col = _find_col(adata, TISSUE_COL_CANDIDATES)

    if ann_col:
        umap[ann_col] = adata.obs[ann_col].astype(str).values
        umap["annotation"] = adata.obs[ann_col].astype(str).values
    if batch_col:
        umap[batch_col] = adata.obs[batch_col].astype(str).values
        umap["batch"] = adata.obs[batch_col].astype(str).values
    if tissue_col:
        umap[tissue_col] = adata.obs[tissue_col].astype(str).values
        umap["tissue"] = adata.obs[tissue_col].astype(str).values

    umap.to_csv(OUT_PLOT)
    umap[["UMAP1", "UMAP2", LABEL_COL]].to_csv(OUT_UMAP)

    # Marker DE should use full log-normalized expression if available.
    adata_markers = _copy_with_lognorm_X(adata)
    adata_markers.obs[LABEL_COL] = adata.obs[LABEL_COL].astype(str).values

    print("Running marker DE for Harmony+GenoRefine clusters...")
    sc.tl.rank_genes_groups(
        adata_markers,
        groupby=LABEL_COL,
        method="wilcoxon",
        use_raw=False,
    )

    marker_rows = []
    for cl in sorted(adata_markers.obs[LABEL_COL].astype(str).unique(), key=str):
        try:
            df = sc.get.rank_genes_groups_df(adata_markers, group=cl)
        except Exception as e:
            print(f"   ! Marker export skipped for cluster {cl}: {e}")
            continue
        df = df.head(N_TOP_MARKERS).copy()
        df["cluster"] = str(cl)
        marker_rows.append(df)

    markers = pd.concat(marker_rows, ignore_index=True) if marker_rows else pd.DataFrame()
    markers.to_csv(OUT_MARKERS, index=False)

    # Basic plot for sanity check.
    try:
        sc.pl.umap(
            adata,
            color=LABEL_COL,
            legend_loc="on data",
            frameon=False,
            show=False,
            save=None,
        )
        import matplotlib.pyplot as plt
        plt.savefig(FIG_UMAP_CLUSTER, dpi=300, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"   ! UMAP figure skipped: {e}")

    meta = {
        "method": "Harmony+GenoRefine",
        "analysis_role": "harmony_validation_downstream_export",
        "data_path": str(DATA_PATH),
        "embedding_path": str(EMBED_PATH),
        "embedding_key": EMBED_KEY,
        "labels_output": str(OUT_LABELS),
        "markers_output": str(OUT_MARKERS),
        "plotting_table_output": str(OUT_PLOT),
        "umap_output": str(OUT_UMAP),
        "n_cells": int(adata.n_obs),
        "n_embedding_dims": int(emb.shape[1]),
        "n_clusters": n_clusters,
        "leiden_resolution": LEIDEN_RESOLUTION,
        "n_neighbors": N_NEIGHBORS,
        "annotation_col": ann_col or "",
        "batch_col": batch_col or "",
        "tissue_col": tissue_col or "",
        "marker_expression_layer": adata_markers.uns.get("script02a_marker_expression_layer_used", ""),
    }
    pd.DataFrame([meta]).to_csv(OUT_META, index=False)

    print("Saved:")
    print(f"  {OUT_LABELS}")
    print(f"  {OUT_MARKERS}")
    print(f"  {OUT_PLOT}")
    print(f"  {OUT_UMAP}")
    print(f"  {OUT_META}")
    print("--- DONE ---")


if __name__ == "__main__":
    main()
