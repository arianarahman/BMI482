#!/usr/bin/env python
"""
09_endo_tcell_exclusion_cytotoxic_deficit_analysis.py

PIPELINE STAGE
--------------
Endometriosis — T-cell exclusion / cytotoxic-deficit analysis

Purpose
-------
This script adds a reviewer-safe computational analysis for the question:

    Are lesion-associated immune-pain hubs associated with T-cell absence,
    cytotoxic dysfunction, exhaustion/checkpoint signaling, or suppressive
    communication toward cytotoxic T-cell compartments?

Important interpretation
------------------------
Single-cell RNA-seq alone cannot prove a true spatial "T-cell desert".
This script therefore reports a T-cell exclusion / cytotoxic-deficit signature,
not definitive spatial exclusion. True spatial exclusion requires imaging or
spatial transcriptomics.

Inputs
------
Required:
    ./data/processed/endo_preprocessed.h5ad

Recommended:
    ./results/endo/tables/02_endo_genorefine_labels.csv
    ./results/endo/tables/03_endo_resistance_cluster_ranking.csv
    ./results/endo/tables/03_endo_resistance_metadata.csv
    ./results/endo/tables/02_endo_genorefine_plotting_table.csv

Outputs
-------
Tables:
    ./results/endo/tables/09_endo_tcell_detection_metadata.csv
    ./results/endo/tables/09_endo_tcell_abundance_by_tissue.csv
    ./results/endo/tables/09_endo_tcell_activity_by_cluster.csv
    ./results/endo/tables/09_endo_suppressive_lr_by_cluster.csv
    ./results/endo/tables/09_endo_cluster_tcell_exclusion_scores.csv
    ./results/endo/tables/09_endo_tcell_marker_gene_coverage.csv

Figures:
    ./results/endo/figures/09_endo_tcell_fraction_by_tissue.png
    ./results/endo/figures/09_endo_tcell_exclusion_score_by_cluster.png
    ./results/endo/figures/09_endo_suppressive_lr_heatmap.png
    ./results/endo/figures/09_endo_selected_hub_tcell_context_umap.png

Run
---
    python ./09_endo_tcell_exclusion_cytotoxic_deficit_analysis.py
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.preprocessing import minmax_scale
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")

LABELS_PATH_CANDIDATES = [
    Path("./results/endo/tables/02_endo_genorefine_labels.csv"),
    Path("./results/endo/tables/02_endo_genorefine_labels_scanorama.csv"),
    Path("./results/endo/tables/02_endo_genorefine_labels_harmony.csv"),
]
PLOTTING_TABLE_CANDIDATES = [
    Path("./results/endo/tables/02_endo_genorefine_plotting_table.csv"),
    Path("./results/endo/tables/02_endo_genorefine_plotting_table_scanorama.csv"),
    Path("./results/endo/tables/02_endo_genorefine_plotting_table_harmony.csv"),
]
RANK_PATH = Path("./results/endo/tables/03_endo_resistance_cluster_ranking.csv")
META_PATH = Path("./results/endo/tables/03_endo_resistance_metadata.csv")

OUT_TAB = Path("./results/endo/tables")
OUT_FIG = Path("./results/endo/figures")
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

OUT_DETECT_META = OUT_TAB / "09_endo_tcell_detection_metadata.csv"
OUT_TISSUE = OUT_TAB / "09_endo_tcell_abundance_by_tissue.csv"
OUT_CLUSTER = OUT_TAB / "09_endo_tcell_activity_by_cluster.csv"
OUT_LR = OUT_TAB / "09_endo_suppressive_lr_by_cluster.csv"
OUT_SCORE = OUT_TAB / "09_endo_cluster_tcell_exclusion_scores.csv"
OUT_COVERAGE = OUT_TAB / "09_endo_tcell_marker_gene_coverage.csv"

FIG_TISSUE = OUT_FIG / "09_endo_tcell_fraction_by_tissue.png"
FIG_SCORE = OUT_FIG / "09_endo_tcell_exclusion_score_by_cluster.png"
FIG_LR = OUT_FIG / "09_endo_suppressive_lr_heatmap.png"
FIG_UMAP = OUT_FIG / "09_endo_selected_hub_tcell_context_umap.png"

# -----------------------------------------------------------------------------
# Metadata candidates
# -----------------------------------------------------------------------------
GENO_LABEL_COL = "leiden_geno"

ANN_COL_CANDIDATES = [
    "celltype", "cell_type", "CellType", "cell_type_fine", "annotation", "annot",
    "label", "cell_ontology_class", "Cell_Type", "author_annotation", "major_cell_type",
    "celltype_main", "cell_type_main", "cell_type_broad", "subtype",
]
BROAD_ANN_COL_CANDIDATES = [
    "celltype_main", "cell_type_main", "cell_type_broad", "major_cell_type", "celltype_broad",
]
TISSUE_COL_CANDIDATES = [
    "sample_type_rename", "tissue_type", "tissue", "lesion_type", "sample_type", "condition", "group",
]
DONOR_COL_CANDIDATES = [
    "PID", "donor_id", "DonorID", "donor", "patient_id", "patient", "batch", "sample_id",
]

# -----------------------------------------------------------------------------
# Gene sets
# -----------------------------------------------------------------------------
T_CELL_MARKERS = ["CD3D", "CD3E", "CD2", "TRAC", "TRBC1", "TRBC2", "IL7R", "LTB"]
CYTOTOXIC_MARKERS = ["CD8A", "CD8B", "NKG7", "GZMB", "GZMH", "PRF1", "IFNG", "GNLY", "CCL5"]
EXHAUSTION_MARKERS = ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX", "ENTPD1", "LAYN"]
CHECKPOINT_RECEPTORS = ["PDCD1", "HAVCR2", "TIGIT", "CTLA4", "LAG3"]

# Ligand-receptor axes from candidate hub clusters toward T cells.
# Receptor complexes are scored conservatively by the weakest expressed subunit.
SUPPRESSIVE_AXES = [
    {"axis": "CXCL12_CXCR4",   "ligands": ["CXCL12"],           "receptors": ["CXCR4"],             "kind": "LR"},
    {"axis": "SPP1_CD44",      "ligands": ["SPP1"],             "receptors": ["CD44"],              "kind": "LR"},
    {"axis": "TGFB_TGFBR",     "ligands": ["TGFB1", "TGFB2"],  "receptors": ["TGFBR1", "TGFBR2"],  "kind": "complex_LR"},
    {"axis": "IL6_IL6R",       "ligands": ["IL6"],              "receptors": ["IL6R", "IL6ST"],     "kind": "complex_LR"},
    {"axis": "IL10_IL10R",     "ligands": ["IL10"],             "receptors": ["IL10RA", "IL10RB"],  "kind": "complex_LR"},
    {"axis": "PDL1_PD1",       "ligands": ["CD274"],            "receptors": ["PDCD1"],             "kind": "LR"},
    {"axis": "PDL2_PD1",       "ligands": ["PDCD1LG2"],         "receptors": ["PDCD1"],             "kind": "LR"},
    {"axis": "Galectin9_TIM3", "ligands": ["LGALS9"],           "receptors": ["HAVCR2"],            "kind": "LR"},
    {"axis": "PVR_TIGIT",      "ligands": ["PVR", "NECTIN2"],  "receptors": ["TIGIT"],             "kind": "LR"},
    {"axis": "CCL2_CCR2",      "ligands": ["CCL2"],             "receptors": ["CCR2"],              "kind": "LR"},
]

LESION_WEIGHTS = {
    "ctrl": 0.0, "control": 0.0, "normal": 0.0,
    "eue": 0.25, "eutopic": 0.25,
    "ecpa": 0.65, "adjacent": 0.65,
    "eco": 0.85, "ovarian": 0.85,
    "ecp": 1.0, "peritoneal": 1.0,
}

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _find_col(adata: sc.AnnData, candidates: list[str]) -> Optional[str]:
    lower = {c.lower(): c for c in adata.obs.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for c in adata.obs.columns:
        cl = c.lower()
        for cand in candidates:
            if cand.lower() in cl:
                return c
    return None


def _copy_with_lognorm_X(adata: sc.AnnData) -> sc.AnnData:
    out = adata.copy()
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
    elif out.raw is not None:
        raw = out.raw.to_adata()
        raw.obs = out.obs.copy()
        out = raw
    else:
        print("   ! WARNING: lognorm layer/raw not found; using adata.X.")
    return out


def _load_first_existing(paths: list[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def _join_labels(adata: sc.AnnData) -> tuple[sc.AnnData, str]:
    if GENO_LABEL_COL in adata.obs.columns:
        adata.obs[GENO_LABEL_COL] = adata.obs[GENO_LABEL_COL].astype(str)
        return adata, "adata.obs"

    path = _load_first_existing(LABELS_PATH_CANDIDATES)
    if path is None:
        print("   ! No Script 02 label file found; using existing Leiden or creating fallback clusters.")
        existing = [c for c in adata.obs.columns if c.lower().startswith("leiden")]
        if existing:
            adata.obs[GENO_LABEL_COL] = adata.obs[existing[0]].astype(str).values
            return adata, existing[0]
        sc.pp.neighbors(adata)
        sc.tl.leiden(adata, resolution=0.5, key_added=GENO_LABEL_COL)
        return adata, "fallback_leiden"

    labels = pd.read_csv(path, index_col=0)
    labels.index = labels.index.astype(str)
    adata.obs_names = adata.obs_names.astype(str)

    if GENO_LABEL_COL not in labels.columns:
        for alt in ["leiden_genorefine", "leiden_scanorama_genorefine", "leiden_harmony_genorefine", "leiden", "cluster"]:
            if alt in labels.columns:
                labels = labels.rename(columns={alt: GENO_LABEL_COL})
                break
    if GENO_LABEL_COL not in labels.columns:
        raise ValueError(f"Label file exists but lacks {GENO_LABEL_COL}: {path}; columns={list(labels.columns)}")

    common = adata.obs_names.intersection(labels.index)
    if len(common) == 0:
        raise ValueError(f"No overlapping cell IDs between adata and labels: {path}")
    adata.obs = adata.obs.join(labels[[GENO_LABEL_COL]], how="left")
    adata.obs[GENO_LABEL_COL] = adata.obs[GENO_LABEL_COL].astype(str)
    return adata, str(path)


def _dense_gene(adata: sc.AnnData, mask: np.ndarray, gene: str) -> np.ndarray:
    if gene not in adata.var_names or mask.sum() == 0:
        return np.array([], dtype=float)
    x = adata[mask, gene].X
    if sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x).ravel().astype(float)


def _mean_frac(adata: sc.AnnData, mask: np.ndarray, gene: str) -> tuple[float, float]:
    x = _dense_gene(adata, mask, gene)
    if x.size == 0:
        return 0.0, 0.0
    return float(np.mean(x)), float(np.mean(x > 0))


def _activity(adata: sc.AnnData, mask: np.ndarray, genes: list[str], mode: str = "mean") -> float:
    vals = []
    for g in genes:
        if g in adata.var_names:
            m, f = _mean_frac(adata, mask, g)
            vals.append(m * f)
    if not vals:
        return 0.0
    if mode == "min":
        return float(np.min(vals))
    if mode == "max":
        return float(np.max(vals))
    return float(np.mean(vals))


def _genes_present(adata: sc.AnnData, genes: list[str]) -> list[str]:
    return [g for g in genes if g in adata.var_names]


def _score_gene_set(adata: sc.AnnData, genes: list[str], score_name: str) -> list[str]:
    valid = _genes_present(adata, genes)
    if len(valid) >= 2:
        sc.tl.score_genes(adata, valid, score_name=score_name, use_raw=False)
    elif len(valid) == 1:
        adata.obs[score_name] = _dense_gene(adata, np.ones(adata.n_obs, dtype=bool), valid[0])
    else:
        adata.obs[score_name] = 0.0
    return valid


def _normalize_series(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0).astype(float).values
    if len(vals) == 0 or np.allclose(vals.max(), vals.min()):
        return pd.Series(np.zeros_like(vals, dtype=float), index=s.index)
    return pd.Series(minmax_scale(vals), index=s.index)


def _tissue_weight(value: str) -> float:
    v = str(value).lower()
    for key, weight in LESION_WEIGHTS.items():
        if key in v:
            return weight
    return 0.5 if v and v != "nan" else 0.0


def _detect_t_cells(adata: sc.AnnData, ann_col: Optional[str]) -> tuple[np.ndarray, str, str]:
    """Detect T cells. Avoids accidental matching of mast cells."""
    if ann_col and ann_col in adata.obs.columns:
        ann = adata.obs[ann_col].astype(str).str.lower()
        t_regex = r"(^|[^a-z])(t[ -]?cell|t[ -]?lymph|cd4|cd8|t\-lymphocyte|t lymphocyte)"
        mask = ann.str.contains(t_regex, regex=True).values
        # Exclude obvious non-T labels.
        mask &= ~ann.str.contains("mast|b-lymph|b lymph|plasma|nk", regex=True).values
        if mask.sum() >= max(25, int(0.0025 * adata.n_obs)):
            return mask, "annotation", ann_col

    valid = _score_gene_set(adata, T_CELL_MARKERS, "TCell_Marker_Score")
    if len(valid) >= 2:
        thresh = float(adata.obs["TCell_Marker_Score"].quantile(0.90))
        mask = adata.obs["TCell_Marker_Score"].values >= thresh
        return mask, "marker_score_top10pct", "TCell_Marker_Score"

    return np.zeros(adata.n_obs, dtype=bool), "none", ""


def _axis_score(adata: sc.AnnData, sender_mask: np.ndarray, receiver_mask: np.ndarray, axis: dict) -> dict:
    ligand_activity = _activity(adata, sender_mask, axis["ligands"], mode="mean")
    receptor_mode = "min" if len(axis["receptors"]) > 1 else "mean"
    receptor_activity = _activity(adata, receiver_mask, axis["receptors"], mode=receptor_mode)
    score = ligand_activity * receptor_activity
    return {
        "axis": axis["axis"],
        "kind": axis.get("kind", "LR"),
        "ligands": ";".join(axis["ligands"]),
        "receptors": ";".join(axis["receptors"]),
        "ligand_activity_sender": float(ligand_activity),
        "receptor_activity_tcells": float(receptor_activity),
        "communication_score": float(score),
    }


def _load_selected_cluster() -> Optional[str]:
    if META_PATH.exists():
        try:
            meta = pd.read_csv(META_PATH)
            for c in ["selected_cluster", "Selected_Cluster", "cluster", "best_cluster"]:
                if c in meta.columns and len(meta) > 0:
                    return str(meta.iloc[0][c])
        except Exception:
            pass
    if RANK_PATH.exists():
        try:
            rank = pd.read_csv(RANK_PATH)
            score_cols = [
                "immune_pain_hub_score", "Final_Endo_Tolerance_Pain_Hub_Score",
                "traitor_selection_score", "score", "composite_score",
            ]
            for c in score_cols:
                if c in rank.columns:
                    rank[c] = pd.to_numeric(rank[c], errors="coerce")
                    return str(rank.sort_values(c, ascending=False).iloc[0]["cluster"])
        except Exception:
            pass
    return None


def _plot_bar(df: pd.DataFrame, x: str, y: str, path: Path, title: str, rotate: bool = True) -> None:
    d = df.copy()
    fig_w = max(7, min(14, 0.35 * len(d) + 4))
    plt.figure(figsize=(fig_w, 4.6))
    plt.bar(d[x].astype(str), d[y].astype(float))
    plt.ylabel(y)
    plt.title(title)
    if rotate:
        plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_lr_heatmap(lr_df: pd.DataFrame, path: Path) -> None:
    if lr_df.empty:
        return
    mat = lr_df.pivot_table(index="cluster", columns="axis", values="communication_score", aggfunc="mean").fillna(0.0)
    # Limit to top 20 clusters by total score for readability.
    mat["__total__"] = mat.sum(axis=1)
    mat = mat.sort_values("__total__", ascending=False).drop(columns="__total__").head(20)
    if mat.empty:
        return
    plt.figure(figsize=(max(9, 0.6 * mat.shape[1] + 4), max(5, 0.28 * mat.shape[0] + 3)))
    plt.imshow(mat.values, aspect="auto")
    plt.colorbar(label="communication score")
    plt.xticks(range(mat.shape[1]), mat.columns, rotation=45, ha="right")
    plt.yticks(range(mat.shape[0]), mat.index.astype(str))
    plt.title("Suppressive communication from clusters to T-cell compartment")
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_umap(plot_df: pd.DataFrame, selected_cluster: Optional[str], path: Path) -> None:
    if plot_df.empty or not {"UMAP1", "UMAP2", GENO_LABEL_COL}.issubset(plot_df.columns):
        return
    df = plot_df.copy()
    df["cluster"] = df[GENO_LABEL_COL].astype(str)
    selected = df["cluster"].astype(str) == str(selected_cluster) if selected_cluster is not None else np.zeros(len(df), dtype=bool)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].scatter(df["UMAP1"], df["UMAP2"], s=2, c=np.where(selected, "#B71C1C", "#C7C7C7"), linewidths=0, rasterized=True)
    axes[0].set_title("Selected immune-pain hub")
    axes[1].scatter(df["UMAP1"], df["UMAP2"], s=2, c=df.get("Is_TCell_Compartment", pd.Series(False, index=df.index)).map({True: "#1565C0", False: "#D0D0D0"}), linewidths=0, rasterized=True)
    axes[1].set_title("T-cell compartment")
    axes[2].scatter(df["UMAP1"], df["UMAP2"], s=2, c=df.get("Is_Cytotoxic_High", pd.Series(False, index=df.index)).map({True: "#6A1B9A", False: "#D0D0D0"}), linewidths=0, rasterized=True)
    axes[2].set_title("High cytotoxic activity")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    print("--- 09: T-CELL EXCLUSION / CYTOTOXIC-DEFICIT ANALYSIS ---")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing preprocessed data: {DATA_PATH}")

    adata0 = sc.read_h5ad(DATA_PATH)
    adata0.obs_names = adata0.obs_names.astype(str)
    adata0.var_names = adata0.var_names.astype(str)
    adata0.var_names_make_unique()

    # Full log-normalized matrix is required for biological marker/LR scoring.
    adata = _copy_with_lognorm_X(adata0)
    adata, label_source = _join_labels(adata)

    ann_col = _find_col(adata, ANN_COL_CANDIDATES)
    broad_ann_col = _find_col(adata, BROAD_ANN_COL_CANDIDATES)
    tissue_col = _find_col(adata, TISSUE_COL_CANDIDATES)
    donor_col = _find_col(adata, DONOR_COL_CANDIDATES)
    selected_cluster = _load_selected_cluster()

    print(f"Annotation column: {ann_col or 'None'}")
    print(f"Broad annotation column: {broad_ann_col or 'None'}")
    print(f"Tissue column: {tissue_col or 'None'}")
    print(f"Donor column: {donor_col or 'None'}")
    print(f"Cluster label source: {label_source}")
    print(f"Selected hub cluster: {selected_cluster or 'not found'}")

    tcell_mask, tcell_mode, tcell_source = _detect_t_cells(adata, ann_col)
    adata.obs["Is_TCell_Compartment"] = tcell_mask

    cytotoxic_genes_found = _score_gene_set(adata, CYTOTOXIC_MARKERS, "Cytotoxic_Activity_Score")
    exhaustion_genes_found = _score_gene_set(adata, EXHAUSTION_MARKERS, "TCell_Exhaustion_Checkpoint_Score")
    checkpoint_genes_found = _score_gene_set(adata, CHECKPOINT_RECEPTORS, "Checkpoint_Receptor_Score")
    tcell_genes_found = _genes_present(adata, T_CELL_MARKERS)

    # Cytotoxic-high marker for plotting, among T cells if possible.
    if tcell_mask.sum() > 25:
        cyt_thresh = float(pd.Series(adata.obs.loc[tcell_mask, "Cytotoxic_Activity_Score"]).quantile(0.75))
    else:
        cyt_thresh = float(adata.obs["Cytotoxic_Activity_Score"].quantile(0.90))
    adata.obs["Is_Cytotoxic_High"] = adata.obs["Cytotoxic_Activity_Score"].values >= cyt_thresh

    coverage_rows = []
    for name, genes, found in [
        ("T_Cell_Markers", T_CELL_MARKERS, tcell_genes_found),
        ("Cytotoxic_Markers", CYTOTOXIC_MARKERS, cytotoxic_genes_found),
        ("Exhaustion_Checkpoint_Markers", EXHAUSTION_MARKERS, exhaustion_genes_found),
        ("Checkpoint_Receptors", CHECKPOINT_RECEPTORS, checkpoint_genes_found),
    ]:
        coverage_rows.append({
            "gene_set": name,
            "n_defined": len(genes),
            "n_found": len(found),
            "genes_found": ";".join(found),
            "genes_missing": ";".join([g for g in genes if g not in found]),
        })
    pd.DataFrame(coverage_rows).to_csv(OUT_COVERAGE, index=False)

    # ------------------------------------------------------------------
    # Tissue-level summary
    # ------------------------------------------------------------------
    tissue_rows = []
    if tissue_col and tissue_col in adata.obs.columns:
        tissue_values = sorted(adata.obs[tissue_col].astype(str).unique().tolist())
    else:
        tissue_values = ["all_cells"]
        adata.obs["__all_tissue__"] = "all_cells"
        tissue_col = "__all_tissue__"

    for tv in tissue_values:
        mask = adata.obs[tissue_col].astype(str).values == str(tv)
        tmask = mask & tcell_mask
        n_cells = int(mask.sum())
        n_t = int(tmask.sum())
        t_frac = float(n_t / n_cells) if n_cells else np.nan
        cyt_mean_t = float(adata.obs.loc[tmask, "Cytotoxic_Activity_Score"].mean()) if n_t else np.nan
        exh_mean_t = float(adata.obs.loc[tmask, "TCell_Exhaustion_Checkpoint_Score"].mean()) if n_t else np.nan
        checkpoint_mean_t = float(adata.obs.loc[tmask, "Checkpoint_Receptor_Score"].mean()) if n_t else np.nan
        cyt_high_frac_t = float(adata.obs.loc[tmask, "Is_Cytotoxic_High"].mean()) if n_t else np.nan
        tissue_rows.append({
            "tissue": tv,
            "n_cells": n_cells,
            "n_t_cells": n_t,
            "t_cell_fraction": t_frac,
            "cytotoxic_activity_mean_in_tcells": cyt_mean_t,
            "cytotoxic_high_fraction_in_tcells": cyt_high_frac_t,
            "exhaustion_checkpoint_mean_in_tcells": exh_mean_t,
            "checkpoint_receptor_mean_in_tcells": checkpoint_mean_t,
            "lesion_weight": _tissue_weight(tv),
        })

    tissue_df = pd.DataFrame(tissue_rows)
    tissue_df["cytotoxic_deficit_score"] = 1.0 - _normalize_series(tissue_df["cytotoxic_activity_mean_in_tcells"].fillna(0.0))
    tissue_df["exhaustion_score_norm"] = _normalize_series(tissue_df["exhaustion_checkpoint_mean_in_tcells"].fillna(0.0))
    tissue_df.to_csv(OUT_TISSUE, index=False)

    # ------------------------------------------------------------------
    # Cluster-level summary
    # ------------------------------------------------------------------
    cluster_rows = []
    lr_rows = []
    cluster_values = sorted(adata.obs[GENO_LABEL_COL].astype(str).unique().tolist(), key=lambda x: str(x))
    global_t_mask = tcell_mask

    for cl in cluster_values:
        cmask = adata.obs[GENO_LABEL_COL].astype(str).values == str(cl)
        n_cells = int(cmask.sum())
        tmask_cluster = cmask & tcell_mask
        n_t_cluster = int(tmask_cluster.sum())
        t_frac_cluster = float(n_t_cluster / n_cells) if n_cells else np.nan

        # Dominant tissue and tissue-derived T-cell context.
        if tissue_col in adata.obs.columns:
            dom_tissue = str(adata.obs.loc[cmask, tissue_col].astype(str).value_counts().idxmax())
        else:
            dom_tissue = "all_cells"
        tissue_context = tissue_df[tissue_df["tissue"].astype(str) == dom_tissue]
        if tissue_context.empty:
            tissue_exh_norm = 0.0
            tissue_cyt_def = 0.0
            lesion_w = 0.0
        else:
            tissue_exh_norm = float(tissue_context["exhaustion_score_norm"].iloc[0])
            tissue_cyt_def = float(tissue_context["cytotoxic_deficit_score"].iloc[0])
            lesion_w = float(tissue_context["lesion_weight"].iloc[0])

        # LR scores from cluster as sender to all detected T cells as receiver.
        total_lr = 0.0
        core_lr = 0.0
        for axis in SUPPRESSIVE_AXES:
            row = _axis_score(adata, cmask, global_t_mask, axis)
            row.update({
                "cluster": cl,
                "n_sender_cells": n_cells,
                "n_receiver_tcells": int(global_t_mask.sum()),
                "dominant_tissue": dom_tissue,
            })
            lr_rows.append(row)
            total_lr += row["communication_score"]
            if row["axis"] in {"CXCL12_CXCR4", "SPP1_CD44", "TGFB_TGFBR", "IL6_IL6R", "IL10_IL10R"}:
                core_lr += row["communication_score"]

        cyt_mean_all = float(adata.obs.loc[cmask, "Cytotoxic_Activity_Score"].mean()) if n_cells else np.nan
        cyt_mean_t = float(adata.obs.loc[tmask_cluster, "Cytotoxic_Activity_Score"].mean()) if n_t_cluster else np.nan
        exh_mean_t = float(adata.obs.loc[tmask_cluster, "TCell_Exhaustion_Checkpoint_Score"].mean()) if n_t_cluster else np.nan
        checkpoint_mean_t = float(adata.obs.loc[tmask_cluster, "Checkpoint_Receptor_Score"].mean()) if n_t_cluster else np.nan

        ann_dominant = ""
        if ann_col and ann_col in adata.obs.columns:
            ann_dominant = str(adata.obs.loc[cmask, ann_col].astype(str).value_counts().idxmax())

        cluster_rows.append({
            "cluster": cl,
            "n_cells": n_cells,
            "dominant_annotation": ann_dominant,
            "dominant_tissue": dom_tissue,
            "lesion_type_enrichment_score": lesion_w,
            "n_t_cells_in_cluster": n_t_cluster,
            "t_cell_fraction_in_cluster": t_frac_cluster,
            "cytotoxic_activity_mean_all_cluster_cells": cyt_mean_all,
            "cytotoxic_activity_mean_cluster_tcells": cyt_mean_t,
            "exhaustion_checkpoint_mean_cluster_tcells": exh_mean_t,
            "checkpoint_receptor_mean_cluster_tcells": checkpoint_mean_t,
            "suppressive_lr_total_to_tcells": total_lr,
            "core_suppressive_lr_to_tcells": core_lr,
            "dominant_tissue_tcell_exhaustion_norm": tissue_exh_norm,
            "dominant_tissue_cytotoxic_deficit_score": tissue_cyt_def,
        })

    cluster_df = pd.DataFrame(cluster_rows)
    lr_df = pd.DataFrame(lr_rows)

    # Composite score for sender clusters/niches. Avoids calling it a true spatial desert.
    cluster_df["norm_suppressive_lr_total"] = _normalize_series(cluster_df["suppressive_lr_total_to_tcells"])
    cluster_df["norm_core_suppressive_lr"] = _normalize_series(cluster_df["core_suppressive_lr_to_tcells"])
    cluster_df["norm_lesion_type_enrichment"] = _normalize_series(cluster_df["lesion_type_enrichment_score"])
    cluster_df["norm_tissue_exhaustion"] = _normalize_series(cluster_df["dominant_tissue_tcell_exhaustion_norm"])
    cluster_df["norm_tissue_cytotoxic_deficit"] = _normalize_series(cluster_df["dominant_tissue_cytotoxic_deficit_score"])

    cluster_df["tcell_exclusion_or_suppression_score"] = (
        0.35 * cluster_df["norm_suppressive_lr_total"]
        + 0.20 * cluster_df["norm_core_suppressive_lr"]
        + 0.15 * cluster_df["norm_lesion_type_enrichment"]
        + 0.15 * cluster_df["norm_tissue_exhaustion"]
        + 0.15 * cluster_df["norm_tissue_cytotoxic_deficit"]
    )

    cluster_df["is_selected_immune_pain_hub"] = cluster_df["cluster"].astype(str) == str(selected_cluster)
    cluster_df["interpretation"] = ""
    q_lr = float(cluster_df["norm_suppressive_lr_total"].quantile(0.75)) if len(cluster_df) else 1.0
    q_def = float(cluster_df["norm_tissue_cytotoxic_deficit"].quantile(0.75)) if len(cluster_df) else 1.0
    q_exh = float(cluster_df["norm_tissue_exhaustion"].quantile(0.75)) if len(cluster_df) else 1.0

    def interp(row):
        low_t = row["t_cell_fraction_in_cluster"] < cluster_df["t_cell_fraction_in_cluster"].median()
        high_lr = row["norm_suppressive_lr_total"] >= q_lr
        high_def = row["norm_tissue_cytotoxic_deficit"] >= q_def
        high_exh = row["norm_tissue_exhaustion"] >= q_exh
        if high_lr and low_t and (high_def or high_exh):
            return "desert_like_or_exclusion_signature_scRNA_only"
        if high_lr and (high_def or high_exh):
            return "suppressed_or_exhausted_tcell_context"
        if high_lr:
            return "suppressive_communication_enriched"
        return "no_strong_tcell_suppression_signature"

    cluster_df["interpretation"] = cluster_df.apply(interp, axis=1)

    cluster_df = cluster_df.sort_values("tcell_exclusion_or_suppression_score", ascending=False)
    lr_df.to_csv(OUT_LR, index=False)
    cluster_df.to_csv(OUT_CLUSTER, index=False)
    cluster_df.to_csv(OUT_SCORE, index=False)

    # Detection metadata.
    pd.DataFrame([{
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "label_source": label_source,
        "annotation_col": ann_col or "",
        "broad_annotation_col": broad_ann_col or "",
        "tissue_col": tissue_col if tissue_col != "__all_tissue__" else "",
        "donor_col": donor_col or "",
        "tcell_detection_mode": tcell_mode,
        "tcell_detection_source": tcell_source,
        "n_t_cells_detected": int(tcell_mask.sum()),
        "t_cell_fraction_global": float(tcell_mask.mean()),
        "selected_immune_pain_hub_cluster": selected_cluster or "",
        "interpretation_caveat": "scRNA-seq supports T-cell suppression/cytotoxic-deficit signatures but cannot prove a true spatial T-cell desert without imaging or spatial data.",
    }]).to_csv(OUT_DETECT_META, index=False)

    # Figures.
    if not tissue_df.empty:
        _plot_bar(tissue_df.sort_values("t_cell_fraction"), "tissue", "t_cell_fraction", FIG_TISSUE, "T-cell fraction by tissue/lesion compartment")
    if not cluster_df.empty:
        top = cluster_df.head(20).sort_values("tcell_exclusion_or_suppression_score")
        _plot_bar(top, "cluster", "tcell_exclusion_or_suppression_score", FIG_SCORE, "Top cluster T-cell exclusion/suppression scores")
    _plot_lr_heatmap(lr_df, FIG_LR)

    # UMAP context if plotting table exists.
    plot_path = _load_first_existing(PLOTTING_TABLE_CANDIDATES)
    if plot_path is not None:
        try:
            plot_df = pd.read_csv(plot_path, index_col=0)
            plot_df.index = plot_df.index.astype(str)
            # Attach labels and flags for cells present in plot_df.
            flags = adata.obs[[GENO_LABEL_COL, "Is_TCell_Compartment", "Is_Cytotoxic_High"]].copy()
            flags.index = flags.index.astype(str)
            plot_df = plot_df.join(flags, how="left", rsuffix="_adata")
            if f"{GENO_LABEL_COL}_adata" in plot_df.columns and GENO_LABEL_COL not in plot_df.columns:
                plot_df[GENO_LABEL_COL] = plot_df[f"{GENO_LABEL_COL}_adata"]
            if "Is_TCell_Compartment" not in plot_df.columns:
                plot_df["Is_TCell_Compartment"] = False
            if "Is_Cytotoxic_High" not in plot_df.columns:
                plot_df["Is_Cytotoxic_High"] = False
            _plot_umap(plot_df, selected_cluster, FIG_UMAP)
        except Exception as e:
            print(f"   ! UMAP context plot skipped: {e}")

    print("\nSaved outputs:")
    for p in [OUT_DETECT_META, OUT_TISSUE, OUT_CLUSTER, OUT_LR, OUT_SCORE, OUT_COVERAGE, FIG_TISSUE, FIG_SCORE, FIG_LR, FIG_UMAP]:
        print(f"  - {p}")
    print("\nInterpretation note:")
    print("  This script reports T-cell exclusion/cytotoxic-deficit signatures from scRNA-seq.")
    print("  It does not prove a spatial T-cell desert. Use CD3/CD8 mIF/spatial data for that claim.")
    print("--- DONE ---")


if __name__ == "__main__":
    main()
