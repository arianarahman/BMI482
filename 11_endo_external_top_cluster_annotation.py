#!/usr/bin/env python
"""
11_endo_external_top_cluster_annotation.py

Purpose
-------
Annotate the external validation top-scoring clusters identified in Script 10:

    GSE213216: cluster 2 from leiden_gse213216
    HECA:      cluster 39 from leiden_heca

The script does NOT rely on the immune-pain signature itself for annotation.
Instead, it annotates each cluster by:

1. target cluster vs all other cells marker genes
2. curated broad cell-type marker modules
3. disease-relevant stromal/perivascular/neuroimmune/fibrosis modules
4. optional existing author annotations, if available in adata.obs

Outputs
-------
results/endo/crosscohort/annotation/
    11_external_top_cluster_annotation_summary.csv
    11_<dataset>_cluster<id>_markers.csv
    11_<dataset>_cluster<id>_module_scores.csv
    11_<dataset>_cluster<id>_top_marker_overlap.csv
    11_<dataset>_cluster<id>_module_delta_barplot.png

Interpretation
--------------
The most important output is:

    11_external_top_cluster_annotation_summary.csv

If GSE213216 cluster 2 and HECA cluster 39 score highest for stromal/fibroblast,
perivascular/mural/smooth muscle, macrophage/remodeling, fibrosis, or neuroimmune
modules, then your cross-cohort validation figure is biologically coherent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import re
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Paths and targets
# -----------------------------------------------------------------------------
DATASETS = {
    "GSE213216": {
        "path": Path("./data/processed/GSE213216_preprocessed.h5ad"),
        "group_col": "leiden_gse213216",
        "target_group": "2",
    },
    "HECA": {
        "path": Path("./data/processed/HECA_preprocessed.h5ad"),
        "group_col": "leiden_heca",
        "target_group": "39",
    },
}

OUTDIR = Path("./results/endo/crosscohort/annotation")
OUTDIR.mkdir(parents=True, exist_ok=True)

# For speed/stability on 300k-500k cells. All target cells are kept unless too large.
MAX_REST_CELLS_FOR_DE = 100_000
MAX_TARGET_CELLS_FOR_DE = 120_000
RANDOM_SEED = 42
TOP_N_MARKERS = 300

# -----------------------------------------------------------------------------
# Existing annotation columns to summarize if present
# -----------------------------------------------------------------------------
ANNOTATION_COL_CANDIDATES = [
    "cell_type_wang", "cell_state", "cell_type", "celltype", "celltype_main",
    "annotation", "annot", "author_annotation", "major_cell_type", "CellType",
    "cell_ontology_class", "Cell_Type", "cluster_annotation", "subtype",
]

# -----------------------------------------------------------------------------
# Marker modules
# -----------------------------------------------------------------------------
# Broad cell classes are used to assign the best annotation.
BROAD_CELLTYPE_MODULES = {
    "stromal_fibroblast": [
        "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "COL6A3",
        "DCN", "LUM", "FBLN1", "FBLN2", "PDGFRA", "THY1", "CXCL12",
        "SFRP4", "IGFBP6", "IGFBP7",
    ],
    "smooth_muscle_perivascular_mural": [
        "ACTA2", "TAGLN", "MYL9", "MYH11", "CNN1", "RGS5", "MCAM",
        "PDGFRB", "CSPG4", "NOTCH3", "ABCC9", "ADIRF", "NDUFA4L2",
    ],
    "endothelial": [
        "PECAM1", "VWF", "KDR", "FLT1", "EMCN", "CLDN5", "CDH5",
        "ESAM", "RAMP2", "CLEC14A", "EGFL7",
    ],
    "epithelial": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1", "CLDN4",
        "ELF3", "AGR2", "SOX17", "MMP7",
    ],
    "myeloid_macrophage": [
        "LYZ", "LST1", "AIF1", "CD68", "CD14", "FCGR3A", "MSR1", "MRC1",
        "FOLR2", "APOE", "C1QA", "C1QB", "C1QC", "SPP1", "TYROBP",
    ],
    "t_nk_lymphocyte": [
        "CD3D", "CD3E", "TRAC", "CD2", "IL7R", "CD4", "CD8A", "CD8B",
        "NKG7", "GNLY", "GZMB", "KLRD1",
    ],
    "b_cell": [
        "MS4A1", "CD79A", "CD79B", "BANK1", "CD74", "HLA-DRA", "IGHM",
    ],
    "plasma_cell": [
        "MZB1", "XBP1", "JCHAIN", "SDC1", "IGHG1", "IGKC", "IGLC2",
    ],
    "mast_cell": [
        "TPSB2", "TPSAB1", "CPA3", "KIT", "HDC", "MS4A2", "GATA2",
    ],
}

# Disease/mechanism modules are reported separately; they should not by themselves
# define broad cell identity.
MECHANISM_MODULES = {
    "fibrosis_remodeling": [
        "COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "FAP", "LOX",
        "LUM", "DCN", "TIMP1", "MMP2", "MMP9", "ACTA2", "TAGLN", "TGFB1",
    ],
    "angiogenic_perivascular": [
        "RGS5", "ACTA2", "MCAM", "PDGFRB", "CSPG4", "ABCC9", "NOTCH3",
        "VEGFA", "VEGFB", "ANGPT1", "ANGPT2", "TEK", "KDR", "FLT1",
    ],
    "neuroimmune_supportive": [
        "NGF", "BDNF", "IGF1", "IGF1R", "NTRK1", "NTRK2", "NGFR",
        "RAMP1", "CALCRL", "CALCA", "CALCB", "TAC1", "TACR1", "TRPV1",
        "PTGS2", "PTGES", "PTGER2", "PTGER4", "IL1B", "TNF", "KITLG", "KIT",
    ],
    "cgrp_ramp1_macrophage_context": [
        "CALCA", "CALCB", "RAMP1", "CALCRL", "LYZ", "LST1", "CD68", "MSR1",
        "MERTK", "AXL", "GAS6", "MFGE8", "IL10", "TGFB1", "VEGFA", "SPP1",
    ],
    "efferocytosis_clearance": [
        "MERTK", "AXL", "TYRO3", "GAS6", "PROS1", "MFGE8", "TIMD4", "CD36",
        "MARCO", "APOE",
    ],
    "immune_tolerance": [
        "CD274", "PDCD1LG2", "LGALS9", "PVR", "NECTIN2", "TGFB1", "IL10",
        "IL6", "SPP1", "CXCL12", "CCL2", "CSF1", "IDO1", "ENTPD1",
    ],
}

ALL_MODULES = {**BROAD_CELLTYPE_MODULES, **MECHANISM_MODULES}

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _find_col(adata: sc.AnnData, candidates: list[str]) -> Optional[str]:
    lower = {c.lower(): c for c in adata.obs.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _ensure_gene_symbols(adata: sc.AnnData) -> sc.AnnData:
    adata.var_names = adata.var_names.astype(str)
    # If var names look like Ensembl IDs, try common gene-symbol columns.
    if adata.n_vars and str(adata.var_names[0]).upper().startswith("ENS"):
        for c in ["feature_name", "gene_symbols", "gene_symbol", "symbol", "Gene", "Symbol"]:
            if c in adata.var.columns:
                adata.var_names = adata.var[c].astype(str)
                break
    adata.var_names_make_unique()
    return adata


def _ensure_log_expression(adata: sc.AnnData) -> sc.AnnData:
    out = adata.copy()
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
        return out
    if out.raw is not None:
        raw = out.raw.to_adata()
        raw.obs = out.obs.copy()
        return raw
    # Best effort: if matrix looks like counts, normalize/log1p.
    mx = out.X.max() if sparse.issparse(out.X) else np.max(out.X)
    try:
        mx = float(mx)
    except Exception:
        mx = 0.0
    if mx > 50:
        sc.pp.normalize_total(out, target_sum=1e4)
        sc.pp.log1p(out)
    return out


def _mean_vec(X) -> np.ndarray:
    if sparse.issparse(X):
        return np.asarray(X.mean(axis=0)).ravel()
    return np.asarray(X).mean(axis=0)


def _frac_vec(X, threshold: float = 0.0) -> np.ndarray:
    if sparse.issparse(X):
        return np.asarray((X > threshold).mean(axis=0)).ravel()
    return (np.asarray(X) > threshold).mean(axis=0)


def _module_stats(adata: sc.AnnData, target_mask: np.ndarray, module_name: str, genes: list[str]) -> dict:
    genes_in = [g for g in genes if g in adata.var_names]
    if len(genes_in) == 0:
        return {
            "module": module_name,
            "n_genes_defined": len(genes),
            "n_genes_found": 0,
            "genes_found": "",
            "target_mean": np.nan,
            "rest_mean": np.nan,
            "delta_target_minus_rest": np.nan,
            "log2fc_target_vs_rest": np.nan,
            "target_frac_expressing_mean": np.nan,
            "rest_frac_expressing_mean": np.nan,
        }
    rest_mask = ~target_mask
    X_t = adata[target_mask, genes_in].X
    X_r = adata[rest_mask, genes_in].X
    mt = float(np.mean(_mean_vec(X_t)))
    mr = float(np.mean(_mean_vec(X_r)))
    ft = float(np.mean(_frac_vec(X_t)))
    fr = float(np.mean(_frac_vec(X_r)))
    return {
        "module": module_name,
        "n_genes_defined": len(genes),
        "n_genes_found": len(genes_in),
        "genes_found": ";".join(genes_in),
        "target_mean": mt,
        "rest_mean": mr,
        "delta_target_minus_rest": mt - mr,
        "log2fc_target_vs_rest": float(np.log2((mt + 1e-6) / (mr + 1e-6))),
        "target_frac_expressing_mean": ft,
        "rest_frac_expressing_mean": fr,
    }


def _sample_for_de(adata: sc.AnnData, target_mask: np.ndarray) -> sc.AnnData:
    rng = np.random.default_rng(RANDOM_SEED)
    idx_target = np.where(target_mask)[0]
    idx_rest = np.where(~target_mask)[0]

    if MAX_TARGET_CELLS_FOR_DE is not None and idx_target.size > MAX_TARGET_CELLS_FOR_DE:
        idx_target = rng.choice(idx_target, size=MAX_TARGET_CELLS_FOR_DE, replace=False)
    if MAX_REST_CELLS_FOR_DE is not None and idx_rest.size > MAX_REST_CELLS_FOR_DE:
        idx_rest = rng.choice(idx_rest, size=MAX_REST_CELLS_FOR_DE, replace=False)

    idx = np.concatenate([idx_target, idx_rest])
    rng.shuffle(idx)
    sub = adata[idx].copy()
    sub.obs["target_vs_rest"] = np.where(target_mask[idx], "Target", "Rest")
    return sub


def _run_target_markers(adata: sc.AnnData, target_mask: np.ndarray, out_path: Path) -> pd.DataFrame:
    sub = _sample_for_de(adata, target_mask)
    print(f"      marker-DE cells: target={np.sum(sub.obs['target_vs_rest'] == 'Target'):,}, rest={np.sum(sub.obs['target_vs_rest'] == 'Rest'):,}")
    sc.tl.rank_genes_groups(sub, "target_vs_rest", groups=["Target"], reference="Rest", method="wilcoxon", use_raw=False)
    df = sc.get.rank_genes_groups_df(sub, group="Target").head(TOP_N_MARKERS).copy()
    df.to_csv(out_path, index=False)
    return df


def _top_marker_overlap(markers_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    gcol = "names" if "names" in markers_df.columns else markers_df.columns[0]
    top = [str(g).upper() for g in markers_df[gcol].astype(str).head(100).tolist()]
    rows = []
    for module_name, genes in ALL_MODULES.items():
        genes_u = [g.upper() for g in genes]
        overlap = [g for g in top if g in set(genes_u)]
        rows.append({
            "module": module_name,
            "n_top100_overlap": len(overlap),
            "overlap_genes": ";".join(overlap),
        })
    df = pd.DataFrame(rows).sort_values("n_top100_overlap", ascending=False)
    df.to_csv(out_path, index=False)
    return df


def _annotation_from_modules(module_df: pd.DataFrame) -> tuple[str, str, float]:
    broad = module_df[module_df["module"].isin(BROAD_CELLTYPE_MODULES.keys())].copy()
    broad["delta_target_minus_rest"] = pd.to_numeric(broad["delta_target_minus_rest"], errors="coerce")
    broad["target_mean"] = pd.to_numeric(broad["target_mean"], errors="coerce")
    if broad.empty:
        return "unknown", "no broad modules scored", np.nan
    # Prefer differential enrichment. If all deltas are flat, fall back to target mean.
    if broad["delta_target_minus_rest"].notna().any() and broad["delta_target_minus_rest"].max() > 0:
        best = broad.sort_values("delta_target_minus_rest", ascending=False).iloc[0]
        return str(best["module"]), "highest target-minus-rest broad-celltype module", float(best["delta_target_minus_rest"])
    best = broad.sort_values("target_mean", ascending=False).iloc[0]
    return str(best["module"]), "highest target mean broad-celltype module", float(best["target_mean"])


def _summarize_existing_annotations(adata: sc.AnnData, target_mask: np.ndarray) -> str:
    ann_cols = [c for c in ANNOTATION_COL_CANDIDATES if c in adata.obs.columns]
    bits = []
    for c in ann_cols[:5]:
        vc = adata.obs.loc[target_mask, c].astype(str).value_counts().head(5)
        if len(vc):
            total = vc.sum()
            val = " | ".join([f"{idx}:{cnt}({cnt/total:.2%})" for idx, cnt in vc.items()])
            bits.append(f"{c}=[{val}]")
    return " ; ".join(bits)


def _plot_module_deltas(module_df: pd.DataFrame, out_path: Path, title: str) -> None:
    d = module_df.copy()
    d["delta_target_minus_rest"] = pd.to_numeric(d["delta_target_minus_rest"], errors="coerce")
    d = d.dropna(subset=["delta_target_minus_rest"]).sort_values("delta_target_minus_rest", ascending=True)
    if d.empty:
        return
    plt.figure(figsize=(8, max(4, 0.35 * len(d) + 1)))
    plt.barh(d["module"], d["delta_target_minus_rest"])
    plt.xlabel("Mean expression delta: target cluster - rest")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def annotate_dataset(ds_name: str, cfg: dict) -> dict:
    path = cfg["path"]
    group_col = cfg["group_col"]
    target_group = str(cfg["target_group"])
    print(f"\n=== {ds_name}: annotating {group_col} == {target_group} ===")

    if not path.exists():
        raise FileNotFoundError(f"Missing {ds_name} h5ad: {path}")

    adata0 = sc.read_h5ad(path)
    adata0.obs_names = adata0.obs_names.astype(str)
    adata0.var_names = adata0.var_names.astype(str)
    adata0.obs_names_make_unique()
    adata0.var_names_make_unique()
    adata0 = _ensure_gene_symbols(adata0)
    adata = _ensure_log_expression(adata0)

    if group_col not in adata.obs.columns:
        raise ValueError(f"{ds_name}: group_col '{group_col}' not found. Available obs columns: {list(adata.obs.columns)}")

    groups = adata.obs[group_col].astype(str)
    target_mask = groups.values == target_group
    n_target = int(target_mask.sum())
    n_total = int(adata.n_obs)
    if n_target == 0:
        raise ValueError(f"{ds_name}: no cells found for {group_col} == {target_group}")

    stem = f"11_{ds_name}_cluster{re.sub('[^A-Za-z0-9]+', '', target_group)}"
    marker_path = OUTDIR / f"{stem}_markers.csv"
    module_path = OUTDIR / f"{stem}_module_scores.csv"
    overlap_path = OUTDIR / f"{stem}_top_marker_overlap.csv"
    plot_path = OUTDIR / f"{stem}_module_delta_barplot.png"

    markers = _run_target_markers(adata, target_mask, marker_path)
    overlap_df = _top_marker_overlap(markers, overlap_path)

    module_rows = [_module_stats(adata, target_mask, name, genes) for name, genes in ALL_MODULES.items()]
    module_df = pd.DataFrame(module_rows)
    module_df.to_csv(module_path, index=False)
    _plot_module_deltas(module_df, plot_path, f"{ds_name} cluster {target_group}: module deltas")

    best_ann, rule, evidence_value = _annotation_from_modules(module_df)

    gcol = "names" if "names" in markers.columns else markers.columns[0]
    top20 = ";".join(markers[gcol].astype(str).head(20).tolist())
    existing_ann_summary = _summarize_existing_annotations(adata, target_mask)

    mech_top = (
        module_df[module_df["module"].isin(MECHANISM_MODULES.keys())]
        .sort_values("delta_target_minus_rest", ascending=False)
        .head(5)
    )
    mech_summary = "; ".join([
        f"{r['module']} Δ={float(r['delta_target_minus_rest']):.4f}"
        for _, r in mech_top.iterrows()
        if pd.notna(r["delta_target_minus_rest"])
    ])

    top_overlap = "; ".join([
        f"{r['module']}({int(r['n_top100_overlap'])}:{r['overlap_genes']})"
        for _, r in overlap_df.head(5).iterrows()
    ])

    return {
        "dataset": ds_name,
        "h5ad_path": str(path),
        "group_col": group_col,
        "target_group": target_group,
        "n_total_cells": n_total,
        "n_target_cells": n_target,
        "target_fraction": n_target / n_total,
        "best_annotation": best_ann,
        "annotation_rule": rule,
        "annotation_evidence_value": evidence_value,
        "existing_annotation_summary_if_available": existing_ann_summary,
        "top20_target_vs_rest_markers": top20,
        "top_marker_overlap_summary": top_overlap,
        "top_mechanism_module_deltas": mech_summary,
        "marker_csv": str(marker_path),
        "module_score_csv": str(module_path),
        "marker_overlap_csv": str(overlap_path),
        "module_delta_plot": str(plot_path),
    }


def main() -> None:
    print("--- 11: external top-cluster annotation ---")
    rows = []
    for ds_name, cfg in DATASETS.items():
        rows.append(annotate_dataset(ds_name, cfg))
    summary = pd.DataFrame(rows)
    out = OUTDIR / "11_external_top_cluster_annotation_summary.csv"
    summary.to_csv(out, index=False)
    print(f"\nSaved summary: {out}")
    print(summary[["dataset", "target_group", "n_target_cells", "best_annotation", "top_mechanism_module_deltas"]].to_string(index=False))
    print("--- DONE ---")


if __name__ == "__main__":
    main()
