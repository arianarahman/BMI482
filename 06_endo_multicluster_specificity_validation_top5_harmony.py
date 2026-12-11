#!/usr/bin/env python
# 06_endo_multicluster_specificity_validation.py
#
# PIPELINE STAGE:
# Endometriosis — Harmony multi-cluster immune-pain niche specificity validation
#
# Purpose:
#   Validate the top-ranked Harmony+GenoRefine immune-pain/T-cell suppressive
#   clusters separately, instead of validating only the single selected hub.
#
# Strategy:
#   - Read top N clusters from 03_endo_resistance_cluster_ranking_scanorama.csv
#   - Use Harmony+GenoRefine labels from 02_endo_genorefine_labels_harmony.csv
#   - For each top cluster:
#       cluster cells vs all other cells
#       evaluate cluster marker-preview genes
#       evaluate module-priority neuroimmune/pain/fibrosis/immune genes
#       export descriptive specificity summaries
#
# Important:
#   - Cell-level Mann-Whitney p-values are descriptive only.
#   - Manuscript-level inferential support should rely on Script 04 donor-aware pseudobulk.
#   - Dissociated 10x scRNA-seq may under-capture sensory neurons/nerve fibers.

from __future__ import annotations

from pathlib import Path
from typing import List
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")
LABELS_PATH = Path("./results/endo/tables/02_endo_genorefine_labels_harmony.csv")
RANK_PATH = Path("./results/endo/tables/03_endo_resistance_cluster_ranking_harmony.csv")
DRUG_MASTER_PATH = Path("./results/endo/tables/05_endo_multicluster_drug_candidates_harmony.csv")

OUT_SUMMARY = Path("./results/endo/tables/06_endo_multicluster_specificity_summary_harmony.csv")
OUT_MEANS = Path("./results/endo/tables/06_endo_multicluster_specificity_means_harmony.csv")
OUT_CLUSTER_SUMMARY = Path("./results/endo/tables/06_endo_multicluster_specificity_cluster_summary_harmony.csv")
OUT_HEATMAP = Path("./results/endo/figures/06_endo_multicluster_specificity_heatmap_harmony.png")
OUT_BOXPLOT_DIR = Path("./results/endo/figures/multicluster_specificity_harmony")
for p in [OUT_SUMMARY, OUT_MEANS, OUT_CLUSTER_SUMMARY, OUT_HEATMAP]:
    p.parent.mkdir(parents=True, exist_ok=True)
OUT_BOXPLOT_DIR.mkdir(parents=True, exist_ok=True)

GENO_LABEL_COL = "leiden_geno"
TOP_N_CLUSTERS = 5
MAX_GENES_PER_CLUSTER = 20
MIN_GENES_REQUIRED = 2

TISSUE_COL_CANDIDATES = ["sample_type_rename", "tissue_type", "tissue", "lesion_type", "sample_type", "condition", "group"]

PAIN_GENES_PRIORITY = [
    "TAC1", "TACR1", "NGF", "NTRK1", "NGFR", "CALCA", "CALCB", "RAMP1", "CALCRL",
    "PTGS2", "PTGES", "PTGER2", "PTGER4", "IL1B", "TNF", "TRPV1", "UCHL1",
]
TCELL_SUPPRESSION_PRIORITY = [
    "CXCL12", "CXCR4", "CCL2", "CCR2", "IL6", "IL6R", "IL6ST", "TGFB1", "TGFBR1",
    "TGFBR2", "SPP1", "CD44", "CD274", "PDCD1LG2", "LGALS9", "PVR", "TIGIT",
]
MACROPHAGE_TOLERANCE_PRIORITY = [
    "LYZ", "LST1", "CD68", "CD163", "MRC1", "FOLR2", "MSR1", "APOE",
    "C1QA", "C1QB", "C1QC", "IL10", "TGFB1", "CSF1R", "SPP1", "MERTK",
]
CGRP_RAMP1_PRIORITY = [
    "CALCA", "CALCB", "RAMP1", "CALCRL", "LYZ", "LST1", "CD68", "MSR1",
    "MERTK", "AXL", "GAS6", "MFGE8", "IL10", "TGFB1", "VEGFA", "SPP1",
]
FIBROSIS_PRIORITY = [
    "COL1A1", "COL1A2", "COL3A1", "FN1", "LUM", "DCN", "ACTA2", "TAGLN",
    "MMP2", "MMP9", "TIMP1", "TGFB1", "TGFB2", "FAP", "LOX", "POSTN",
    "CCDC80", "COL6A2", "COL14A1", "FBLN1", "MGP",
]
PERIVASCULAR_PRIORITY = [
    "RGS5", "ACTA2", "MCAM", "PDGFRB", "ABCC9", "CSPG4", "NOTCH3",
    "VEGFA", "VEGFB", "ANGPT1", "ANGPT2", "TEK", "PECAM1", "VWF", "CDH5",
]
EFFEROCYTOSIS_PRIORITY = [
    "MERTK", "AXL", "TYRO3", "GAS6", "PROS1", "MFGE8", "TIMD4", "CD36", "MARCO", "APOE",
]

NERVE_CAPTURE_CAVEAT = (
    "Neuroimmune genes are interpreted as lesion neuroimmune-supportive environment markers. "
    "Dissociated 10x scRNA-seq may under-capture sensory neurons/nerve fibers; spatial/mIF validation is required for nerve-specific claims."
)


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty CSV: {path}")
    return df


def _copy_with_lognorm_X(adata: sc.AnnData) -> sc.AnnData:
    out = adata.copy()
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
        out.uns["expression_layer_used"] = "layers['lognorm']"
    elif out.raw is not None:
        raw = out.raw.to_adata()
        raw.obs = out.obs.copy()
        out = raw
        out.uns["expression_layer_used"] = "raw.to_adata()"
    else:
        print("   ! WARNING: lognorm layer/raw unavailable; using adata.X.")
        out.uns["expression_layer_used"] = "X"
    return out


def _ensure_labels(adata: sc.AnnData, labels_path: Path) -> sc.AnnData:
    labels = pd.read_csv(labels_path, index_col=0)
    labels.index = labels.index.astype(str)
    adata.obs.index = adata.obs.index.astype(str)
    if GENO_LABEL_COL not in labels.columns:
        raise ValueError(f"Labels file missing {GENO_LABEL_COL}: {labels_path}")
    common = adata.obs.index.intersection(labels.index)
    if len(common) == 0:
        raise ValueError("No overlapping cells between AnnData and labels.")
    adata = adata[common].copy()
    adata.obs[GENO_LABEL_COL] = labels.loc[adata.obs_names, GENO_LABEL_COL].astype(str).values
    return adata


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


def _dense_gene(adata: sc.AnnData, gene: str) -> np.ndarray:
    x = adata[:, gene].X
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x).ravel().astype(float)


def _stats(vals: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(vals)) if len(vals) else np.nan,
        "median": float(np.median(vals)) if len(vals) else np.nan,
        "pct_expr": float(np.mean(vals > 0)) if len(vals) else np.nan,
    }


def _load_drug_counts(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
        gcol = next((c for c in ["Gene", "Gene_Symbol", "Target", "gene"] if c in df.columns), None)
        ccol = next((c for c in ["Num_Drugs_Total", "Num_Drugs_Approved", "DrugCount"] if c in df.columns), None)
        cluster_col = "Cluster" if "Cluster" in df.columns else None
        if not gcol or not ccol:
            return {}
        out = {}
        for _, r in df.iterrows():
            g = str(r[gcol]).strip()
            if not g:
                continue
            if cluster_col:
                out[(str(r[cluster_col]), g)] = int(r[ccol])
            out[g] = max(int(r[ccol]), out.get(g, 0))
        return out
    except Exception:
        return {}


def _parse_marker_preview(value: str) -> list[str]:
    genes, seen = [], set()
    for g in str(value).replace(",", ";").split(";"):
        g = g.strip()
        if g and g.lower() != "nan" and g.upper() not in seen:
            seen.add(g.upper())
            genes.append(g)
    return genes


def _top_clusters(rank: pd.DataFrame) -> pd.DataFrame:
    df = rank.copy()
    if "rank" in df.columns:
        df = df.sort_values("rank", ascending=True)
    else:
        df = df.sort_values("immune_pain_hub_score", ascending=False)
    df["cluster"] = df["cluster"].astype(str)
    return df.head(TOP_N_CLUSTERS).copy()


def _module_gene_list(row: pd.Series) -> list[tuple[str, str]]:
    """Return prioritized genes and source labels for a cluster based on high module scores."""
    module_map = [
        ("score_tcell_suppression", "T_Cell_Suppression", TCELL_SUPPRESSION_PRIORITY),
        ("score_macrophage_tolerance", "Macrophage_Tolerance", MACROPHAGE_TOLERANCE_PRIORITY),
        ("score_neuroimmune_pain", "Neuroimmune_Pain", PAIN_GENES_PRIORITY),
        ("score_cgrp_ramp1_macrophage", "CGRP_RAMP1_Macrophage", CGRP_RAMP1_PRIORITY),
        ("score_efferocytosis_context", "Efferocytosis_Context", EFFEROCYTOSIS_PRIORITY),
        ("score_perivascular_angiogenic", "Perivascular_Angiogenic", PERIVASCULAR_PRIORITY),
        ("score_fibrosis_remodeling", "Fibrosis_Remodeling", FIBROSIS_PRIORITY),
    ]
    out = []
    for score_col, label, genes in module_map:
        val = pd.to_numeric(pd.Series([row.get(score_col, np.nan)]), errors="coerce").iloc[0]
        if pd.notna(val) and float(val) >= 0.60:
            for g in genes:
                out.append((g, label))
    return out


def _cluster_gene_panel(row: pd.Series, adata: sc.AnnData) -> list[dict]:
    genes = []
    source = {}

    for g in _parse_marker_preview(row.get("top_markers_preview", "")):
        genes.append(g)
        source[g.upper()] = "cluster_marker_preview"

    for g, src in _module_gene_list(row):
        genes.append(g)
        source.setdefault(g.upper(), src)

    # Deduplicate and keep genes present in the matrix.
    clean, seen = [], set()
    for g in genes:
        if g in adata.var_names and g.upper() not in seen:
            seen.add(g.upper())
            clean.append(g)

    # Prioritize marker preview first, then module genes.
    clean = clean[:MAX_GENES_PER_CLUSTER]

    return [{"Gene": g, "Gene_Source": source.get(g.upper(), "")} for g in clean]


def _make_cluster_boxplot(melted: pd.DataFrame, genes: list[str], cluster: str, out_path: Path) -> None:
    if melted.empty or not genes:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(8, 1.15 * len(genes)), 5.8))
    sns.boxplot(
        data=melted,
        x="Gene",
        y="Expression",
        hue="Group",
        hue_order=[f"Cluster {cluster}", "Other Cells"],
        order=genes,
        showfliers=False,
    )
    plt.title(f"Cluster {cluster} specificity")
    plt.ylabel("Log-normalized expression")
    plt.xlabel("")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close()


def main() -> None:
    print("--- 06: HARMONY TOP5 MULTI-CLUSTER SPECIFICITY VALIDATION ---")

    adata0 = sc.read_h5ad(DATA_PATH)
    adata0.obs_names = adata0.obs_names.astype(str)
    adata0.var_names = adata0.var_names.astype(str)
    adata0.var_names_make_unique()

    adata = _copy_with_lognorm_X(adata0)
    adata = _ensure_labels(adata, LABELS_PATH)

    required = [LABELS_PATH, RANK_PATH, DRUG_MASTER_PATH]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required Harmony multicluster specificity input(s):\n  " + "\n  ".join(missing))
    if "harmony" not in str(RANK_PATH).lower():
        raise ValueError("This Harmony specificity script must use Harmony-specific inputs.")

    rank = _safe_read_csv(RANK_PATH)
    top = _top_clusters(rank)

    tissue_col = _find_col(adata, TISSUE_COL_CANDIDATES)
    drug_counts = _load_drug_counts(DRUG_MASTER_PATH)

    print("Top clusters to validate:")
    cols = [c for c in ["rank", "cluster", "top_annotation", "dominant_tissue", "immune_pain_hub_score"] if c in top.columns]
    print(top[cols].to_string(index=False))

    all_rows = []
    mean_rows = []
    cluster_summary = []

    for _, row in top.iterrows():
        cluster = str(row["cluster"])
        cluster_mask = (adata.obs[GENO_LABEL_COL].astype(str) == cluster).to_numpy()
        other_mask = ~cluster_mask

        if cluster_mask.sum() == 0:
            print(f"   ! Cluster {cluster} has no cells; skipping.")
            continue

        gene_panel = _cluster_gene_panel(row, adata)
        if len(gene_panel) < MIN_GENES_REQUIRED:
            print(f"   ! Cluster {cluster} has too few genes present; skipping.")
            continue

        box_rows = []
        genes_for_plot = []

        for gp in gene_panel:
            gene = gp["Gene"]
            vals = _dense_gene(adata, gene)
            h = vals[cluster_mask]
            o = vals[other_mask]

            try:
                _, pval = mannwhitneyu(h, o, alternative="two-sided")
            except Exception:
                pval = np.nan

            hs, os = _stats(h), _stats(o)
            delta_mean = hs["mean"] - os["mean"]
            delta_pct = hs["pct_expr"] - os["pct_expr"]

            drug_key = (cluster, gene)
            drug_count = int(drug_counts.get(drug_key, drug_counts.get(gene, 0)))

            record = {
                "Cluster": cluster,
                "Cluster_Rank": int(row.get("rank", 0)),
                "Cluster_Annotation": row.get("top_annotation", ""),
                "Dominant_Tissue": row.get("dominant_tissue", ""),
                "Cluster_Hub_Score": row.get("immune_pain_hub_score", np.nan),
                "Gene": gene,
                "Gene_Source": gp["Gene_Source"],
                "n_cluster": int(cluster_mask.sum()),
                "n_other": int(other_mask.sum()),
                "cluster_mean": hs["mean"],
                "other_mean": os["mean"],
                "delta_mean": delta_mean,
                "cluster_median": hs["median"],
                "other_median": os["median"],
                "cluster_pct_expr": hs["pct_expr"],
                "other_pct_expr": os["pct_expr"],
                "delta_pct_expr": delta_pct,
                "mannwhitney_pval_descriptive_cell_level": pval,
                "drug_count": drug_count,
                "inference_note": "Descriptive cell-level test only; use Script 04 donor-aware pseudobulk for inferential claims.",
                "nerve_capture_caveat": NERVE_CAPTURE_CAVEAT if gene in {"TRPV1", "UCHL1", "TAC1", "CALCA", "CALCB", "NTRK1"} else "",
            }
            all_rows.append(record)
            mean_rows.append({
                "Cluster": cluster,
                "Gene": gene,
                "Cluster_Mean": hs["mean"],
                "Other_Mean": os["mean"],
                "Delta_Mean": delta_mean,
            })

            box_rows.append(pd.DataFrame({"Expression": h, "Group": f"Cluster {cluster}", "Gene": gene}))
            box_rows.append(pd.DataFrame({"Expression": o, "Group": "Other Cells", "Gene": gene}))
            genes_for_plot.append(gene)

        melted = pd.concat(box_rows, ignore_index=True) if box_rows else pd.DataFrame()
        _make_cluster_boxplot(
            melted,
            genes_for_plot,
            cluster,
            OUT_BOXPLOT_DIR / f"06_endo_cluster_{cluster}_specificity_boxplot_harmony.png",
        )

        cluster_summary.append({
            "Cluster": cluster,
            "Cluster_Rank": int(row.get("rank", 0)),
            "Cluster_Annotation": row.get("top_annotation", ""),
            "Dominant_Tissue": row.get("dominant_tissue", ""),
            "Cluster_Hub_Score": row.get("immune_pain_hub_score", np.nan),
            "n_cluster_cells": int(cluster_mask.sum()),
            "n_genes_tested": len(gene_panel),
            "n_genes_delta_mean_positive": int(sum(r["delta_mean"] > 0 for r in all_rows if r["Cluster"] == cluster)),
            "top_positive_genes": "",
        })

    summary = pd.DataFrame(all_rows)
    if summary.empty:
        raise ValueError("No specificity rows generated.")

    # Multiple-testing correction within this descriptive cell-level analysis.
    summary["mannwhitney_padj_descriptive_cell_level"] = multipletests(
        summary["mannwhitney_pval_descriptive_cell_level"].fillna(1.0),
        method="fdr_bh",
    )[1]

    summary = summary.sort_values(["Cluster_Rank", "delta_mean"], ascending=[True, False])
    summary.to_csv(OUT_SUMMARY, index=False)

    means = pd.DataFrame(mean_rows)
    means.to_csv(OUT_MEANS, index=False)

    # Fill top positive genes in cluster summary.
    cs = pd.DataFrame(cluster_summary)
    top_gene_map = (
        summary[summary["delta_mean"] > 0]
        .sort_values(["Cluster_Rank", "delta_mean"], ascending=[True, False])
        .groupby("Cluster")["Gene"]
        .apply(lambda x: ";".join(x.astype(str).head(10)))
        .to_dict()
    )
    cs["top_positive_genes"] = cs["Cluster"].map(lambda c: top_gene_map.get(str(c), ""))
    cs.to_csv(OUT_CLUSTER_SUMMARY, index=False)

    # Heatmap of delta mean expression.
    heat = summary.pivot_table(index="Gene", columns="Cluster", values="delta_mean", aggfunc="max", fill_value=0.0)
    # Keep genes with largest absolute delta across clusters.
    heat["absmax"] = heat.abs().max(axis=1)
    heat = heat.sort_values("absmax", ascending=False).drop(columns="absmax").head(45)
    if not heat.empty:
        plt.figure(figsize=(max(6, 1.1 * heat.shape[1] + 3), max(7, 0.32 * heat.shape[0] + 2)))
        sns.heatmap(heat, center=0, cmap="RdBu_r", linewidths=0.3, linecolor="white")
        plt.title("Multi-cluster specificity: delta mean expression")
        plt.xlabel("Cluster")
        plt.ylabel("Gene")
        plt.tight_layout()
        plt.savefig(OUT_HEATMAP, dpi=300, bbox_inches="tight")
        plt.close()

    print("Saved:")
    print(f"  {OUT_SUMMARY}")
    print(f"  {OUT_MEANS}")
    print(f"  {OUT_CLUSTER_SUMMARY}")
    print(f"  {OUT_HEATMAP}")
    print(f"  {OUT_BOXPLOT_DIR}")
    print("--- DONE ---")


if __name__ == "__main__":
    main()
