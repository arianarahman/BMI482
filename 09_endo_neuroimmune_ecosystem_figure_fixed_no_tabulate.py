#!/usr/bin/env python
# 09_endo_neuroimmune_ecosystem_figure.py
#
# PIPELINE STAGE:
# Endometriosis — integrated neuroimmune lesion ecosystem figure
#
# Purpose:
#   Build a manuscript-ready systems-biology figure from the Scanorama discovery
#   and Harmony validation outputs.
#
# Why one script, not two:
#   The biological claim is cross-method convergence. This script summarizes both
#   embeddings side-by-side and highlights the recurrent fibroblast–myeloid–
#   mural/perivascular lesion niche.
#
# Inputs:
#   ./results/endo/tables/03_endo_resistance_cluster_ranking_scanorama.csv
#   ./results/endo/tables/03_endo_resistance_cluster_ranking_harmony.csv
#   ./results/endo/tables/05_endo_multicluster_cluster_summary_scanorama.csv
#   ./results/endo/tables/05_endo_multicluster_cluster_summary_harmony.csv
#   ./results/endo/tables/07_endo_tcell_suppression_summary_scanorama.csv
#   ./results/endo/tables/07_endo_tcell_suppression_summary_harmony.csv
#   ./results/endo/tables/07_endo_neuroimmune_pain_summary_scanorama.csv
#   ./results/endo/tables/07_endo_neuroimmune_pain_summary_harmony.csv
#   ./results/endo/tables/07_endo_pge2_mediator_axis_summary_scanorama.csv
#   ./results/endo/tables/07_endo_pge2_mediator_axis_summary_harmony.csv
#
# Outputs:
#   ./results/endo/figures/09_endo_neuroimmune_ecosystem_model.png
#   ./results/endo/figures/09_endo_top5_cluster_concordance.png
#   ./results/endo/tables/09_endo_ecosystem_model_summary.csv
#   ./results/endo/tables/09_endo_ecosystem_model_summary.md

from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

TABLE_DIR = Path("./results/endo/tables")
FIG_DIR = Path("./results/endo/figures")
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TOP_N = 5

SCAN_RANK = TABLE_DIR / "03_endo_resistance_cluster_ranking_scanorama.csv"
HARM_RANK = TABLE_DIR / "03_endo_resistance_cluster_ranking_harmony.csv"

SCAN_DRUG_SUM = TABLE_DIR / "05_endo_multicluster_cluster_summary_scanorama.csv"
HARM_DRUG_SUM = TABLE_DIR / "05_endo_multicluster_cluster_summary_harmony.csv"

SCAN_TCELL = TABLE_DIR / "07_endo_tcell_suppression_summary_scanorama.csv"
HARM_TCELL = TABLE_DIR / "07_endo_tcell_suppression_summary_harmony.csv"
SCAN_NEURO = TABLE_DIR / "07_endo_neuroimmune_pain_summary_scanorama.csv"
HARM_NEURO = TABLE_DIR / "07_endo_neuroimmune_pain_summary_harmony.csv"
SCAN_PGE2 = TABLE_DIR / "07_endo_pge2_mediator_axis_summary_scanorama.csv"
HARM_PGE2 = TABLE_DIR / "07_endo_pge2_mediator_axis_summary_harmony.csv"

OUT_MODEL = FIG_DIR / "09_endo_neuroimmune_ecosystem_model.png"
OUT_CONCORDANCE = FIG_DIR / "09_endo_top5_cluster_concordance.png"
OUT_SUMMARY = TABLE_DIR / "09_endo_ecosystem_model_summary.csv"
OUT_MD = TABLE_DIR / "09_endo_ecosystem_model_summary.md"


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _top5(path: Path, method: str) -> pd.DataFrame:
    df = _read(path)
    if df.empty:
        raise FileNotFoundError(f"Missing or empty ranking file: {path}")
    if "rank" in df.columns:
        df = df.sort_values("rank")
    else:
        df = df.sort_values("immune_pain_hub_score", ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
    df = df.head(TOP_N).copy()
    df["method"] = method
    df["cluster"] = df["cluster"].astype(str)
    return df


def _compartment(annotation: str) -> str:
    a = str(annotation).lower()
    if "myeloid" in a or "macrophage" in a or "monocyte" in a:
        return "Myeloid tolerance"
    if "mural" in a or "perivascular" in a or "endothelial" in a:
        return "Mural/perivascular"
    if "fibro" in a or "stromal" in a:
        return "Fibroblast remodeling"
    if "t" in a and "lymph" in a:
        return "T/NK lymphoid"
    if "epithelial" in a:
        return "Epithelial"
    return "Other"


def _axis_strength(df: pd.DataFrame, axis_col: str, score_col: str, terms: list[str]) -> float:
    if df.empty or axis_col not in df.columns or score_col not in df.columns:
        return 0.0
    d = df.copy()
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce").fillna(0)
    mask = np.zeros(len(d), dtype=bool)
    for t in terms:
        mask |= d[axis_col].astype(str).str.contains(t, case=False, na=False).values
    return float(d.loc[mask, score_col].sum())


def _communication_summary(method: str) -> dict:
    if method == "Scanorama":
        tcell, neuro, pge2 = _read(SCAN_TCELL), _read(SCAN_NEURO), _read(SCAN_PGE2)
    else:
        tcell, neuro, pge2 = _read(HARM_TCELL), _read(HARM_NEURO), _read(HARM_PGE2)

    return {
        "method": method,
        "CXCL12_CXCR4_tcell_score": _axis_strength(tcell, "axis", "communication_score", ["CXCL12"]),
        "SPP1_CD44_tcell_score": _axis_strength(tcell, "axis", "communication_score", ["SPP1"]),
        "TGFB_tcell_score": _axis_strength(tcell, "axis", "communication_score", ["TGFB"]),
        "CGRP_RAMP1_neuro_score": _axis_strength(neuro, "axis", "communication_score", ["CGRP", "CALCRL", "RAMP1"]),
        "NGF_NTRK1_neuro_score": _axis_strength(neuro, "axis", "communication_score", ["NGF"]),
        "PGE2_mediator_score": float(pd.to_numeric(pge2.get("mediator_axis_score", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if not pge2.empty else 0.0,
        "tcell_rows": len(tcell),
        "neuro_rows": len(neuro),
        "pge2_rows": len(pge2),
    }


def _box(ax, xy, w, h, title, lines, face="#F5F5F5", edge="#333333"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.025,rounding_size=0.04",
        linewidth=1.6,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=12, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + 0.04, y + h - 0.15 - i * 0.055, line, ha="left", va="top", fontsize=9)
    return patch


def _arrow(ax, start, end, label="", rad=0.0):
    arr = FancyArrowPatch(
        start, end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=1.6,
        color="#333333",
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + 0.03, label, ha="center", va="center", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))


def _draw_model(top: pd.DataFrame, comm: pd.DataFrame) -> None:
    # Extract top cluster IDs for label.
    def top_cluster(method, comp):
        d = top[(top["method"] == method) & (top["compartment"] == comp)].sort_values("rank")
        return ", ".join(d["cluster"].astype(str).head(3).tolist()) if not d.empty else "—"

    scan_fib = top_cluster("Scanorama", "Fibroblast remodeling")
    harm_fib = top_cluster("Harmony", "Fibroblast remodeling")
    scan_my = top_cluster("Scanorama", "Myeloid tolerance")
    harm_my = top_cluster("Harmony", "Myeloid tolerance")
    scan_vas = top_cluster("Scanorama", "Mural/perivascular")
    harm_vas = top_cluster("Harmony", "Mural/perivascular")

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Endometriosis neuroimmune lesion ecosystem",
            ha="center", va="center", fontsize=18, fontweight="bold")
    ax.text(0.5, 0.92, "Cross-method convergence from Scanorama discovery and Harmony validation",
            ha="center", va="center", fontsize=11)

    _box(ax, (0.06, 0.58), 0.28, 0.25, "Fibroblast remodeling hub", [
        f"Scanorama: {scan_fib}",
        f"Harmony: {harm_fib}",
        "CXCL12+ fibrotic scaffold",
        "COL1A1/COL1A2/DCN/CCDC80",
        "Targets: CXCL12/CXCR4, TGFB, ECM"
    ], face="#FFF3E0")

    _box(ax, (0.38, 0.58), 0.25, 0.25, "Cytotoxic T-cell compartment", [
        "Receiver of suppressive axes",
        "CXCR4+ immune positioning",
        "Suppression/exclusion hypothesis",
        "Validate with mIF/spatial proximity"
    ], face="#E3F2FD")

    _box(ax, (0.70, 0.58), 0.25, 0.25, "Myeloid tolerance hub", [
        f"Scanorama: {scan_my}",
        f"Harmony: {harm_my}",
        "Macrophage repair/tolerance state",
        "MERTK/AXL/GAS6, SPP1/CD44",
        "Targets: CSF1R, TAM receptors"
    ], face="#E8F5E9")

    _box(ax, (0.08, 0.20), 0.28, 0.24, "Neuroimmune pain module", [
        "CGRP/RAMP1, NGF/NTRK1",
        "TAC1/TACR1, IL1B/TNF axes",
        "Links immune-stromal niche to pain",
        "10x caveat: nerves under-captured"
    ], face="#F3E5F5")

    _box(ax, (0.41, 0.20), 0.23, 0.24, "Mural/perivascular support", [
        f"Scanorama: {scan_vas}",
        f"Harmony: {harm_vas}",
        "Vessel stabilization/remodeling",
        "PDGFRB, ACTA2, RGS5, NOTCH3",
        "Targets: PDGFRB/VEGF axis"
    ], face="#E0F7FA")

    _box(ax, (0.70, 0.20), 0.25, 0.24, "Drug discovery model", [
        "Main model: top 5 clusters",
        "Anchor: primary fibroblast hub",
        "Compartment-specific targets",
        "All-cluster screen: supplement"
    ], face="#FBE9E7")

    _arrow(ax, (0.34, 0.70), (0.38, 0.70), "CXCL12→CXCR4")
    _arrow(ax, (0.63, 0.70), (0.70, 0.70), "SPP1/CD44, TGFB", rad=0.05)
    _arrow(ax, (0.82, 0.58), (0.52, 0.44), "CGRP/RAMP1")
    _arrow(ax, (0.22, 0.58), (0.22, 0.44), "NGF/TAC1/CGRP")
    _arrow(ax, (0.50, 0.44), (0.50, 0.58), "angiogenic support")
    _arrow(ax, (0.64, 0.32), (0.70, 0.32), "prioritized targets")

    # Mini method summary
    comm = comm.set_index("method")
    txt = []
    for method in ["Scanorama", "Harmony"]:
        if method in comm.index:
            row = comm.loc[method]
            txt.append(f"{method}: CXCL12/CXCR4={row['CXCL12_CXCR4_tcell_score']:.3g}; "
                       f"CGRP/RAMP1={row['CGRP_RAMP1_neuro_score']:.3g}; "
                       f"PGE2={row['PGE2_mediator_score']:.3g}")
    ax.text(0.5, 0.06, "\n".join(txt), ha="center", va="center", fontsize=9,
            bbox=dict(facecolor="#FAFAFA", edgecolor="#BBBBBB", boxstyle="round,pad=0.4"))

    plt.tight_layout()
    plt.savefig(OUT_MODEL, dpi=320, bbox_inches="tight")
    plt.close()


def _draw_concordance(top: pd.DataFrame) -> None:
    d = top.copy()
    d["label"] = d["method"] + " C" + d["cluster"].astype(str)
    d["score"] = pd.to_numeric(d["immune_pain_hub_score"], errors="coerce").fillna(0)
    d = d.sort_values(["method", "rank"])

    colors = {
        "Fibroblast remodeling": "#F57C00",
        "Myeloid tolerance": "#43A047",
        "Mural/perivascular": "#00ACC1",
        "T/NK lymphoid": "#1E88E5",
        "Epithelial": "#8E24AA",
        "Other": "#757575",
    }

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(d))
    ax.bar(x, d["score"], color=[colors.get(c, "#757575") for c in d["compartment"]])
    ax.set_xticks(x)
    ax.set_xticklabels(d["label"], rotation=45, ha="right")
    ax.set_ylabel("immune_pain_hub_score")
    ax.set_title("Top-five niche concordance across embeddings", fontsize=14, fontweight="bold")
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(i, r["score"] + 0.015, str(r["top_annotation"]), ha="center", va="bottom", rotation=80, fontsize=7)

    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for k, v in colors.items()]
    ax.legend(handles, list(colors.keys()), bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_CONCORDANCE, dpi=320, bbox_inches="tight")
    plt.close()



def _df_to_markdown_simple(df: pd.DataFrame) -> str:
    """Small markdown-table writer that avoids pandas.to_markdown/tabulate dependency."""
    if df is None or df.empty:
        return "_No rows available._"
    d = df.copy()
    d = d.fillna("")
    cols = list(d.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in d.iterrows():
        vals = [str(row[c]).replace("\n", " ").replace("|", "/") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)

def main() -> None:
    print("--- 09: ENDO NEUROIMMUNE ECOSYSTEM FIGURE ---")
    scan = _top5(SCAN_RANK, "Scanorama")
    harm = _top5(HARM_RANK, "Harmony")
    top = pd.concat([scan, harm], ignore_index=True)
    top["compartment"] = top["top_annotation"].map(_compartment)

    comm = pd.DataFrame([_communication_summary("Scanorama"), _communication_summary("Harmony")])

    # Merge simple drug summary when present.
    drug_rows = []
    for method, path in [("Scanorama", SCAN_DRUG_SUM), ("Harmony", HARM_DRUG_SUM)]:
        df = _read(path)
        if not df.empty:
            df["method"] = method
            drug_rows.append(df)
    drug = pd.concat(drug_rows, ignore_index=True) if drug_rows else pd.DataFrame()

    # Make cluster IDs comparable across tables. Ranking tables often read cluster as
    # string, while drug-summary tables may read Cluster as int64.
    top["cluster"] = top["cluster"].astype(str)
    if not drug.empty and "Cluster" in drug.columns:
        drug["Cluster"] = drug["Cluster"].astype(str)

    summary = top.merge(
        drug[[c for c in ["method", "Cluster", "N_Genes_With_Drugs", "N_Genes_With_Approved_Drugs", "Top_Therapeutic_Tracks", "Top_Tier1_Genes", "Top_Druggable_Genes"] if c in drug.columns]].rename(columns={"Cluster": "cluster"}),
        on=["method", "cluster"],
        how="left",
    ) if not drug.empty else top.copy()

    summary.to_csv(OUT_SUMMARY, index=False)

    _draw_concordance(top)
    _draw_model(top, comm)

    md = [
        "# Endometriosis neuroimmune ecosystem model",
        "",
        "## Main conclusion",
        "Scanorama discovery and Harmony validation converge on a recurrent top-five lesion niche composed of fibroblast remodeling, myeloid tolerance, and mural/perivascular support compartments.",
        "",
        "## Top-five clusters",
        _df_to_markdown_simple(summary[["method", "rank", "cluster", "top_annotation", "dominant_tissue", "immune_pain_hub_score", "compartment"]]),
        "",
        "## Communication summary",
        _df_to_markdown_simple(comm),
        "",
        "## Interpretation",
        "The model supports a CXCL12-positive fibrotic fibroblast hub that may shape CXCR4-positive immune-cell positioning, accompanied by macrophage-tolerance/efferocytosis programs and vascular remodeling. Neuroimmune axes such as CGRP/RAMP1, NGF/NTRK1, TAC1/TACR1, IL1B, TNF, and PGE2 are interpreted as lesion-environment pain-supportive signals rather than direct nerve-cell capture.",
    ]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    print(f"Saved model figure: {OUT_MODEL}")
    print(f"Saved concordance figure: {OUT_CONCORDANCE}")
    print(f"Saved summary: {OUT_SUMMARY}")
    print(f"Saved markdown: {OUT_MD}")
    print("--- DONE ---")


if __name__ == "__main__":
    main()
