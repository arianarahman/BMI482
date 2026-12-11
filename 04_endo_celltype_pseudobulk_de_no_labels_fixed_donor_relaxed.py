"""
SCRIPT: 04_endo_celltype_pseudobulk_de.py
PIPELINE STAGE: Endometriosis — donor-aware, method-independent pseudobulk differential expression

v4 changes
----------
- Uses ``layers['counts']`` for pseudobulk. It no longer treats ``adata.raw`` as counts.
- Adaptive gene filter: genes must be detected in max(2, 20% of pseudobulk samples).
- Fallback method is correctly labeled as pseudobulk Mann-Whitney or paired Wilcoxon,
  not "edgeR-equivalent".
- Attempts donor-adjusted pydeseq2 when paired donor structure is adequate.
- No Scanorama/Harmony cluster labels are used; validation is based on donor, tissue, and cell type.
- Exports both strict significant genes and relaxed donor-aware support genes.
- Always exports neuroimmune genes of interest when present in the tested gene set.

Outputs
-------
../results/endo/pseudobulk/de_<comparison>_<celltype>.csv
../results/endo/pseudobulk/04_endo_pseudobulk_summary.csv
../results/endo/pseudobulk/04_endo_pseudobulk_top_genes.csv
../results/endo/pseudobulk/04_endo_pseudobulk_neuroimmune_genes.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import seaborn as sns
from scipy.stats import mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")
OUT_DIR = Path("./results/endo/pseudobulk")
FIG_DIR = Path("./results/endo/figures")
for p in [OUT_DIR, FIG_DIR]:
    p.mkdir(parents=True, exist_ok=True)

TISSUE_COL = "sample_type_rename"
DONOR_COL = "PID"
CELLTYPE_COL = "celltype"
TISSUE_COL_CANDIDATES = ["sample_type_rename", "tissue_type", "tissue", "lesion_type", "sample_type", "condition", "group"]
DONOR_COL_CANDIDATES = ["PID", "pid", "donor_id", "DonorID", "donor", "patient", "patient_id", "subject_id", "individual", "sample_id", "orig.ident"]
CELLTYPE_COL_CANDIDATES = ["celltype", "cell_type", "CellType", "cell_type_fine", "annotation", "annot", "label", "author_annotation", "major_cell_type"]

COMPARISONS = [
    ("EcP", "Ctrl", "EcP_vs_Ctrl"),
    ("EcO", "Ctrl", "EcO_vs_Ctrl"),
    ("EuE", "Ctrl", "EuE_vs_Ctrl"),
    ("EcP", "EuE", "EcP_vs_EuE"),
    ("EcO", "EuE", "EcO_vs_EuE"),
    ("EcP", "EcO", "EcP_vs_EcO"),
    ("EcPA", "Ctrl", "EcPA_vs_Ctrl"),
]

CELLTYPE_KEYWORDS: Dict[str, List[str]] = {
    "Macrophage_Myeloid": ["macrophage", "myeloid", "monocyte", "mono", "dc", "dendritic"],
    "Stromal_Fibroblast": ["stromal", "fibroblast", "stroma", "fib", "mesenchymal"],
    "Perivascular_Endo": ["perivascular", "endothelial", "mural", "pericyte", "rgs5", "vascular"],
    "Epithelial": ["epithelial", "epithelium", "epi", "glandular"],
    "T_Cell_NK": ["t cell", "t-cell", "tcell", "cd8", "cd4", "nk cell", "nk-cell", "lymphocyte"],
}

MIN_DONORS_PER_GROUP = 2
MIN_CELLS_PER_DONOR = 5
MIN_PSEUDOBULK_SAMPLES_EXPRESSED_FRACTION = 0.20
LFC_THRESHOLD = 0.5
PADJ_THRESHOLD = 0.05
RELAXED_LFC_THRESHOLD = 0.25
RELAXED_PADJ_THRESHOLD = 0.10
TOP_N_GENES = 20
USE_PYDESEQ2 = True

NEUROIMMUNE_GENES_OF_INTEREST = [
    "TAC1", "TACR1", "CALCA", "CALCB", "RAMP1", "CALCRL", "NGF", "NTRK1", "NGFR",
    "BDNF", "NTRK2", "IGF1", "IGF1R", "PTGS2", "PTGES", "PTGER2", "PTGER4",
    "TRPV1", "UCHL1", "TUBB3", "IL1B", "IL1R1", "TNF", "TNFRSF1A",
    "MERTK", "AXL", "GAS6", "MFGE8", "SPP1", "TGFB1", "IL10", "VEGFA",
]
NEUROIMMUNE_CAVEAT = (
    "Neuroimmune genes are interpreted as lesion neuroimmune-supportive signals. "
    "Dissociated 10x scRNA-seq may under-capture sensory neurons/nerve fibers; "
    "spatial transcriptomics or multiplex immunofluorescence is required for nerve-specific claims."
)


def _find_col(adata, candidates):
    lower = {c.lower(): c for c in adata.obs.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for c in adata.obs.columns:
        for cand in candidates:
            if cand.lower() in c.lower():
                return c
    return None


def _counts_adata(adata: sc.AnnData) -> sc.AnnData:
    out = adata.copy()
    if "counts" in out.layers:
        out.X = out.layers["counts"].copy()
        print("   > Using layers['counts'] for pseudobulk.")
    else:
        print("   ! WARNING: layers['counts'] missing; using adata.X. Ensure it contains raw counts.")
    return out


def _get_celltype_mask(adata, ct_col, keywords):
    ann = adata.obs[ct_col].astype(str).str.lower()
    mask = np.zeros(adata.n_obs, dtype=bool)
    for kw in keywords:
        mask |= ann.str.contains(kw, regex=False).values
    return mask


def _pseudobulk_counts(adata, donor_col, tissue_col, ct_mask):
    sub = adata[ct_mask].copy()
    donors = sub.obs[donor_col].astype(str).values
    tissues = sub.obs[tissue_col].astype(str).values
    keys = list(dict.fromkeys(zip(donors, tissues)))
    rows, meta = [], []
    for donor, tissue in keys:
        mask = (donors == donor) & (tissues == tissue)
        if mask.sum() < MIN_CELLS_PER_DONOR:
            continue
        X = sub[mask].X
        counts = np.asarray(X.sum(axis=0)).ravel() if sp.issparse(X) else np.asarray(X).sum(axis=0).ravel()
        rows.append(counts)
        meta.append({"pseudobulk_id": f"{donor}__{tissue}", "donor": donor, "tissue_type": tissue, "n_cells": int(mask.sum())})
    if not rows:
        return None, None
    pb = pd.DataFrame(np.vstack(rows), index=[m["pseudobulk_id"] for m in meta], columns=adata.var_names.astype(str))
    md = pd.DataFrame(meta).set_index("pseudobulk_id")
    return pb, md


def _filter_genes_adaptive(pb_df):
    min_samples = max(2, int(np.ceil(MIN_PSEUDOBULK_SAMPLES_EXPRESSED_FRACTION * pb_df.shape[0])))
    expressed = (pb_df > 0).sum(axis=0)
    return pb_df.loc[:, expressed >= min_samples], min_samples


def _has_paired_design(meta, group_A, group_B) -> Tuple[bool, int]:
    sub = meta[meta["tissue_type"].isin([group_A, group_B])].copy()
    donors_a = set(sub.loc[sub["tissue_type"] == group_A, "donor"])
    donors_b = set(sub.loc[sub["tissue_type"] == group_B, "donor"])
    overlap = donors_a & donors_b
    return len(overlap) >= MIN_DONORS_PER_GROUP, len(overlap)


def _run_pydeseq2(pb_df, meta_df, group_A, group_B):
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
    except ImportError:
        return None, "pydeseq2_unavailable"

    meta = meta_df.copy()
    meta = meta[meta["tissue_type"].isin([group_A, group_B])].copy()
    if meta.empty:
        return None, "pydeseq2_no_samples"
    meta["condition"] = np.where(meta["tissue_type"] == group_A, "A", "B")
    n_A = int((meta["condition"] == "A").sum())
    n_B = int((meta["condition"] == "B").sum())
    if n_A < MIN_DONORS_PER_GROUP or n_B < MIN_DONORS_PER_GROUP:
        return None, "pydeseq2_insufficient_donors"

    counts = pb_df.loc[meta.index].round().astype(int)
    paired, n_paired = _has_paired_design(meta, group_A, group_B)
    design_cols = ["condition"]
    method = "pydeseq2_condition_only"
    if paired and meta["donor"].nunique() < (meta.shape[0] - 1):
        # Try donor-adjusted model when enough degrees of freedom exist.
        design_cols = ["donor", "condition"]
        method = f"pydeseq2_donor_adjusted_{n_paired}_paired_donors"
    try:
        dds = DeseqDataSet(counts=counts, metadata=meta[design_cols], design_factors=design_cols, quiet=True)
        dds.deseq2()
        stat = DeseqStats(dds, contrast=["condition", "A", "B"], quiet=True)
        stat.summary()
        res = stat.results_df.copy()
        res.index.name = "gene"
        res = res.reset_index()
        res["n_donors_A"] = n_A; res["n_donors_B"] = n_B
        res["n_cells_A"] = int(meta.loc[meta["condition"] == "A", "n_cells"].sum())
        res["n_cells_B"] = int(meta.loc[meta["condition"] == "B", "n_cells"].sum())
        res["paired_donors"] = n_paired
        return res, method
    except Exception as e:
        print(f"        pydeseq2 failed ({method}): {e}")
        return None, "pydeseq2_failed"


def _log_cpm(pb_df):
    df = pb_df.astype(float)
    lib = df.sum(axis=1).replace(0, np.nan)
    return np.log2(df.div(lib, axis=0) * 1e6 + 1.0)


def _run_pseudobulk_fallback(pb_df, meta_df, group_A, group_B):
    meta = meta_df[meta_df["tissue_type"].isin([group_A, group_B])].copy()
    if meta.empty:
        return None, "pseudobulk_no_samples"
    idx_A = meta.index[meta["tissue_type"] == group_A].tolist()
    idx_B = meta.index[meta["tissue_type"] == group_B].tolist()
    if len(idx_A) < MIN_DONORS_PER_GROUP or len(idx_B) < MIN_DONORS_PER_GROUP:
        return None, "pseudobulk_insufficient_donors"

    x = _log_cpm(pb_df.loc[meta.index])
    paired, n_paired = _has_paired_design(meta, group_A, group_B)
    rows = []
    if paired:
        donors = sorted(set(meta.loc[idx_A, "donor"]) & set(meta.loc[idx_B, "donor"]))
        a_ids = [meta.index[(meta["donor"] == d) & (meta["tissue_type"] == group_A)][0] for d in donors]
        b_ids = [meta.index[(meta["donor"] == d) & (meta["tissue_type"] == group_B)][0] for d in donors]
        for gene in x.columns:
            va, vb = x.loc[a_ids, gene].values, x.loc[b_ids, gene].values
            try:
                _, p = wilcoxon(va, vb, zero_method="wilcox", correction=False, alternative="two-sided")
            except Exception:
                p = np.nan
            rows.append({"gene": gene, "log2FoldChange": float(np.mean(va - vb)), "baseMean": float(np.mean(x[gene])), "pvalue": p,
                         "n_donors_A": len(idx_A), "n_donors_B": len(idx_B), "n_cells_A": int(meta.loc[idx_A, "n_cells"].sum()),
                         "n_cells_B": int(meta.loc[idx_B, "n_cells"].sum()), "paired_donors": n_paired})
        method = "pseudobulk_paired_wilcoxon_logCPM"
    else:
        for gene in x.columns:
            va, vb = x.loc[idx_A, gene].values, x.loc[idx_B, gene].values
            try:
                _, p = mannwhitneyu(va, vb, alternative="two-sided")
            except Exception:
                p = np.nan
            rows.append({"gene": gene, "log2FoldChange": float(np.mean(va) - np.mean(vb)), "baseMean": float(np.mean(x[gene])), "pvalue": p,
                         "n_donors_A": len(idx_A), "n_donors_B": len(idx_B), "n_cells_A": int(meta.loc[idx_A, "n_cells"].sum()),
                         "n_cells_B": int(meta.loc[idx_B, "n_cells"].sum()), "paired_donors": 0})
        method = "pseudobulk_mannwhitney_logCPM"
    res = pd.DataFrame(rows)
    if res.empty:
        return None, method
    _, padj, _, _ = multipletests(res["pvalue"].fillna(1.0), method="fdr_bh")
    res["padj"] = padj
    res["stat"] = np.nan
    res["lfcSE"] = np.nan
    return res, method


def _run_de(pb_df, meta_df, group_A, group_B):
    if USE_PYDESEQ2:
        res, method = _run_pydeseq2(pb_df, meta_df, group_A, group_B)
        if res is not None:
            return res, method
    return _run_pseudobulk_fallback(pb_df, meta_df, group_A, group_B)


def _plot_volcano(res_df, title, out_path):
    if res_df is None or res_df.empty:
        return
    df = res_df.copy()
    df["padj"] = pd.to_numeric(df.get("padj", 1), errors="coerce").fillna(1)
    df["log2FoldChange"] = pd.to_numeric(df.get("log2FoldChange", 0), errors="coerce").fillna(0)
    df["minus_log10_padj"] = -np.log10(df["padj"].clip(lower=1e-300))
    colors = np.where((df["padj"] < PADJ_THRESHOLD) & (df["log2FoldChange"].abs() >= LFC_THRESHOLD),
                      np.where(df["log2FoldChange"] > 0, "#B71C1C", "#1565C0"), "#B0BEC5")
    plt.figure(figsize=(7, 5))
    plt.scatter(df["log2FoldChange"], df["minus_log10_padj"], c=colors, s=6, linewidths=0, alpha=0.7, rasterized=True)
    plt.axhline(-np.log10(PADJ_THRESHOLD), color="gray", lw=0.8, ls="--")
    plt.axvline(LFC_THRESHOLD, color="gray", lw=0.8, ls="--")
    plt.axvline(-LFC_THRESHOLD, color="gray", lw=0.8, ls="--")
    top = df[df["padj"] < PADJ_THRESHOLD].nlargest(8, "minus_log10_padj")
    for _, r in top.iterrows():
        plt.text(r["log2FoldChange"], r["minus_log10_padj"] + 0.2, str(r["gene"]), fontsize=7, ha="center")
    plt.xlabel("log2 fold change (group A vs B)")
    plt.ylabel("-log10 adjusted p-value")
    plt.title(title, fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _extract_neuro_rows(res, comparison, cell_type, method):
    if res is None or res.empty:
        return []
    rows = []
    rmap = {str(g): i for i, g in enumerate(res["gene"].astype(str))}
    for gene in NEUROIMMUNE_GENES_OF_INTEREST:
        if gene not in rmap:
            continue
        r = res.iloc[rmap[gene]]
        rows.append({"gene": gene, "comparison": comparison, "cell_type": cell_type,
                     "log2FoldChange": float(r.get("log2FoldChange", np.nan)), "padj": float(r.get("padj", np.nan)),
                     "n_donors_A": int(r.get("n_donors_A", 0)), "n_donors_B": int(r.get("n_donors_B", 0)),
                     "paired_donors": int(r.get("paired_donors", 0)), "de_method": method,
                     "interpretation_caveat": NEUROIMMUNE_CAVEAT})
    return rows


def main() -> None:
    print("--- 04: DONOR-AWARE PSEUDOBULK DE v4 NO LABELS / FIXED DONOR / RELAXED SUPPORT ---")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data: {DATA_PATH}")
    adata = sc.read_h5ad(DATA_PATH)
    adata.obs_names = adata.obs_names.astype(str)
    adata.var_names = adata.var_names.astype(str)
    adata.var_names_make_unique()
    adata = _counts_adata(adata)

    # Resolve metadata columns carefully. Tissue and donor must not be the same column.
    tissue_col = TISSUE_COL if TISSUE_COL in adata.obs.columns else (_find_col(adata, TISSUE_COL_CANDIDATES) or TISSUE_COL)
    donor_col = DONOR_COL if DONOR_COL in adata.obs.columns else (_find_col(adata, DONOR_COL_CANDIDATES) or DONOR_COL)
    celltype_col = CELLTYPE_COL if CELLTYPE_COL in adata.obs.columns else (_find_col(adata, CELLTYPE_COL_CANDIDATES) or CELLTYPE_COL)

    for col, name in [(tissue_col, "tissue"), (donor_col, "donor"), (celltype_col, "cell type")]:
        if col not in adata.obs:
            available = ", ".join(map(str, adata.obs.columns))
            raise ValueError(f"Missing {name} column '{col}'. Available obs columns: {available}")

    if donor_col == tissue_col:
        available = ", ".join(map(str, adata.obs.columns))
        raise ValueError(
            f"Donor column resolved to the same column as tissue_col ('{tissue_col}'). "
            f"Set DONOR_COL manually to the patient/donor column, likely 'PID'. "
            f"Available obs columns: {available}"
        )

    print(f"tissue_col={tissue_col}; donor_col={donor_col}; celltype_col={celltype_col}")
    print("Tissue counts:")
    print(adata.obs[tissue_col].astype(str).value_counts().to_string())
    print("Donor counts preview:")
    print(adata.obs[donor_col].astype(str).value_counts().head(10).to_string())

    summary_rows, top_rows, relaxed_rows, neuro_rows = [], [], [], []
    for ct_label, keywords in CELLTYPE_KEYWORDS.items():
        print(f"\nCell type group: {ct_label}")
        ct_mask = _get_celltype_mask(adata, celltype_col, keywords)
        print(f"  cells: {int(ct_mask.sum())}")
        if ct_mask.sum() < 20:
            continue
        pb_df, meta_df = _pseudobulk_counts(adata, donor_col, tissue_col, ct_mask)
        if pb_df is None:
            continue
        pb_df, min_samples = _filter_genes_adaptive(pb_df)
        print(f"  pseudobulk: {pb_df.shape[0]} samples × {pb_df.shape[1]} genes; min_samples_detected={min_samples}")
        if pb_df.shape[1] == 0:
            continue

        for group_A, group_B, comp_name in COMPARISONS:
            if group_A not in set(meta_df["tissue_type"]) or group_B not in set(meta_df["tissue_type"]):
                print(f"  {comp_name}: skip missing tissue")
                continue
            res, method = _run_de(pb_df, meta_df, group_A, group_B)
            if res is None or res.empty:
                print(f"  {comp_name}: skip no result")
                continue
            res["gene"] = res["gene"].astype(str)
            res = res.sort_values(["padj", "log2FoldChange"], ascending=[True, False]).reset_index(drop=True)
            out_csv = OUT_DIR / f"de_{comp_name}_{ct_label}.csv"
            res.to_csv(out_csv, index=False)
            _plot_volcano(res, f"{comp_name} | {ct_label} ({method})", FIG_DIR / f"04_endo_volcano_{comp_name}_{ct_label}.png")
            # Strict FDR/LFC set for conservative reporting.
            strict_mask = (res["padj"].fillna(1) < PADJ_THRESHOLD) & (res["log2FoldChange"].abs() >= LFC_THRESHOLD)
            sig = res[strict_mask].head(TOP_N_GENES)
            for _, r in sig.iterrows():
                top_rows.append({"gene": r["gene"], "comparison": comp_name, "cell_type": ct_label,
                                 "log2FoldChange": r.get("log2FoldChange", np.nan), "padj": r.get("padj", np.nan),
                                 "support_level": "strict_FDR_0.05_LFC_0.5",
                                 "n_donors_A": r.get("n_donors_A", np.nan), "n_donors_B": r.get("n_donors_B", np.nan),
                                 "paired_donors": r.get("paired_donors", 0), "de_method": method})

            # Relaxed donor-aware support set for biological interpretation and cross-validation
            # of Script 03/05 targets. This is not a strict discovery claim.
            relaxed_mask = (res["padj"].fillna(1) < RELAXED_PADJ_THRESHOLD) & (res["log2FoldChange"].abs() >= RELAXED_LFC_THRESHOLD)
            relaxed = res[relaxed_mask].head(TOP_N_GENES)
            for _, r in relaxed.iterrows():
                relaxed_rows.append({"gene": r["gene"], "comparison": comp_name, "cell_type": ct_label,
                                     "log2FoldChange": r.get("log2FoldChange", np.nan), "padj": r.get("padj", np.nan),
                                     "support_level": "relaxed_directional_support_FDR_0.10_LFC_0.25",
                                     "n_donors_A": r.get("n_donors_A", np.nan), "n_donors_B": r.get("n_donors_B", np.nan),
                                     "paired_donors": r.get("paired_donors", 0), "de_method": method,
                                     "interpretation_note": "Relaxed donor-aware support; use as validation evidence, not standalone discovery."})

            # Always export neuroimmune genes of interest if present in this comparison.
            neuro_rows.extend(_extract_neuro_rows(res, comp_name, ct_label, method))

            n_sig = int(strict_mask.sum())
            n_relaxed = int(relaxed_mask.sum())
            summary_rows.append({"comparison": comp_name, "cell_type": ct_label, "group_A": group_A, "group_B": group_B,
                                 "n_donors_A": int((meta_df["tissue_type"] == group_A).sum()),
                                 "n_donors_B": int((meta_df["tissue_type"] == group_B).sum()),
                                 "n_pseudobulk_samples": int(pb_df.shape[0]), "n_genes_tested": int(pb_df.shape[1]),
                                 "adaptive_min_samples_expressed": min_samples, "n_sig_genes": n_sig,
                                 "n_relaxed_support_genes": n_relaxed,
                                 "strict_padj_threshold": PADJ_THRESHOLD,
                                 "strict_abs_lfc_threshold": LFC_THRESHOLD,
                                 "relaxed_padj_threshold": RELAXED_PADJ_THRESHOLD,
                                 "relaxed_abs_lfc_threshold": RELAXED_LFC_THRESHOLD,
                                 "de_method": method, "output_csv": str(out_csv)})
            print(f"  {comp_name}: {n_sig} strict sig genes; {n_relaxed} relaxed support genes ({method})")

    summary = pd.DataFrame(summary_rows)
    if summary.empty:
        print("   ! WARNING: No pseudobulk DE comparisons were completed. Check donor_col, tissue_col, and donor counts per group.")
    summary.to_csv(OUT_DIR / "04_endo_pseudobulk_summary.csv", index=False)
    if top_rows:
        top_df = pd.DataFrame(top_rows)
        top_df.to_csv(OUT_DIR / "04_endo_pseudobulk_top_genes.csv", index=False)
        try:
            pivot = top_df.groupby(["gene", "comparison"])["log2FoldChange"].mean().unstack(fill_value=0)
            pivot["abs_mean"] = pivot.abs().mean(axis=1)
            pivot = pivot.nlargest(30, "abs_mean").drop(columns="abs_mean")
            plt.figure(figsize=(max(8, 1.2 * pivot.shape[1]), max(6, 0.4 * pivot.shape[0] + 2)))
            sns.heatmap(pivot, center=0, cmap="RdBu_r", linewidths=0.3, linecolor="white")
            plt.title("Pseudobulk DE: top genes by comparison")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "04_endo_pseudobulk_heatmap_top_genes.png", dpi=200, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"Heatmap skipped: {e}")
    if relaxed_rows:
        relaxed_df = pd.DataFrame(relaxed_rows)
        relaxed_df.to_csv(OUT_DIR / "04_endo_pseudobulk_relaxed_support_genes.csv", index=False)
        try:
            pivot_relaxed = relaxed_df.groupby(["gene", "comparison"])["log2FoldChange"].mean().unstack(fill_value=0)
            pivot_relaxed["abs_mean"] = pivot_relaxed.abs().mean(axis=1)
            pivot_relaxed = pivot_relaxed.nlargest(35, "abs_mean").drop(columns="abs_mean")
            plt.figure(figsize=(max(8, 1.2 * pivot_relaxed.shape[1]), max(6, 0.35 * pivot_relaxed.shape[0] + 2)))
            sns.heatmap(pivot_relaxed, center=0, cmap="RdBu_r", linewidths=0.3, linecolor="white")
            plt.title("Pseudobulk DE: relaxed donor-aware support genes")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "04_endo_pseudobulk_heatmap_relaxed_support_genes.png", dpi=200, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"Relaxed support heatmap skipped: {e}")
    else:
        pd.DataFrame(columns=["gene", "comparison", "cell_type", "log2FoldChange", "padj", "support_level"]).to_csv(
            OUT_DIR / "04_endo_pseudobulk_relaxed_support_genes.csv", index=False
        )

    if neuro_rows:
        neuro_df = pd.DataFrame(neuro_rows)
        neuro_df.to_csv(OUT_DIR / "04_endo_pseudobulk_neuroimmune_genes.csv", index=False)
        # Also export a filtered neuroimmune support table for easier review.
        neuro_support = neuro_df[
            (neuro_df["padj"].fillna(1) < RELAXED_PADJ_THRESHOLD) &
            (neuro_df["log2FoldChange"].abs() >= RELAXED_LFC_THRESHOLD)
        ].copy()
        neuro_support.to_csv(OUT_DIR / "04_endo_pseudobulk_neuroimmune_relaxed_support.csv", index=False)
    else:
        pd.DataFrame(columns=["gene", "comparison", "cell_type", "log2FoldChange", "padj"]).to_csv(
            OUT_DIR / "04_endo_pseudobulk_neuroimmune_genes.csv", index=False
        )
    print(f"Saved summary: {OUT_DIR / '04_endo_pseudobulk_summary.csv'}")
    print(f"Saved relaxed support: {OUT_DIR / '04_endo_pseudobulk_relaxed_support_genes.csv'}")
    print(f"Saved neuroimmune genes: {OUT_DIR / '04_endo_pseudobulk_neuroimmune_genes.csv'}")


if __name__ == "__main__":
    main()
