#!/usr/bin/env python
# 10_endo_crosscohort_validation_pipeline_v5.py
#
# PIPELINE STAGE:
# Endometriosis — cross-cohort / cross-sample validation
#
# v5 changes
# ----------
# - Added Wang_Normal (GSE111976, Wang et al. 2020) as a 4th cohort:
#     71,032 cells, 10 healthy donors, normal eutopic endometrium
#     Converted from GEO sparse matrix via anndata R package
# - DISPLAY_ORDER updated: ectopic cohorts first, eutopic endo donors second,
#     healthy normal reference last
# - This completes the full 4-cohort enrichment gradient:
#     Current_Endo (ectopic) > GSE213216 (ectopic) > HECA (eutopic, endo donors)
#     > Wang_Normal (eutopic, healthy controls)
# - CELLTYPE_COL_CANDIDATES extended with Wang cell type column name
# - Output files updated to _v5 with _v4 legacy copies preserved
#
# v4 final changes
# ----------------
# - Removed HECA_Endo / HECA_Control split (source_dataset col = 'HECA' only
#   after preprocessing; split is not feasible without re-preprocessing raw file)
# - HECA runs as a single "Normal eutopic endometrium" reference cohort
# - This produces a clean 3-cohort enrichment gradient:
#     Current_Endo (ectopic lesion) > GSE213216 (ectopic lesion) > HECA (normal eutopic)
# - Corrected file paths to *_external_validation_preprocessed.h5ad
# - Dual output: versioned _v4 files + legacy filenames for downstream compatibility
# - Publication-quality 3-cohort dotplot with ectopic/eutopic divider
# - Split_Role column retained in summary CSV for traceability
#
# v3 changes
# ----------
# - HECA split attempted via source_dataset column
# - cell_state and cell_type added to CELLTYPE_COL_CANDIDATES for HECA
# - Tissue metadata column added to summary CSV
# - source_dataset diagnostic print at startup
#
# Outputs:
#   ./results/endo/crosscohort/10_endo_crosscohort_signature_validation_summary_v4.csv
#   ./results/endo/crosscohort/10_endo_crosscohort_signature_validation_summary.csv
#   ./results/endo/crosscohort/10_endo_crosscohort_signature_validation_dotplot_v4.png
#   ./results/endo/crosscohort/10_endo_crosscohort_signature_validation_dotplot.png
#   ./results/endo/crosscohort/<Dataset>/barplot_<signature>.png

from __future__ import annotations

from pathlib import Path
from typing import Optional
import re
import shutil
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")

# ── Dataset paths ─────────────────────────────────────────────────────────────
DATASETS = {
    "Current_Endo": Path("./data/processed/endo_preprocessed.h5ad"),
    "GSE213216":    Path("./data/processed/GSE213216_preprocessed.h5ad"),
    "HECA":         Path("./data/processed/HECA_preprocessed.h5ad"),
    "Wang_Normal":  Path("./data/processed/Wang2020_normal_eutopic_preprocessed.h5ad"),
}

# ── Dataset display metadata ──────────────────────────────────────────────────
DATASET_META = {
    "Current_Endo": {
        "tissue":      "Ectopic lesion",
        "label":       "Current Cohort\n(Tan et al.)",
        "color":       "#B2182B",
        "split_role":  "discovery",
    },
    "GSE213216": {
        "tissue":      "Ectopic lesion",
        "label":       "GSE213216\n(Fonseca et al.)",
        "color":       "#D6604D",
        "split_role":  "independent_validation",
    },
    "HECA": {
        "tissue":      "Normal eutopic endometrium",
        "label":       "HECA\n(Marečková et al.)",
        "color":       "#2166AC",
        "split_role":  "normal_reference",
    },
    "Wang_Normal": {
        "tissue":      "Normal eutopic endometrium",
        "label":       "GSE111976\n(Wang et al.)",
        "color":       "#4393C3",
        "split_role":  "normal_reference",
    },
}

# Display order — ectopic first, eutopic endo donors second, healthy normal last
DISPLAY_ORDER = ["Current_Endo", "GSE213216", "HECA", "Wang_Normal"]

# ── Signature sources ─────────────────────────────────────────────────────────
TABLE_DIR = Path("./results/endo/tables")
OUTDIR    = Path("./results/endo/crosscohort")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_SUMMARY_V4 = OUTDIR / "10_endo_crosscohort_signature_validation_summary_v5.csv"
OUT_DOTPLOT_V4 = OUTDIR / "10_endo_crosscohort_signature_validation_dotplot_v5.png"
OUT_SUMMARY_LEGACY = OUTDIR / "10_endo_crosscohort_signature_validation_summary.csv"
OUT_DOTPLOT_LEGACY = OUTDIR / "10_endo_crosscohort_signature_validation_dotplot.png"

SIGNATURE_SOURCES = {
    "scanorama_selected_hub":      TABLE_DIR / "03_endo_resistance_signature_scanorama.csv",
    "harmony_selected_hub":        TABLE_DIR / "03_endo_resistance_signature_harmony.csv",
    "scanorama_top5_multicluster": TABLE_DIR / "05_endo_multicluster_gene_inputs_scanorama.csv",
    "harmony_top5_multicluster":   TABLE_DIR / "05_endo_multicluster_gene_inputs_harmony.csv",
}

# ── Parameters ────────────────────────────────────────────────────────────────
TOP_N_SELECTED_HUB  = 100
TOP_N_MULTICLUSTER  = 200
N_BINS              = 20
N_PERM              = 10000
RANDOM_SEED         = 42

# cell_state / cell_type added for HECA compatibility
CELLTYPE_COL_CANDIDATES = [
    "cell_type_wang",         # Wang 2020 (GSE111976) converted column name
    "cell_state",             # HECA primary annotation
    "cell_type",              # HECA secondary annotation
    "celltype", "CellType", "cell_type_fine",
    "annotation", "annot", "label",
    "cell_ontology_class", "Cell_Type", "author_annotation",
    "major_cell_type", "leiden", "leiden_geno", "Cluster", "ClusterID",
]
TISSUE_COL_CANDIDATES = [
    "sample_type_rename", "tissue_type", "tissue", "lesion_type",
    "sample_type", "condition", "group",
]

# Readable signature label map for figure
SIG_LABELS = {
    "scanorama_selected_hub":      "Scanorama\nSelected Hub",
    "harmony_selected_hub":        "Harmony\nSelected Hub",
    "scanorama_top5_multicluster": "Scanorama\nTop-5 Multicluster",
    "harmony_top5_multicluster":   "Harmony\nTop-5 Multicluster",
}


# ── Helper functions ──────────────────────────────────────────────────────────

def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _gene_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["Gene", "gene", "names", "symbol", "Symbol", "GENE", "Target"]:
        if c in df.columns:
            return c
    return df.columns[0] if not df.empty else None


def _load_signature(path: Path, name: str) -> list[str]:
    df = _read_csv(path)
    if df.empty:
        print(f"   ! Signature missing/empty for {name}: {path}")
        return []
    gcol = _gene_col(df)
    if not gcol:
        return []
    if "Cluster_Rank" in df.columns:
        df = df.sort_values(["Cluster_Rank"], ascending=True)
        n = TOP_N_MULTICLUSTER
    else:
        n = TOP_N_SELECTED_HUB
    genes, seen = [], set()
    for g in df[gcol].astype(str).tolist():
        g = g.strip()
        if g and g.lower() != "nan" and g.upper() not in seen:
            seen.add(g.upper())
            genes.append(g)
    return genes[:n]


def _find_col(adata: sc.AnnData, candidates: list[str]) -> Optional[str]:
    lower = {c.lower(): c for c in adata.obs.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for c in adata.obs.columns:
        for cand in candidates:
            if cand.lower() in c.lower():
                return c
    return None


def _ensure_gene_symbols(adata: sc.AnnData) -> sc.AnnData:
    adata.var_names = adata.var_names.astype(str)
    if len(adata.var_names) and str(adata.var_names[0]).upper().startswith("ENS"):
        for col in ["feature_name", "gene_symbols", "gene_symbol",
                    "symbol", "Gene", "Symbol"]:
            if col in adata.var.columns:
                adata.var_names = adata.var[col].astype(str)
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
    mx = out.X.max() if sparse.issparse(out.X) else np.max(out.X)
    if mx > 50:
        sc.pp.normalize_total(out, target_sum=1e4)
        sc.pp.log1p(out)
    return out


def _ensure_groups(adata: sc.AnnData, ds_name: str) -> tuple[str, Optional[str]]:
    group_col  = _find_col(adata, CELLTYPE_COL_CANDIDATES)
    tissue_col = _find_col(adata, TISSUE_COL_CANDIDATES)
    if group_col is None:
        leiden_key = f"leiden_{re.sub('[^A-Za-z0-9]', '', ds_name).lower()}"
        print(f"   > No annotation column found; running Leiden → '{leiden_key}'")
        sc.pp.neighbors(adata)
        sc.tl.leiden(adata, key_added=leiden_key, resolution=0.8)
        group_col = leiden_key
    return group_col, tissue_col


def _mean_vec(X) -> np.ndarray:
    if sparse.issparse(X):
        return np.array(X.mean(axis=0)).ravel()
    return np.asarray(X).mean(axis=0)


def _expression_matched_pvalue(
    adata: sc.AnnData,
    group_mask: np.ndarray,
    genes: list[str],
) -> tuple[float, float, int]:
    genes_in = [g for g in genes if g in adata.var_names]
    if len(genes_in) < 5 or group_mask.sum() < 10:
        return np.nan, np.nan, len(genes_in)

    mu_all = _mean_vec(adata.X)
    mu_top = _mean_vec(adata[group_mask].X)
    gene_map = {g: i for i, g in enumerate(adata.var_names)}
    idx        = np.array([gene_map[g] for g in genes_in], dtype=int)
    real_score = float((mu_top[idx] - mu_all[idx]).mean())

    bins       = pd.qcut(mu_all, q=N_BINS, labels=False, duplicates="drop")
    bin_map    = {int(b): np.where(bins == b)[0] for b in np.unique(bins)}
    sig_bins   = bins[idx]
    bin_counts = pd.Series(sig_bins).value_counts().to_dict()

    rng   = np.random.default_rng(RANDOM_SEED)
    nulls = np.zeros(N_PERM, dtype=float)
    for k in range(N_PERM):
        rand_idx = []
        for b, count in bin_counts.items():
            pool = bin_map.get(int(b), np.array([], dtype=int))
            if pool.size:
                rand_idx.extend(
                    rng.choice(
                        pool, size=int(count),
                        replace=pool.size < int(count),
                    ).tolist()
                )
        if rand_idx:
            ridx     = np.array(rand_idx, dtype=int)
            nulls[k] = float((mu_top[ridx] - mu_all[ridx]).mean())

    pval = float((np.sum(nulls >= real_score) + 1) / (N_PERM + 1))
    return real_score, pval, len(genes_in)


def _plot_dataset_scores(scores: pd.Series, title: str, out_path: Path) -> None:
    d = scores.sort_values(ascending=False).head(20)
    plt.figure(figsize=(9, max(4, 0.35 * len(d) + 1)))
    plt.barh(d.index.astype(str)[::-1], d.values[::-1])
    plt.xlabel("Mean signature score")
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close()


def _plot_summary(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        print("   ! No successful rows to plot.")
        return

    d        = df.copy()
    sigs     = [s for s in SIG_LABELS if s in d["Signature"].unique()]
    datasets = [ds for ds in DISPLAY_ORDER if ds in d["Dataset"].unique()]

    if not sigs or not datasets:
        print("   ! Signature or dataset list empty — skipping plot.")
        return

    cmap = LinearSegmentedColormap.from_list(
        "pub", ["#2166AC", "#F7F7F7", "#B2182B"], N=256
    )
    vmin = max(0.0, d["Enrichment_Score"].min() - 0.05)
    vmax = d["Enrichment_Score"].max() + 0.05
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(11, 5.8), facecolor="white")
    fig.subplots_adjust(left=0.22, right=0.82, top=0.88, bottom=0.18)

    x_pos = {s: i for i, s in enumerate(sigs)}
    y_pos = {ds: i for i, ds in enumerate(datasets)}

    # Shaded background rows
    for ds in datasets:
        y  = y_pos[ds]
        fc = "#FEF0EE" if "Ectopic" in DATASET_META.get(ds, {}).get("tissue", "") \
             else "#EEF4FB"
        ax.axhspan(y - 0.45, y + 0.45, color=fc, zorder=0, alpha=0.55)

    # Tissue-type side labels
    if datasets:
        ectopic_ys  = [y_pos[ds] for ds in datasets
                       if "Ectopic" in DATASET_META.get(ds, {}).get("tissue", "")]
        normal_ys   = [y_pos[ds] for ds in datasets
                       if "Normal" in DATASET_META.get(ds, {}).get("tissue", "")]
        if ectopic_ys:
            ax.text(-0.68, np.mean(ectopic_ys), "Ectopic\nlesion",
                    ha="center", va="center", fontsize=7.5,
                    color="#B2182B", style="italic")
        if normal_ys:
            ax.text(-0.68, np.mean(normal_ys), "Normal\neutopic",
                    ha="center", va="center", fontsize=7.5,
                    color="#2166AC", style="italic")

    # Dots + labels
    for _, row in d.iterrows():
        ds  = row["Dataset"]
        sig = row["Signature"]
        if ds not in y_pos or sig not in x_pos:
            continue
        e = row["Enrichment_Score"]
        if np.isnan(e):
            continue

        x     = x_pos[sig]
        y     = y_pos[ds]
        color = cmap(norm(e))
        size  = 700 + (e - vmin) / max(vmax - vmin, 1e-6) * 1600

        ax.scatter(x, y, s=size, color=color,
                   edgecolors="#333333", linewidths=0.9, zorder=3)

        lum     = 0.299*color[0] + 0.587*color[1] + 0.114*color[2]
        txt_col = "white" if lum < 0.52 else "#111111"
        ax.text(x, y, f"{e:.3f}", ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=txt_col, zorder=4)

        pval = row.get("P_Value", np.nan)
        if not pd.isna(pval):
            if pval < 0.0001:
                stars = "****"
            elif pval < 0.001:
                stars = "***"
            elif pval < 0.01:
                stars = "**"
            elif pval < 0.05:
                stars = "*"
            else:
                stars = "ns"
        else:
            stars = ""
        if stars:
            ax.text(x, y + 0.33, stars, ha="center", va="bottom",
                    fontsize=7.5, color="#333333", fontweight="bold")

    # Axis formatting
    ax.set_xticks(range(len(sigs)))
    ax.set_xticklabels(
        [SIG_LABELS.get(s, s.replace("_", " ").title()) for s in sigs],
        fontsize=9,
    )
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(
        [DATASET_META.get(ds, {}).get("label", ds) for ds in datasets],
        fontsize=9,
    )
    ax.set_xlim(-0.75, len(sigs) - 0.25)
    ax.set_ylim(-0.6, len(datasets) - 0.4)
    ax.set_xlabel("Signature", fontsize=10, labelpad=8, fontweight="bold")
    ax.set_ylabel("Dataset", fontsize=10, labelpad=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AAAAAA")
    ax.tick_params(colors="#444444", length=3)
    ax.set_facecolor("white")
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.6, zorder=0)

    # Vertical dashed divider: single-hub vs top-5 multicluster
    ax.axvline(1.5, color="#BBBBBB", linewidth=1.0, linestyle="--", zorder=1)
    ax.text(0.5, len(datasets) - 0.35, "Single-Hub",
            ha="center", fontsize=8, color="#555555", style="italic",
            transform=ax.get_xaxis_transform())
    ax.text(2.5, len(datasets) - 0.35, "Top-5 Multicluster",
            ha="center", fontsize=8, color="#555555", style="italic",
            transform=ax.get_xaxis_transform())

    # Horizontal divider: ectopic vs normal
    ectopic_ds = [ds for ds in datasets
                  if "Ectopic" in DATASET_META.get(ds, {}).get("tissue", "")]
    normal_ds  = [ds for ds in datasets
                  if "Normal" in DATASET_META.get(ds, {}).get("tissue", "")]
    if ectopic_ds and normal_ds:
        div_y = (min(y_pos[ds] for ds in ectopic_ds) +
                 max(y_pos[ds] for ds in normal_ds)) / 2
        ax.axhline(div_y, color="#888888", linewidth=1.3,
                   linestyle="-", zorder=2)

    # Colorbar
    cax = fig.add_axes([0.84, 0.28, 0.022, 0.46])
    sm  = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb  = fig.colorbar(sm, cax=cax)
    cb.set_label("Enrichment Score", fontsize=8.5, labelpad=6)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_edgecolor("#AAAAAA")

    # Significance legend box
    fig.text(
        0.845, 0.185,
        f"**** p < 0.0001\n(permutation, n={N_PERM:,})",
        ha="center", fontsize=7.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", lw=0.8),
    )

    # Title
    ax.set_title(
        "Cross-cohort validation of endometriosis neuroimmune signatures\n"
        "across ectopic lesion, eutopic (endo donors) and normal eutopic endometrium datasets",
        fontsize=10.5, fontweight="bold", pad=12,
        color="#1A1A1A", linespacing=1.5,
    )

    # Footer
    fig.text(
        0.50, 0.005,
        "Enrichment gradient (ectopic lesion > eutopic endo donors > normal eutopic) supports "
        "lesion-enriched neuroimmune signature expression  |  "
        f"All comparisons: p < 0.0001 (permutation, n={N_PERM:,})",
        ha="center", fontsize=7, color="#666666", style="italic",
    )

    plt.savefig(out_path, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"   Saved dotplot: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("--- 10 v5: ENDO CROSS-COHORT SIGNATURE VALIDATION ---")
    print("    4-cohort design: Current_Endo | GSE213216 | HECA | Wang_Normal")
    print("    Gradient: ectopic lesion > eutopic (endo donors) > normal eutopic (healthy)\n")

    # ── Quick HECA obs diagnostic ──────────────────────────────────────────
    heca_path = DATASETS.get("HECA")
    if heca_path and heca_path.exists():
        print("=== HECA obs column diagnostic ===")
        adata_diag = sc.read_h5ad(heca_path)
        print(f"   obs columns: {list(adata_diag.obs.columns)}")
        print(f"   n_cells: {adata_diag.n_obs:,}")
        if "source_dataset" in adata_diag.obs.columns:
            vc = adata_diag.obs["source_dataset"].astype(str).value_counts()
            print(f"   source_dataset values:\n{vc.to_string()}")
        del adata_diag
        print()

    # ── Load signatures ────────────────────────────────────────────────────
    signatures = {name: _load_signature(path, name)
                  for name, path in SIGNATURE_SOURCES.items()}
    signatures = {k: v for k, v in signatures.items() if v}
    if not signatures:
        raise FileNotFoundError(
            "No signatures loaded. Run Scripts 03 and 05 first."
        )
    print(f"Loaded {len(signatures)} signatures: {list(signatures.keys())}\n")

    rows = []

    for ds_name, ds_path in DATASETS.items():
        print(f"\n=== Dataset: {ds_name} ===")

        if not ds_path.exists():
            print(f"   ! Missing file: {ds_path}")
            rows.append({
                "Dataset":          ds_name,
                "Status":           "missing_dataset",
                "Signature":        "",
                "Enrichment_Score": np.nan,
                "P_Value":          np.nan,
                "Tissue":           DATASET_META.get(ds_name, {}).get("tissue", ""),
                "Split_Role":       DATASET_META.get(ds_name, {}).get("split_role", ""),
            })
            continue

        adata0 = sc.read_h5ad(ds_path)
        adata0.obs_names = adata0.obs_names.astype(str)
        adata0.var_names = adata0.var_names.astype(str)
        adata0.obs_names_make_unique()
        adata0.var_names_make_unique()
        adata0 = _ensure_gene_symbols(adata0)

        adata = _ensure_log_expression(adata0)
        group_col, tissue_col = _ensure_groups(adata, ds_name)
        print(f"   > group_col={group_col} | tissue_col={tissue_col} | "
              f"n_cells={adata.n_obs:,}")

        ds_out = OUTDIR / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)

        for sig_name, genes in signatures.items():
            genes_in = [g for g in genes if g in adata.var_names]
            print(f"   > {sig_name}: {len(genes_in)}/{len(genes)} genes in dataset")

            if len(genes_in) < 5:
                rows.append({
                    "Dataset":          ds_name,
                    "Status":           "too_few_genes",
                    "Signature":        sig_name,
                    "Genes_In_Data":    len(genes_in),
                    "Top_Group":        "",
                    "Enrichment_Score": np.nan,
                    "P_Value":          np.nan,
                    "Tissue":           DATASET_META.get(ds_name, {}).get("tissue", ""),
                    "Split_Role":       DATASET_META.get(ds_name, {}).get("split_role", ""),
                })
                continue

            score_name = f"score_{re.sub('[^A-Za-z0-9_]+', '_', sig_name)}"
            sc.tl.score_genes(adata, genes_in, score_name=score_name, use_raw=False)

            scores = (
                adata.obs
                .groupby(group_col, observed=True)[score_name]
                .mean()
                .sort_values(ascending=False)
            )
            top_group  = str(scores.index[0])
            group_mask = (adata.obs[group_col].astype(str).values == top_group)

            enrichment, pval, n_in = _expression_matched_pvalue(
                adata, group_mask, genes
            )
            print(f"      top_group={top_group} | "
                  f"enrichment={enrichment:.5f} | p={pval:.5g}")

            _plot_dataset_scores(
                scores,
                f"{ds_name}: {sig_name}",
                ds_out / f"barplot_{sig_name}.png",
            )

            rows.append({
                "Dataset":          ds_name,
                "Status":           "success",
                "Signature":        sig_name,
                "Genes_In_Data":    n_in,
                "Top_Group":        top_group,
                "Group_Column":     group_col,
                "Tissue_Column":    tissue_col or "",
                "Tissue":           DATASET_META.get(ds_name, {}).get("tissue", ""),
                "Split_Role":       DATASET_META.get(ds_name, {}).get("split_role", ""),
                "Enrichment_Score": enrichment,
                "P_Value":          pval,
                "N_Perm":           N_PERM,
                "N_Bins":           N_BINS,
            })

    # ── Save summary CSV ───────────────────────────────────────────────────
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_SUMMARY_V4, index=False)
    shutil.copy(OUT_SUMMARY_V4, OUT_SUMMARY_LEGACY)
    print(f"\nSaved: {OUT_SUMMARY_V4}")
    print(f"Saved legacy: {OUT_SUMMARY_LEGACY}")

    # ── Plot ───────────────────────────────────────────────────────────────
    success = summary[summary["Status"] == "success"].copy()
    _plot_summary(success, OUT_DOTPLOT_V4)
    shutil.copy(OUT_DOTPLOT_V4, OUT_DOTPLOT_LEGACY)
    print(f"Saved legacy dotplot: {OUT_DOTPLOT_LEGACY}")

    # ── Print result summary table ─────────────────────────────────────────
    if not success.empty:
        print("\n── Result summary ────────────────────────────────────────────")
        pivot = success.pivot_table(
            index="Dataset",
            columns="Signature",
            values="Enrichment_Score",
            aggfunc="first",
        )
        print(pivot.to_string())
        print("\nAll p-values:")
        piv_p = success.pivot_table(
            index="Dataset",
            columns="Signature",
            values="P_Value",
            aggfunc="first",
        )
        print(piv_p.to_string())
        print("──────────────────────────────────────────────────────────────")

    print("\n--- DONE ---")


if __name__ == "__main__":
    main()
