"""
SCRIPT: 08_endo_benchmark_pipeline.py
PIPELINE STAGE: Endometriosis — SCANORAMA benchmark and mechanism summary

v4 changes
----------
- Correct script number and output names from 04_* to 08_*.
- Reads Script 02 files with corrected ``_harmony`` suffix.
- Summarizes PCA vs Harmony vs GenoRefine metrics, hub ranking, LR/PGE2 communication,
  pseudobulk support, and drug-shortlist counts.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")

RESULTS_DIR = Path("./results/endo/tables")
PSEUDO_DIR = Path("./results/endo/pseudobulk")
FIG_DIR = Path("./results/endo/figures")

PCA_LABELS = RESULTS_DIR / "01_endo_pca_labels.csv"
PCA_METRICS = RESULTS_DIR / "01_endo_pca_metrics.csv"
PCA_MARKERS = RESULTS_DIR / "01_endo_pca_markers.csv"
GENO_LABELS = RESULTS_DIR / "02_endo_genorefine_labels_scanorama.csv"
GENO_METRICS = RESULTS_DIR / "02_endo_genorefine_metrics_scanorama.csv"
GENO_MARKERS = RESULTS_DIR / "02_endo_genorefine_markers_scanorama.csv"
RESIST_RANK = RESULTS_DIR / "03_endo_resistance_cluster_ranking_scanorama.csv"
RESIST_LR = RESULTS_DIR / "03_endo_resistance_lr_scores_scanorama.csv"
RESIST_PGE2 = RESULTS_DIR / "03_endo_pge2_mediator_axis_scores_scanorama.csv"
RESIST_META = RESULTS_DIR / "03_endo_resistance_metadata_scanorama.csv"
RESIST_SIG = RESULTS_DIR / "03_endo_resistance_signature_scanorama.csv"
PSEUDO_SUM = PSEUDO_DIR / "04_endo_pseudobulk_summary.csv"
DRUG_MASTER = RESULTS_DIR / "05_endo_drug_candidates_master_scanorama.csv"
COMM_TCELL = RESULTS_DIR / "07_endo_tcell_suppression_summary_scanorama.csv"
COMM_NEURO = RESULTS_DIR / "07_endo_neuroimmune_pain_summary_scanorama.csv"
COMM_PGE2 = RESULTS_DIR / "07_endo_pge2_mediator_axis_summary_scanorama.csv"

OUT_FIG_ALL = FIG_DIR / "08_endo_metrics_all_scanorama.png"
OUT_FIG_OVERLAP = FIG_DIR / "08_endo_target_overlap_scanorama.png"
OUT_FIG_ARI = FIG_DIR / "08_endo_clustering_ari_scanorama.png"
OUT_FIG_RESIST = FIG_DIR / "08_endo_resistance_scores_scanorama.png"
OUT_FIG_LR = FIG_DIR / "08_endo_lr_total_scores_scanorama.png"
OUT_FIG_DISC = FIG_DIR / "08_endo_resistance_signature_lr_heatmap_scanorama.png"
OUT_SUMMARY = RESULTS_DIR / "08_endo_benchmark_summary_scanorama.csv"
OUT_TEXT = RESULTS_DIR / "08_endo_mechanism_summary_scanorama.md"
for p in [OUT_FIG_ALL, OUT_FIG_OVERLAP, OUT_FIG_ARI, OUT_FIG_RESIST, OUT_FIG_LR, OUT_FIG_DISC, OUT_SUMMARY, OUT_TEXT]:
    p.parent.mkdir(parents=True, exist_ok=True)


def _safe_read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _metric_script01(metric_name):
    df = _safe_read(PCA_METRICS)
    if df.empty:
        return np.nan
    if {"Metric", "Value"}.issubset(df.columns):
        m = df["Metric"].astype(str).str.contains(metric_name, case=False, na=False)
        vals = pd.to_numeric(df.loc[m, "Value"], errors="coerce").dropna()
        return float(vals.iloc[0]) if len(vals) else np.nan
    return np.nan


def _metric_script02(stage, metric):
    df = _safe_read(GENO_METRICS)
    if df.empty or "Stage" not in df.columns:
        return np.nan
    m = df["Stage"].astype(str).str.contains(stage, case=False, na=False)
    col = next((c for c in df.columns if metric.lower() in c.lower()), None)
    if not col:
        return np.nan
    vals = pd.to_numeric(df.loc[m, col], errors="coerce").dropna()
    return float(vals.iloc[0]) if len(vals) else np.nan


def _read_labels(path, pref):
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    if pref in df.columns:
        return df[[pref]]
    c = next((x for x in df.columns if "leiden" in x.lower() or "cluster" in x.lower()), None)
    if not c:
        raise ValueError(f"No label column in {path}")
    out = df[[c]].copy(); out.columns = [pref]
    return out


def _gene_col(df):
    for c in ["names", "gene", "Gene", "symbol", "Symbol", "GENE"]:
        if c in df.columns:
            return c
    return None


def _plot_metric_bars(stages, vals, title, ax):
    plot_vals = [0 if pd.isna(v) else v for v in vals]
    ax.bar(stages, plot_vals)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", rotation=20)
    maxv = max(plot_vals + [1e-6])
    ax.set_ylim(0, maxv * 1.25 if maxv > 0 else 1)
    for i, v in enumerate(vals):
        ax.text(i, plot_vals[i] + maxv * 0.04, "NA" if pd.isna(v) else f"{v:.3f}", ha="center", fontsize=8)


def _plot_horizontal(df, cluster_col, score_col, title, xlabel, out_path, selected=""):
    if df.empty or score_col not in df.columns:
        return
    d = df.copy()
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce").fillna(0)
    d = d.sort_values(score_col, ascending=True)
    colors = ["#B71C1C" if str(c) == str(selected) else "#455A64" for c in d[cluster_col].astype(str)]
    plt.figure(figsize=(8, max(4, 0.4 * len(d) + 1)))
    plt.barh(d[cluster_col].astype(str), d[score_col], color=colors)
    plt.xlabel(xlabel); plt.title(title, fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.savefig(out_path, dpi=300); plt.close()


def _discovery_heatmap(pca_markers, resist_sig, lr_df, out_path):
    pcg, sigg = _gene_col(pca_markers), _gene_col(resist_sig)
    if not pcg or not sigg:
        return np.nan, np.nan
    pca_genes = set(pca_markers[pcg].dropna().astype(str))
    sig_genes = resist_sig[sigg].dropna().astype(str).head(30).tolist()
    in_pca = [1 if g in pca_genes else 0 for g in sig_genes]
    lr_genes = []
    if not lr_df.empty:
        for col in ["ligands", "receptors", "ligand", "receptor"]:
            if col in lr_df.columns:
                for val in lr_df[col].dropna().astype(str).head(80):
                    for g in val.replace(",", ";").split(";"):
                        if g and g not in lr_genes:
                            lr_genes.append(g)
        lr_genes = lr_genes[:20]
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, 0.38 * len(sig_genes) + 2)))
    axes[0].imshow(np.array(in_pca)[:, None], aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    axes[0].set_yticks(range(len(sig_genes))); axes[0].set_yticklabels(sig_genes, fontsize=8)
    axes[0].set_xticks([0]); axes[0].set_xticklabels(["In PCA markers"])
    axes[0].set_title("Hub signature recovered by PCA?")
    if lr_genes:
        axes[1].imshow(np.array([1 if g in pca_genes else 0 for g in lr_genes])[:, None], aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        axes[1].set_yticks(range(len(lr_genes))); axes[1].set_yticklabels(lr_genes, fontsize=8)
        axes[1].set_xticks([0]); axes[1].set_xticklabels(["In PCA markers"])
        axes[1].set_title("Communication genes recovered by PCA?")
    else:
        axes[1].axis("off")
    plt.suptitle("Immune-pain hub discovery: PCA marker overlap")
    plt.tight_layout(); plt.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close()
    return len(sig_genes), int(sum(in_pca))


def main() -> None:
    print("--- 08: SCANORAMA BENCHMARK + MECHANISM SUMMARY v4 ---")
    required = [GENO_LABELS, RESIST_RANK, RESIST_META, RESIST_SIG, COMM_TCELL]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required SCANORAMA benchmark input(s):\\n  " + "\\n  ".join(missing))
    if "scanorama" not in str(RESIST_RANK).lower():
        raise ValueError("This benchmark script must use SCANORAMA-specific outputs.")
    pca_sil, pca_ari, pca_ilisi = _metric_script01("silhouette"), _metric_script01("ari"), _metric_script01("ilisi")
    h_sil, h_ari, h_ilisi = _metric_script02("Harmony", "Silhouette"), _metric_script02("Harmony", "ARI"), _metric_script02("Harmony", "iLISI")
    g_sil, g_ari, g_ilisi = _metric_script02("Harmony+Geno", "Silhouette"), _metric_script02("Harmony+Geno", "ARI"), _metric_script02("Harmony+Geno", "iLISI")
    stages = ["PCA", "Harmony", "Harmony+GenoRefine"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    _plot_metric_bars(stages, [pca_sil, h_sil, g_sil], "Silhouette", axes[0])
    _plot_metric_bars(stages, [pca_ari, h_ari, g_ari], "ARI", axes[1])
    _plot_metric_bars(stages, [pca_ilisi, h_ilisi, g_ilisi], "iLISI", axes[2])
    axes[0].set_ylabel("Score")
    plt.suptitle("Endometriosis: PCA vs Harmony vs GenoRefine")
    plt.tight_layout(rect=[0, 0, 1, 0.94]); plt.savefig(OUT_FIG_ALL, dpi=300); plt.close()

    ari_between = np.nan
    if PCA_LABELS.exists() and GENO_LABELS.exists():
        try:
            pca_labels = _read_labels(PCA_LABELS, "leiden_pca")
            geno_labels = _read_labels(GENO_LABELS, "leiden_geno")
            common = pca_labels.index.intersection(geno_labels.index)
            if len(common):
                ari_between = adjusted_rand_score(pca_labels.loc[common, "leiden_pca"].astype(str), geno_labels.loc[common, "leiden_geno"].astype(str))
                plt.figure(figsize=(4.5, 4.5)); plt.bar(["PCA vs GenoRefine"], [ari_between])
                plt.ylabel("ARI"); plt.title("Clustering consistency")
                plt.tight_layout(); plt.savefig(OUT_FIG_ARI, dpi=300); plt.close()
        except Exception as e:
            print(f"ARI skipped: {e}")

    overlap = pca_sz = geno_sz = np.nan
    pca_mark, geno_mark = _safe_read(PCA_MARKERS), _safe_read(GENO_MARKERS)
    if not pca_mark.empty and not geno_mark.empty:
        pcg, geg = _gene_col(pca_mark), _gene_col(geno_mark)
        if pcg and geg:
            pca_genes, geno_genes = set(pca_mark[pcg].dropna().astype(str)), set(geno_mark[geg].dropna().astype(str))
            overlap, pca_sz, geno_sz = len(pca_genes & geno_genes), len(pca_genes), len(geno_genes)
            plt.figure(figsize=(6, 4)); sns.barplot(x=["Overlap", "Unique GenoRefine"], y=[overlap, max(0, geno_sz - overlap)])
            plt.ylabel("Gene count"); plt.title("Marker overlap: PCA vs GenoRefine")
            plt.tight_layout(); plt.savefig(OUT_FIG_OVERLAP, dpi=300); plt.close()

    rank_df, meta_df, lr_df = _safe_read(RESIST_RANK), _safe_read(RESIST_META), _safe_read(RESIST_LR)
    selected = str(meta_df.iloc[0].get("selected_cluster", "")) if not meta_df.empty else ""
    score_col = next((c for c in ["immune_pain_hub_score", "resistance_score", "score"] if c in rank_df.columns), None) if not rank_df.empty else None
    top_score = np.nan
    if score_col:
        rank_df[score_col] = pd.to_numeric(rank_df[score_col], errors="coerce")
        rank_df = rank_df.sort_values(score_col, ascending=False)
        top_score = float(rank_df.iloc[0][score_col]) if len(rank_df) else np.nan
        _plot_horizontal(rank_df, "cluster", score_col, "Endometriosis immune-pain hub ranking", "Composite score", OUT_FIG_RESIST, selected)
    top_lr_cluster = ""; top_lr_score = np.nan
    if not lr_df.empty and "score" in lr_df.columns:
        lr_sum = lr_df.groupby("cluster", as_index=False)["score"].sum().rename(columns={"score": "lr_total"}).sort_values("lr_total", ascending=False)
        if len(lr_sum):
            top_lr_cluster, top_lr_score = str(lr_sum.iloc[0]["cluster"]), float(lr_sum.iloc[0]["lr_total"])
        _plot_horizontal(lr_sum, "cluster", "lr_total", "Total T-cell suppression LR by cluster", "Total LR score", OUT_FIG_LR, selected)

    resist_hits = pca_recovered = np.nan
    sig_df = _safe_read(RESIST_SIG)
    if not pca_mark.empty and not sig_df.empty:
        resist_hits, pca_recovered = _discovery_heatmap(pca_mark, sig_df, lr_df, OUT_FIG_DISC)

    pseudo = _safe_read(PSEUDO_SUM)
    drug = _safe_read(DRUG_MASTER)
    comm_t, comm_n, comm_p = _safe_read(COMM_TCELL), _safe_read(COMM_NEURO), _safe_read(COMM_PGE2)
    summary = {
        "PCA_Silhouette": pca_sil, "Harmony_Silhouette": h_sil, "GenoRefine_Silhouette": g_sil,
        "PCA_ARI": pca_ari, "Harmony_ARI": h_ari, "GenoRefine_ARI": g_ari,
        "PCA_iLISI": pca_ilisi, "Harmony_iLISI": h_ilisi, "GenoRefine_iLISI": g_ilisi,
        "ARI_PCA_vs_GenoRefine": ari_between,
        "Marker_Overlap_Count": overlap, "PCA_Marker_Size": pca_sz, "GenoRefine_Marker_Size": geno_sz,
        "Selected_Immune_Pain_Hub_Cluster": selected, "Top_Hub_Score": top_score,
        "Top_TCell_LR_Cluster": top_lr_cluster, "Top_TCell_LR_Score": top_lr_score,
        "Resistance_Genes_Heatmap_Count": resist_hits, "PCA_Recovered_Hub_Genes": pca_recovered,
        "Pseudobulk_Comparisons_Run": len(pseudo) if not pseudo.empty else 0,
        "Drug_Master_Rows": len(drug) if not drug.empty else 0,
        "Communication_TCell_Rows": len(comm_t) if not comm_t.empty else 0,
        "Communication_Neuroimmune_Rows": len(comm_n) if not comm_n.empty else 0,
        "Communication_PGE2_Rows": len(comm_p) if not comm_p.empty else 0,
    }
    pd.DataFrame([summary]).to_csv(OUT_SUMMARY, index=False)
    OUT_TEXT.write_text(
        "# Endometriosis immune-pain hub pipeline summary\n\n"
        f"Selected immune-pain hub cluster: **{selected}**\n\n"
        f"Composite hub score: **{top_score}**\n\n"
        "Key v4 safeguards: log-normalized expression layers for scoring, counts layer for pseudobulk, "
        "PGE2 mediator-axis modeling instead of PTGS2→PTGER4 ligand-receptor scoring, and separate drug-prioritization evidence columns.\n",
        encoding="utf-8",
    )
    print(f"Summary saved: {OUT_SUMMARY}")
    print(f"Mechanism summary: {OUT_TEXT}")


if __name__ == "__main__":
    main()
