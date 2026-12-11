"""
SCRIPT: 02_endo_scanorama_genorefine_pipeline.py
PIPELINE STAGE: Endometriosis — PCA vs Scanorama vs Scanorama+GenoRefine benchmark/discovery branch

Purpose
-------
Runs three embeddings on the same preprocessed endometriosis AnnData object:

    1) PCA baseline
    2) Scanorama integration using donor/batch column only
    3) Scanorama + GenoRefine/GenoDR refinement

Then compares the three methods with:
    - Silhouette score: cluster separation/compactness in embedding space
    - ARI: agreement of unsupervised clusters with author cell-type labels
    - iLISI: donor/batch mixing using PID/donor column

Important metadata rule
-----------------------
For the Tan/HCA endometriosis atlas, sample_type_rename is tissue/lesion biology
(Ctrl, EuE, EcP, EcPA, EcO), not a technical batch. This script therefore uses:

    PID                 -> batch/donor column for Scanorama and iLISI
    celltype            -> primary annotation for ARI and plots
    celltype_main       -> optional broad annotation ARI
    sample_type_rename  -> tissue/lesion plotting/stratification only

Outputs
-------
./results/endo/tables/02_endo_embedding_benchmark_metrics.csv
./results/endo/tables/02_endo_embedding_selection_summary.csv
./results/endo/tables/02_endo_genorefine_labels_scanorama.csv
./results/endo/tables/02_endo_genorefine_markers_scanorama.csv
./results/endo/tables/02_endo_genorefine_plotting_table_scanorama.csv
./results/endo/tables/02_endo_scanorama_embedding.csv
./results/endo/tables/02_endo_scanorama_genorefine_embedding.csv
./results/endo/figures/02_endo_pca_scanorama_genorefine_panel.png

For downstream compatibility, the script also writes unsuffixed aliases:
./results/endo/tables/02_endo_genorefine_labels.csv
./results/endo/tables/02_endo_genorefine_markers.csv
./results/endo/tables/02_endo_genorefine_plotting_table.csv
"""

from __future__ import annotations

import os
import random
import shutil
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

random.seed(SEED)
np.random.seed(SEED)
try:
    import tensorflow as tf

    tf.random.set_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
except Exception:
    pass

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")
OUT_DIR_FIG = Path("./results/endo/figures")
OUT_DIR_TAB = Path("./results/endo/tables")
OUT_DIR_FIG.mkdir(parents=True, exist_ok=True)
OUT_DIR_TAB.mkdir(parents=True, exist_ok=True)

OUT_PANEL = OUT_DIR_FIG / "02_endo_pca_scanorama_genorefine_panel.png"
OUT_CLUSTERS = OUT_DIR_FIG / "02_endo_genorefine_clusters_scanorama.png"
OUT_CELLTYPE = OUT_DIR_FIG / "02_endo_genorefine_celltype_scanorama.png"
OUT_TISSUE = OUT_DIR_FIG / "02_endo_genorefine_tissue_scanorama.png"
OUT_BATCH = OUT_DIR_FIG / "02_endo_genorefine_batch_scanorama.png"
OUT_METRIC_BARS = OUT_DIR_FIG / "02_endo_embedding_benchmark_metrics.png"

OUT_METRICS = OUT_DIR_TAB / "02_endo_embedding_benchmark_metrics.csv"
OUT_SELECTION = OUT_DIR_TAB / "02_endo_embedding_selection_summary.csv"
OUT_META = OUT_DIR_TAB / "02_endo_scanorama_genorefine_metadata.csv"
OUT_LABELS = OUT_DIR_TAB / "02_endo_genorefine_labels_scanorama.csv"
OUT_MARKERS = OUT_DIR_TAB / "02_endo_genorefine_markers_scanorama.csv"
OUT_UMAP = OUT_DIR_TAB / "02_endo_genorefine_umap_scanorama.csv"
OUT_PLOTTING = OUT_DIR_TAB / "02_endo_genorefine_plotting_table_scanorama.csv"
OUT_SCAN_EMBED = OUT_DIR_TAB / "02_endo_scanorama_embedding.csv"
OUT_GENO_EMBED = OUT_DIR_TAB / "02_endo_scanorama_genorefine_embedding.csv"

# Downstream-compatible aliases. These let Script 03 read the chosen Scanorama
# GenoRefine output without needing to know the suffix.
ALIAS_LABELS = OUT_DIR_TAB / "02_endo_genorefine_labels.csv"
ALIAS_MARKERS = OUT_DIR_TAB / "02_endo_genorefine_markers.csv"
ALIAS_PLOTTING = OUT_DIR_TAB / "02_endo_genorefine_plotting_table.csv"

# -----------------------------------------------------------------------------
# Analysis config
# -----------------------------------------------------------------------------
N_HVG = 2000
N_PCS = 30
N_NEIGHBORS = 15
LEIDEN_RES = 0.5
GENODR_NDIM = 32
GENODR_NCLUST = 20
ILISI_K = 90

# Metrics on 100k+ cells can be slow. These use the same deterministic cell
# subset across methods, so method comparison remains fair. Set to None for full.
MAX_CELLS_FOR_SILHOUETTE: int | None = 30000
MAX_CELLS_FOR_ILISI: int | None = 50000

# Hard-coded Tan/HCA columns, with safe fallbacks below.
HARD_CODE_BATCH_COL = "PID"
HARD_CODE_ANN_COL = "celltype"
HARD_CODE_BROAD_ANN_COL = "celltype_main"
HARD_CODE_TISSUE_COL = "sample_type_rename"

CELLTYPE_COL_CANDIDATES = [
    "celltype", "cell_type", "CellType", "annotation", "annot", "author_annotation",
    "cell_type_fine", "cell_ontology_class", "Cell_Type", "subtype",
]
BROAD_CELLTYPE_COL_CANDIDATES = [
    "celltype_main", "cell_type_main", "cell_type_broad", "major_cell_type", "celltype_broad",
]
# Deliberately excludes sample_type_rename, tissue_type, tissue, lesion_type,
# condition, and group. Those are biological labels, not batch columns here.
BATCH_COL_CANDIDATES = [
    "PID", "donor_id", "DonorID", "donor", "patient_id", "patient", "pid",
    "batch", "Batch", "library", "run", "lane",
]
TISSUE_COL_CANDIDATES = [
    "sample_type_rename", "tissue_type", "sample_type", "tissue", "lesion_type", "condition", "group",
]

FORBIDDEN_BATCH_COLS = {
    "sample_type_rename", "tissue_type", "sample_type", "tissue", "lesion_type", "condition", "group"
}

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _find_exact_column(adata: sc.AnnData, preferred: str | None, candidates: Iterable[str]) -> str | None:
    """Exact, case-insensitive column matching only; avoids substring accidents."""
    lower_map = {c.lower(): c for c in adata.obs.columns}
    if preferred and preferred.lower() in lower_map:
        return lower_map[preferred.lower()]
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _safe_batch_col(adata: sc.AnnData) -> str | None:
    col = _find_exact_column(adata, HARD_CODE_BATCH_COL, BATCH_COL_CANDIDATES)
    if col and col.lower() in FORBIDDEN_BATCH_COLS:
        raise ValueError(
            f"Unsafe batch column selected: {col}. This is tissue/condition biology, not batch."
        )
    return col


def _copy_with_lognorm_X(adata: sc.AnnData) -> sc.AnnData:
    out = adata.copy()
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
    elif out.raw is not None:
        raw = out.raw.to_adata()
        raw.obs = out.obs.copy()
        out = raw
    else:
        print("   ! WARNING: lognorm layer/raw not found; using adata.X as expression.")
    return out


def _to_dense_array(X):
    if hasattr(X, "toarray"):
        return X.toarray()
    return np.asarray(X)


def _metric_subset_indices(n: int, max_n: int | None, seed: int) -> np.ndarray:
    idx = np.arange(n)
    if max_n is not None and n > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=max_n, replace=False)
        idx = np.sort(idx)
    return idx


def compute_ilisi_inverse_simpson(
    X,
    batch_labels,
    k: int = 90,
    metric: str = "euclidean",
    n_jobs: int = -1,
    subset_idx: np.ndarray | None = None,
) -> float:
    X = np.asarray(X)
    batch_labels = np.asarray(batch_labels).astype(str)
    if subset_idx is not None:
        X = X[subset_idx]
        batch_labels = batch_labels[subset_idx]

    if X.shape[0] < k + 1:
        k = max(5, min(k, X.shape[0] - 1))
    if X.shape[0] <= 5 or len(np.unique(batch_labels)) <= 1:
        return float("nan")

    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=n_jobs)
    nn.fit(X)
    neigh = nn.kneighbors(return_distance=False)

    vals = []
    for i in range(neigh.shape[0]):
        ids = neigh[i]
        ids = ids[ids != i][:k]
        if ids.size == 0:
            vals.append(1.0)
            continue
        labs = batch_labels[ids]
        _, counts = np.unique(labs, return_counts=True)
        p = counts / counts.sum()
        vals.append(1.0 / np.sum(p ** 2))
    return float(np.mean(vals))


def run_leiden(adata: sc.AnnData, rep_key: str, leiden_key: str) -> None:
    sc.pp.neighbors(adata, use_rep=rep_key, n_neighbors=N_NEIGHBORS, random_state=SEED)
    sc.tl.leiden(adata, resolution=LEIDEN_RES, key_added=leiden_key, random_state=SEED)


def compute_metrics(
    adata: sc.AnnData,
    rep_key: str,
    leiden_key: str,
    ann_col: str | None,
    broad_ann_col: str | None,
    batch_col: str | None,
    sil_idx: np.ndarray,
    ilisi_idx: np.ndarray,
) -> dict:
    X = np.asarray(adata.obsm[rep_key])
    y = adata.obs[leiden_key].astype(str).values

    # Silhouette: sampled, deterministic, same cells for every method.
    sil = np.nan
    y_s = y[sil_idx]
    X_s = X[sil_idx]
    vc = pd.Series(y_s).value_counts()
    valid_clusters = vc[vc >= 2].index
    mask = np.isin(y_s, valid_clusters)
    if len(np.unique(y_s[mask])) > 1:
        sil = float(silhouette_score(X_s[mask], y_s[mask]))

    # ARI against primary and broad author labels.
    ari = np.nan
    if ann_col is not None and ann_col in adata.obs.columns:
        y_true = adata.obs[ann_col].astype(str).values
        if len(np.unique(y_true)) > 1 and len(np.unique(y)) > 1:
            ari = float(adjusted_rand_score(y_true, y))

    ari_broad = np.nan
    if broad_ann_col is not None and broad_ann_col in adata.obs.columns:
        y_true_b = adata.obs[broad_ann_col].astype(str).values
        if len(np.unique(y_true_b)) > 1 and len(np.unique(y)) > 1:
            ari_broad = float(adjusted_rand_score(y_true_b, y))

    ilisi = np.nan
    if batch_col is not None and batch_col in adata.obs.columns:
        b = adata.obs[batch_col].astype(str).values
        if len(np.unique(b)) > 1:
            ilisi = compute_ilisi_inverse_simpson(X, b, k=ILISI_K, subset_idx=ilisi_idx)

    return {
        "Silhouette": sil,
        f"ARI_vs_{ann_col}" if ann_col else "ARI": ari,
        f"ARI_vs_{broad_ann_col}" if broad_ann_col else "ARI_broad": ari_broad,
        f"iLISI_{batch_col}_k{ILISI_K}" if batch_col else "iLISI": ilisi,
        "n_clusters": int(pd.Series(y).nunique()),
        "silhouette_n_cells": int(len(sil_idx)),
        "ilisi_n_cells": int(len(ilisi_idx)),
    }


def _coerce_embedding_to_nobs_by_dims(Z, n_obs: int, context: str) -> np.ndarray:
    if hasattr(Z, "to_numpy"):
        X = Z.to_numpy()
    else:
        X = np.asarray(Z)
    X = np.asarray(X)
    if X.ndim > 2:
        X = np.squeeze(X)
    if X.ndim == 1:
        if X.shape[0] == int(n_obs):
            X = X[:, None]
        else:
            raise ValueError(f"{context}: unexpected 1D embedding shape {X.shape}")
    if X.ndim != 2:
        raise ValueError(f"{context}: unexpected embedding ndim={X.ndim}, shape={X.shape}")
    if X.shape[0] == int(n_obs):
        return X
    if X.shape[1] == int(n_obs):
        print(f"   > {context}: transposing output from {X.shape} to ({n_obs}, {X.shape[0]})")
        return X.T
    raise ValueError(f"{context}: cannot align embedding to n_obs={n_obs}. Got {X.shape}")


def run_scanorama_integration(adata: sc.AnnData, batch_col: str) -> np.ndarray:
    if batch_col not in adata.obs.columns:
        raise RuntimeError(f"Batch column '{batch_col}' not found in adata.obs")
    try:
        import scanorama
    except Exception as e:
        raise ImportError(f"scanorama is not available. Install it with: pip install scanorama. Error: {e}")

    orig_names = pd.Index(adata.obs_names.astype(str))
    batch_vals = adata.obs[batch_col].astype(str)
    batches = []
    for b in batch_vals.unique():
        sub = adata[batch_vals == b].copy()
        sub.obs_names = sub.obs_names.astype(str)
        batches.append(sub)
    print(f"   > Scanorama batches from {batch_col}: {len(batches)}")

    corrected_list = scanorama.correct_scanpy(batches, return_dimred=True, hvg=None)
    adata_int = sc.concat(corrected_list, join="outer", merge="same", index_unique=None)
    adata_int.obs_names = adata_int.obs_names.astype(str)

    if "X_scanorama" not in adata_int.obsm:
        raise RuntimeError("Scanorama did not return obsm['X_scanorama'].")

    common = orig_names.intersection(adata_int.obs_names)
    if len(common) != len(orig_names):
        raise RuntimeError(
            f"Scanorama cell mismatch: expected {len(orig_names)} cells, recovered {len(common)}."
        )
    adata_int = adata_int[orig_names].copy()
    X_scan = _coerce_embedding_to_nobs_by_dims(adata_int.obsm["X_scanorama"], adata.n_obs, "X_scanorama")
    X_scan = np.nan_to_num(X_scan, nan=0.0, posinf=0.0, neginf=0.0)
    return X_scan


def run_genodr_on_matrix(X: np.ndarray) -> np.ndarray:
    try:
        import genomap.genoDR as gp
    except Exception as e:
        raise ImportError(f"genomap.genoDR is not available in this environment. Error: {e}")

    X = np.asarray(X)
    n_dim = int(min(GENODR_NDIM, X.shape[1]))
    Z = gp.genoDR(X, n_dim=n_dim, n_clusters=GENODR_NCLUST, colNum=30, rowNum=30)
    Z = _coerce_embedding_to_nobs_by_dims(Z, X.shape[0], "X_scanorama_genodr")
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)


def save_embedding_csv(adata: sc.AnnData, rep_key: str, out_path: Path) -> None:
    X = np.asarray(adata.obsm[rep_key])
    cols = [f"{rep_key}_{i+1}" for i in range(X.shape[1])]
    pd.DataFrame(X, index=adata.obs_names.astype(str), columns=cols).to_csv(out_path)
    print(f"Saved embedding: {out_path}")


def save_umap_csv(adata: sc.AnnData, out_path: Path) -> None:
    coords = np.asarray(adata.obsm["X_umap"])
    pd.DataFrame(coords, index=adata.obs_names.astype(str), columns=["UMAP1", "UMAP2"]).to_csv(out_path)


def save_plotting_table(
    adata: sc.AnnData,
    out_path: Path,
    ann_col: str | None,
    broad_ann_col: str | None,
    tissue_col: str | None,
    batch_col: str | None,
) -> None:
    coords = np.asarray(adata.obsm["X_umap"])
    df = pd.DataFrame(coords, index=adata.obs_names.astype(str), columns=["UMAP1", "UMAP2"])
    df["leiden_geno"] = adata.obs["leiden_scanorama_genodr"].astype(str).values
    df["leiden_scanorama"] = adata.obs["leiden_scanorama"].astype(str).values
    df["leiden_pca"] = adata.obs["leiden_pca"].astype(str).values
    for col in [ann_col, broad_ann_col, tissue_col, batch_col]:
        if col and col in adata.obs.columns and col not in df.columns:
            df[col] = adata.obs[col].astype(str).values
    df.to_csv(out_path)
    print(f"Saved plotting table: {out_path}")


def plot_umap(adata: sc.AnnData, color: list[str] | str, out_path: Path, title: str | None = None) -> None:
    sc.pl.umap(adata, color=color, show=False, wspace=0.4, legend_loc="right margin")
    if title:
        plt.suptitle(title)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _make_color_map(labels) -> tuple[dict[str, tuple], list[Line2D], list[str]]:
    labels = pd.Series(labels).astype(str)
    categories = sorted(labels.unique().tolist())
    cmap = plt.get_cmap("tab20", max(1, len(categories)))
    color_map = {cat: cmap(i % 20) for i, cat in enumerate(categories)}
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=5,
               markerfacecolor=color_map[cat], markeredgecolor="none", label=cat)
        for cat in categories
    ]
    return color_map, handles, categories


def _umap_from_rep(adata: sc.AnnData, rep_key: str) -> np.ndarray:
    tmp = adata.copy()
    sc.pp.neighbors(tmp, use_rep=rep_key, n_neighbors=N_NEIGHBORS, random_state=SEED)
    sc.tl.umap(tmp, random_state=SEED)
    return np.asarray(tmp.obsm["X_umap"])


def plot_three_panel(adata: sc.AnnData, ann_col: str | None, out_path: Path) -> None:
    if ann_col and ann_col in adata.obs.columns:
        label_series = adata.obs[ann_col].astype(str).values
    else:
        label_series = adata.obs["leiden_scanorama_genodr"].astype(str).values
        ann_col = "leiden_scanorama_genodr"

    color_map, handles, categories = _make_color_map(label_series)
    coords_pca = _umap_from_rep(adata, "X_pca")
    coords_scan = _umap_from_rep(adata, "X_scanorama")
    coords_geno = np.asarray(adata.obsm["X_umap"])
    cluster_labels = adata.obs["leiden_scanorama_genodr"].astype(str).values

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    panels = [("PCA", coords_pca), ("Scanorama", coords_scan), ("Scanorama + GenoRefine", coords_geno)]
    for ax, (title, coords) in zip(axes, panels):
        for cat in categories:
            mask = label_series == cat
            ax.scatter(coords[mask, 0], coords[mask, 1], s=3, c=[color_map[cat]], linewidths=0,
                       alpha=0.75, rasterized=True)
        ax.set_title(title, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])

    # Label GenoRefine clusters in the last panel.
    ax = axes[2]
    for cl in sorted(set(cluster_labels), key=str):
        mask = cluster_labels == cl
        if np.sum(mask) == 0:
            continue
        ax.text(coords_geno[mask, 0].mean(), coords_geno[mask, 1].mean(), cl, fontsize=8, color="black")

    fig.legend(handles=handles, labels=[h.get_label() for h in handles], loc="center left",
               bbox_to_anchor=(0.86, 0.5), frameon=False, title=ann_col, fontsize=8,
               title_fontsize=9, ncol=1)
    fig.subplots_adjust(right=0.82, wspace=0.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_metric_bars(metrics_df: pd.DataFrame, out_path: Path) -> None:
    metric_cols = [c for c in metrics_df.columns if c.startswith("ARI_vs_") or c.startswith("iLISI_")]
    metric_cols = ["Silhouette"] + metric_cols
    metric_cols = [c for c in metric_cols if c in metrics_df.columns]
    n = len(metric_cols)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(max(5, 4 * n), 4))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, metric_cols):
        vals = pd.to_numeric(metrics_df[col], errors="coerce")
        ax.bar(metrics_df["Stage"].astype(str), vals)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def add_ranks_and_selection(metrics_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = metrics_df.copy()
    score_cols = ["Silhouette"] + [c for c in df.columns if c.startswith("ARI_vs_") or c.startswith("iLISI_")]
    score_cols = [c for c in score_cols if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any()]

    for col in score_cols:
        df[f"rank_{col}"] = pd.to_numeric(df[col], errors="coerce").rank(ascending=False, method="min")
    rank_cols = [f"rank_{c}" for c in score_cols]
    df["mean_metric_rank"] = df[rank_cols].mean(axis=1, skipna=True) if rank_cols else np.nan
    df["best_by_silhouette"] = False
    if "Silhouette" in df.columns and pd.to_numeric(df["Silhouette"], errors="coerce").notna().any():
        df.loc[pd.to_numeric(df["Silhouette"], errors="coerce").idxmax(), "best_by_silhouette"] = True
    df["best_by_mean_rank"] = False
    if df["mean_metric_rank"].notna().any():
        df.loc[df["mean_metric_rank"].idxmin(), "best_by_mean_rank"] = True

    rows = []
    for col in score_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().any():
            ix = vals.idxmax()
            rows.append({"criterion": f"best_{col}", "selected_stage": df.loc[ix, "Stage"], "value": vals.loc[ix]})
    if df["mean_metric_rank"].notna().any():
        ix = df["mean_metric_rank"].idxmin()
        rows.append({"criterion": "best_mean_rank_across_available_metrics", "selected_stage": df.loc[ix, "Stage"], "value": df.loc[ix, "mean_metric_rank"]})
    if "Silhouette" in df.columns:
        vals = pd.to_numeric(df["Silhouette"], errors="coerce")
        if vals.notna().any():
            ix = vals.idxmax()
            rows.append({"criterion": "recommended_for_cluster_separation", "selected_stage": df.loc[ix, "Stage"], "value": vals.loc[ix]})
    return df, pd.DataFrame(rows)


def copy_alias(src: Path, dst: Path) -> None:
    try:
        shutil.copyfile(src, dst)
    except Exception as e:
        print(f"   ! Could not write alias {dst}: {e}")

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    print("--- 02: ENDOMETRIOSIS PCA vs SCANORAMA vs SCANORAMA+GENOREFINE ---")
    print(f"Seed: {SEED}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data: {DATA_PATH}. Run 00_endo_preprocessing.py first.")

    adata0 = sc.read_h5ad(DATA_PATH)
    adata0.obs_names = adata0.obs_names.astype(str)
    adata0.var_names = adata0.var_names.astype(str)
    adata0.var_names_make_unique()

    ann_col = _find_exact_column(adata0, HARD_CODE_ANN_COL, CELLTYPE_COL_CANDIDATES)
    broad_ann_col = _find_exact_column(adata0, HARD_CODE_BROAD_ANN_COL, BROAD_CELLTYPE_COL_CANDIDATES)
    tissue_col = _find_exact_column(adata0, HARD_CODE_TISSUE_COL, TISSUE_COL_CANDIDATES)
    batch_col = _safe_batch_col(adata0)

    print(f"Annotation column for ARI:       {ann_col or 'None'}")
    print(f"Broad annotation column for ARI: {broad_ann_col or 'None'}")
    print(f"Tissue column for plots only:    {tissue_col or 'None'}")
    print(f"Batch/donor column:              {batch_col or 'None'}")

    if not batch_col:
        raise ValueError("No safe donor/batch column found. For this dataset, expected PID.")

    # Work on log-normalized expression only. Full object is kept for full-gene marker DE.
    adata_full = _copy_with_lognorm_X(adata0)

    print("\n[STAGE 0] HVG selection on log-normalized expression")
    hvg_kwargs = {"n_top_genes": min(N_HVG, adata_full.n_vars)}
    if batch_col and batch_col in adata_full.obs.columns:
        hvg_kwargs["batch_key"] = batch_col
    sc.pp.highly_variable_genes(adata_full, **hvg_kwargs)
    hvg_mask = adata_full.var["highly_variable"].values
    adata = adata_full[:, hvg_mask].copy()
    print(f"HVGs used for embeddings: {adata.n_vars}")

    # Shared deterministic metric subsets.
    sil_idx = _metric_subset_indices(adata.n_obs, MAX_CELLS_FOR_SILHOUETTE, SEED + 100)
    ilisi_idx = _metric_subset_indices(adata.n_obs, MAX_CELLS_FOR_ILISI, SEED + 200)

    print("\n[STAGE 1] PCA baseline")
    adata_pca = adata.copy()
    sc.pp.scale(adata_pca, max_value=10)
    n_comps = max(2, min(N_PCS, adata_pca.n_obs - 1, adata_pca.n_vars - 1))
    sc.tl.pca(adata_pca, svd_solver="arpack", n_comps=n_comps, random_state=SEED)
    adata.obsm["X_pca"] = np.asarray(adata_pca.obsm["X_pca"])
    run_leiden(adata, "X_pca", "leiden_pca")

    print("\n[STAGE 2] Scanorama integration")
    adata.obsm["X_scanorama"] = run_scanorama_integration(adata, batch_col)
    run_leiden(adata, "X_scanorama", "leiden_scanorama")
    save_embedding_csv(adata, "X_scanorama", OUT_SCAN_EMBED)

    print("\n[STAGE 3] Scanorama + GenoRefine")
    adata.obsm["X_scanorama_genodr"] = run_genodr_on_matrix(adata.obsm["X_scanorama"])
    run_leiden(adata, "X_scanorama_genodr", "leiden_scanorama_genodr")
    save_embedding_csv(adata, "X_scanorama_genodr", OUT_GENO_EMBED)

    print("\n[METRICS] Computing Silhouette, ARI, and iLISI")
    metric_rows = []
    for stage, rep, leiden in [
        ("PCA", "X_pca", "leiden_pca"),
        ("Scanorama", "X_scanorama", "leiden_scanorama"),
        ("Scanorama+GenoRefine", "X_scanorama_genodr", "leiden_scanorama_genodr"),
    ]:
        row = {
            "Stage": stage,
            "Embedding": rep,
            "Leiden": leiden,
            "n_cells": adata.n_obs,
            "n_hvg": adata.n_vars,
            "batch_col": batch_col,
            "annotation_col": ann_col or "",
            "broad_annotation_col": broad_ann_col or "",
            "tissue_col_not_batch": tissue_col or "",
        }
        row.update(compute_metrics(adata, rep, leiden, ann_col, broad_ann_col, batch_col, sil_idx, ilisi_idx))
        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df, selection_df = add_ranks_and_selection(metrics_df)
    metrics_df.to_csv(OUT_METRICS, index=False)
    selection_df.to_csv(OUT_SELECTION, index=False)
    print(metrics_df.to_string(index=False))
    print(f"Saved metrics: {OUT_METRICS}")
    print(f"Saved selection summary: {OUT_SELECTION}")

    print("\n[OUTPUTS] UMAPs, labels, plotting table")
    sc.pp.neighbors(adata, use_rep="X_scanorama_genodr", n_neighbors=N_NEIGHBORS, random_state=SEED)
    sc.tl.umap(adata, random_state=SEED)
    save_umap_csv(adata, OUT_UMAP)
    save_plotting_table(adata, OUT_PLOTTING, ann_col, broad_ann_col, tissue_col, batch_col)

    labels_df = pd.DataFrame(index=adata.obs_names.astype(str))
    labels_df["leiden_geno"] = adata.obs["leiden_scanorama_genodr"].astype(str).values
    labels_df["leiden_scanorama_genodr"] = adata.obs["leiden_scanorama_genodr"].astype(str).values
    labels_df["leiden_scanorama"] = adata.obs["leiden_scanorama"].astype(str).values
    labels_df["leiden_pca"] = adata.obs["leiden_pca"].astype(str).values
    labels_df.to_csv(OUT_LABELS)
    print(f"Saved labels: {OUT_LABELS}")

    # Full-gene marker DE for downstream module/drug scripts.
    print("\n[OUTPUTS] Marker genes for Scanorama+GenoRefine clusters on full log-normalized expression")
    adata_full.obs["leiden_geno"] = labels_df.loc[adata_full.obs_names.astype(str), "leiden_geno"].astype(str).values
    sc.tl.rank_genes_groups(adata_full, "leiden_geno", method="wilcoxon", use_raw=False)
    all_markers = []
    for cl in sorted(adata_full.obs["leiden_geno"].astype(str).unique(), key=str):
        df_cl = sc.get.rank_genes_groups_df(adata_full, group=cl).head(50)
        df_cl["cluster"] = cl
        all_markers.append(df_cl)
    pd.concat(all_markers, ignore_index=True).to_csv(OUT_MARKERS, index=False)
    print(f"Saved markers: {OUT_MARKERS}")

    # Figures.
    plot_umap(adata, "leiden_scanorama_genodr", OUT_CLUSTERS, "Scanorama + GenoRefine clusters")
    if ann_col:
        plot_umap(adata, ann_col, OUT_CELLTYPE, f"{ann_col}")
    if tissue_col:
        plot_umap(adata, tissue_col, OUT_TISSUE, f"{tissue_col} (tissue/lesion, not batch)")
    if batch_col:
        plot_umap(adata, batch_col, OUT_BATCH, f"{batch_col} (donor/batch)")
    plot_three_panel(adata, ann_col, OUT_PANEL)
    plot_metric_bars(metrics_df, OUT_METRIC_BARS)

    # Downstream aliases.
    copy_alias(OUT_LABELS, ALIAS_LABELS)
    copy_alias(OUT_MARKERS, ALIAS_MARKERS)
    copy_alias(OUT_PLOTTING, ALIAS_PLOTTING)

    # Metadata.
    pd.DataFrame([{
        "script": "02_endo_scanorama_genorefine_pipeline.py",
        "integrator": "scanorama",
        "refinement": "GenoRefine/GenoDR",
        "data_path": str(DATA_PATH),
        "n_cells": adata.n_obs,
        "n_genes_full": adata_full.n_vars,
        "n_hvg": adata.n_vars,
        "n_pcs": n_comps,
        "n_neighbors": N_NEIGHBORS,
        "leiden_resolution": LEIDEN_RES,
        "genodr_n_dim": GENODR_NDIM,
        "genodr_n_clusters_param": GENODR_NCLUST,
        "n_genorefine_clusters_observed": int(labels_df["leiden_geno"].nunique()),
        "annotation_col": ann_col or "",
        "broad_annotation_col": broad_ann_col or "",
        "batch_col_scanorama_ilisi": batch_col,
        "tissue_col_plot_only": tissue_col or "",
        "forbidden_batch_cols": ";".join(sorted(FORBIDDEN_BATCH_COLS)),
        "silhouette_sample_size": "full" if MAX_CELLS_FOR_SILHOUETTE is None else MAX_CELLS_FOR_SILHOUETTE,
        "ilisi_sample_size": "full" if MAX_CELLS_FOR_ILISI is None else MAX_CELLS_FOR_ILISI,
        "metrics_csv": str(OUT_METRICS),
        "labels_csv": str(OUT_LABELS),
        "markers_csv": str(OUT_MARKERS),
        "plotting_table_csv": str(OUT_PLOTTING),
        "downstream_alias_labels": str(ALIAS_LABELS),
        "downstream_alias_markers": str(ALIAS_MARKERS),
        "downstream_alias_plotting": str(ALIAS_PLOTTING),
    }]).to_csv(OUT_META, index=False)

    print("\n--- COMPLETE ---")
    print(f"Primary metrics table:      {OUT_METRICS}")
    print(f"Selected-stage summary:     {OUT_SELECTION}")
    print(f"GenoRefine labels:          {OUT_LABELS}")
    print(f"Downstream labels alias:    {ALIAS_LABELS}")
    print(f"GenoRefine markers:         {OUT_MARKERS}")
    print(f"Downstream markers alias:   {ALIAS_MARKERS}")
    print(f"Comparison figure:          {OUT_PANEL}")


if __name__ == "__main__":
    main()
