"""
SCRIPT: 02_endo_embedding_benchmark_pipeline.py
PIPELINE STAGE: Endometriosis — unified embedding benchmark/discovery branch

Purpose
-------
Runs five embeddings on the SAME preprocessed endometriosis AnnData object,
using the SAME highly-variable gene set and the SAME metric subsamples:

    1) PCA
    2) Harmony
    3) Harmony + GenoRefine/GenoDR
    4) Scanorama
    5) Scanorama + GenoRefine/GenoDR

Then compares the methods with:
    - Silhouette score: cluster compactness/separation in embedding space
    - ARI: agreement of Leiden clusters with author cell-type labels
    - iLISI: donor/batch mixing using PID/donor column

Important metadata rule
-----------------------
For the Tan/HCA endometriosis atlas, sample_type_rename is tissue/lesion biology
(Ctrl, EuE, EcP, EcPA, EcO), NOT technical batch. This script therefore uses:

    PID                 -> donor/batch column for Harmony/Scanorama/iLISI
    celltype            -> primary annotation for ARI and plots
    celltype_main       -> optional broad annotation ARI
    sample_type_rename  -> tissue/lesion plotting/stratification only

Downstream behavior
-------------------
The script writes all method labels plus a selected downstream alias:

    02_endo_all_method_labels.csv
    02_endo_selected_method_metadata.csv
    02_endo_genorefine_labels.csv              # downstream alias for Script 03
    02_endo_genorefine_markers.csv             # downstream alias for Script 03
    02_endo_genorefine_plotting_table.csv      # downstream alias for Script 03

By default, the selected downstream method is the method with the highest
Silhouette score among successfully-computed methods. Change SELECTION_METRIC
if you want a different rule.
"""

from __future__ import annotations

import os
import random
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
from sklearn.preprocessing import StandardScaler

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

# Main benchmark outputs
OUT_METRICS = OUT_DIR_TAB / "02_endo_embedding_benchmark_metrics.csv"
OUT_SELECTION = OUT_DIR_TAB / "02_endo_embedding_selection_summary.csv"
OUT_HVG = OUT_DIR_TAB / "02_endo_embedding_hvg_genes.csv"
OUT_ALL_LABELS = OUT_DIR_TAB / "02_endo_all_method_labels.csv"
OUT_SELECTED_META = OUT_DIR_TAB / "02_endo_selected_method_metadata.csv"
OUT_META = OUT_DIR_TAB / "02_endo_embedding_benchmark_metadata.csv"
OUT_BATCH_SUMMARY = OUT_DIR_TAB / "02_endo_batch_summary_PID.csv"
OUT_BATCH_TISSUE = OUT_DIR_TAB / "02_endo_batch_by_tissue_counts.csv"
OUT_BATCH_CELLTYPE = OUT_DIR_TAB / "02_endo_batch_by_celltype_counts.csv"

# Downstream-compatible selected outputs. These names intentionally match the
# downstream v4/v4.1 Script 03 input convention.
OUT_LABELS_ALIAS = OUT_DIR_TAB / "02_endo_genorefine_labels.csv"
OUT_MARKERS_ALIAS = OUT_DIR_TAB / "02_endo_genorefine_markers.csv"
OUT_PLOTTING_ALIAS = OUT_DIR_TAB / "02_endo_genorefine_plotting_table.csv"
OUT_UMAP_ALIAS = OUT_DIR_TAB / "02_endo_genorefine_umap.csv"

# Method-specific embeddings
OUT_EMBEDDINGS = {
    "PCA": OUT_DIR_TAB / "02_endo_pca_embedding.csv",
    "Harmony": OUT_DIR_TAB / "02_endo_harmony_embedding.csv",
    "Harmony+GenoRefine": OUT_DIR_TAB / "02_endo_harmony_genorefine_embedding.csv",
    "Scanorama": OUT_DIR_TAB / "02_endo_scanorama_embedding.csv",
    "Scanorama+GenoRefine": OUT_DIR_TAB / "02_endo_scanorama_genorefine_embedding.csv",
}

# Figures
OUT_METRIC_BARS = OUT_DIR_FIG / "02_endo_embedding_benchmark_metrics.png"
OUT_SELECTED_CLUSTER_UMAP = OUT_DIR_FIG / "02_endo_selected_embedding_clusters.png"
OUT_SELECTED_CELLTYPE_UMAP = OUT_DIR_FIG / "02_endo_selected_embedding_celltype.png"
OUT_SELECTED_TISSUE_UMAP = OUT_DIR_FIG / "02_endo_selected_embedding_tissue.png"
OUT_SELECTED_BATCH_UMAP = OUT_DIR_FIG / "02_endo_selected_embedding_batch.png"
OUT_FIVE_PANEL_CELLTYPE = OUT_DIR_FIG / "02_endo_embedding_five_method_celltype_panel.png"
OUT_FIVE_PANEL_CLUSTERS = OUT_DIR_FIG / "02_endo_embedding_five_method_cluster_panel.png"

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
SCANORAMA_DIMRED = N_PCS  # keep raw Scanorama dimensionality comparable to PCA/Harmony
STANDARDIZE_EMBEDDINGS_FOR_METRICS = True  # fair SIL/iLISI across methods with different scales

# Metrics on 100k+ cells can be slow. These use the same deterministic subset
# across methods, so method comparison remains fair. Set to None for full.
MAX_CELLS_FOR_SILHOUETTE: int | None = 30000
MAX_CELLS_FOR_ILISI: int | None = 30000

# Downstream selected method rule. Higher is better for all three core metrics.
# Recommended: "Silhouette" for cluster separation.
SELECTION_METRIC = "Silhouette"

# UMAP panels are useful for reviewers but can take time on 100k+ cells.
MAKE_FIVE_METHOD_PANELS = True

# Hard-coded Tan/HCA columns, with exact-match fallbacks below.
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
# condition, sample_type, and group. Those are biological labels, not batch here.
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
# Method definitions
# -----------------------------------------------------------------------------
METHODS = [
    {
        "stage": "PCA",
        "rep": "X_pca",
        "leiden": "leiden_pca",
        "needs_genorefine": False,
    },
    {
        "stage": "Harmony",
        "rep": "X_harmony",
        "leiden": "leiden_harmony",
        "needs_genorefine": False,
    },
    {
        "stage": "Harmony+GenoRefine",
        "rep": "X_harmony_genorefine",
        "leiden": "leiden_harmony_genorefine",
        "needs_genorefine": True,
    },
    {
        "stage": "Scanorama",
        "rep": "X_scanorama",
        "leiden": "leiden_scanorama",
        "needs_genorefine": False,
    },
    {
        "stage": "Scanorama+GenoRefine",
        "rep": "X_scanorama_genorefine",
        "leiden": "leiden_scanorama_genorefine",
        "needs_genorefine": True,
    },
]
STAGE_TO_REP = {m["stage"]: m["rep"] for m in METHODS}
STAGE_TO_LEIDEN = {m["stage"]: m["leiden"] for m in METHODS}

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _find_exact_column(adata: sc.AnnData, preferred: str | None, candidates: Iterable[str]) -> str | None:
    """Exact, case-insensitive matching only; avoids substring accidents."""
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


def _metric_subset_indices(n: int, max_n: int | None, seed: int) -> np.ndarray:
    idx = np.arange(n)
    if max_n is not None and n > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=max_n, replace=False)
        idx = np.sort(idx)
    return idx


def _embedding_for_metrics(X: np.ndarray) -> np.ndarray:
    """Return a metric-safe embedding.

    Raw embeddings from PCA, Harmony, and Scanorama can differ in scale,
    orientation, and dimensionality. Silhouette and iLISI are distance-based,
    so for a reviewer-facing comparison we standardize each embedding column
    before computing metrics. This does not alter saved embeddings or Leiden
    labels; it only makes ARI/SIL/iLISI evaluation more comparable.
    """
    X = np.asarray(X, dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D embedding for metrics, got shape={X.shape}")
    # Drop constant dimensions before scaling.
    keep = np.nanstd(X, axis=0) > 1e-12
    if np.any(keep):
        X = X[:, keep]
    if STANDARDIZE_EMBEDDINGS_FOR_METRICS and X.shape[1] > 0:
        X = StandardScaler(with_mean=True, with_std=True).fit_transform(X)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def _write_batch_composition_tables(adata: sc.AnnData, batch_col: str, tissue_col: str | None, ann_col: str | None) -> None:
    """Save batch-size and batch-composition diagnostics."""
    rows = []
    bvals = adata.obs[batch_col].astype(str)
    for b, sub in adata.obs.groupby(bvals, observed=False):
        row = {"batch_col": batch_col, "batch": str(b), "n_cells": int(sub.shape[0])}
        if tissue_col and tissue_col in adata.obs.columns:
            row["n_tissue_types"] = int(sub[tissue_col].astype(str).nunique())
            row["dominant_tissue"] = str(sub[tissue_col].astype(str).value_counts().index[0])
        if ann_col and ann_col in adata.obs.columns:
            row["n_celltypes"] = int(sub[ann_col].astype(str).nunique())
            row["dominant_celltype"] = str(sub[ann_col].astype(str).value_counts().index[0])
        rows.append(row)
    pd.DataFrame(rows).sort_values("n_cells", ascending=False).to_csv(OUT_BATCH_SUMMARY, index=False)

    if tissue_col and tissue_col in adata.obs.columns:
        pd.crosstab(adata.obs[batch_col].astype(str), adata.obs[tissue_col].astype(str)).to_csv(OUT_BATCH_TISSUE)
    if ann_col and ann_col in adata.obs.columns:
        pd.crosstab(adata.obs[batch_col].astype(str), adata.obs[ann_col].astype(str)).to_csv(OUT_BATCH_CELLTYPE)
    print(f"Saved batch summary: {OUT_BATCH_SUMMARY}")
    if tissue_col and tissue_col in adata.obs.columns:
        print(f"Saved batch×tissue counts: {OUT_BATCH_TISSUE}")
    if ann_col and ann_col in adata.obs.columns:
        print(f"Saved batch×celltype counts: {OUT_BATCH_CELLTYPE}")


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
    stage: str,
    rep_key: str,
    leiden_key: str,
    ann_col: str | None,
    broad_ann_col: str | None,
    batch_col: str | None,
    sil_idx: np.ndarray,
    ilisi_idx: np.ndarray,
) -> dict:
    X_raw = np.asarray(adata.obsm[rep_key])
    X = _embedding_for_metrics(X_raw)
    y = adata.obs[leiden_key].astype(str).values

    sil = np.nan
    y_s = y[sil_idx]
    X_s = X[sil_idx]
    vc = pd.Series(y_s).value_counts()
    valid_clusters = vc[vc >= 2].index
    mask = np.isin(y_s, valid_clusters)
    if len(np.unique(y_s[mask])) > 1:
        sil = float(silhouette_score(X_s[mask], y_s[mask]))

    ari = np.nan
    ari_col = f"ARI_vs_{ann_col}" if ann_col else "ARI"
    if ann_col is not None and ann_col in adata.obs.columns:
        y_true = adata.obs[ann_col].astype(str).values
        if len(np.unique(y_true)) > 1 and len(np.unique(y)) > 1:
            ari = float(adjusted_rand_score(y_true, y))

    ari_broad = np.nan
    ari_broad_col = f"ARI_vs_{broad_ann_col}" if broad_ann_col else "ARI_broad"
    if broad_ann_col is not None and broad_ann_col in adata.obs.columns:
        y_true_b = adata.obs[broad_ann_col].astype(str).values
        if len(np.unique(y_true_b)) > 1 and len(np.unique(y)) > 1:
            ari_broad = float(adjusted_rand_score(y_true_b, y))

    ilisi = np.nan
    ilisi_norm = np.nan
    ilisi_col = f"iLISI_{batch_col}_k{ILISI_K}" if batch_col else "iLISI"
    if batch_col is not None and batch_col in adata.obs.columns:
        b = adata.obs[batch_col].astype(str).values
        n_batch = len(np.unique(b))
        if n_batch > 1:
            ilisi = compute_ilisi_inverse_simpson(X, b, k=ILISI_K, subset_idx=ilisi_idx)
            if np.isfinite(ilisi):
                ilisi_norm = float((ilisi - 1.0) / max(1.0, n_batch - 1.0))
    else:
        n_batch = 0

    return {
        "Stage": stage,
        "Embedding": rep_key,
        "Leiden": leiden_key,
        "Status": "ok",
        "Error": "",
        "n_cells": int(adata.n_obs),
        "n_hvg": int(adata.n_vars),
        "n_embedding_dims": int(X_raw.shape[1]),
        "n_metric_dims_after_standardization": int(X.shape[1]),
        "n_clusters": int(pd.Series(y).nunique()),
        "Silhouette": sil,
        ari_col: ari,
        ari_broad_col: ari_broad,
        ilisi_col: ilisi,
        "iLISI_normalized_0_to_1": ilisi_norm,
        "n_batch_categories": int(n_batch),
        "silhouette_n_cells": int(len(sil_idx)),
        "ilisi_n_cells": int(len(ilisi_idx)),
    }


def run_harmony_integration(adata: sc.AnnData, batch_col: str) -> np.ndarray:
    if batch_col not in adata.obs.columns:
        raise RuntimeError(f"Batch column '{batch_col}' not found in adata.obs")
    if "X_pca" not in adata.obsm:
        raise RuntimeError("X_pca must exist before running Harmony.")
    try:
        import harmonypy as hm
    except Exception as e:
        raise ImportError(f"harmonypy is not available. Install it with: pip install harmonypy. Error: {e}")

    meta = adata.obs.copy()
    meta[batch_col] = meta[batch_col].astype(str).values
    X_pca = np.nan_to_num(np.asarray(adata.obsm["X_pca"]), nan=0.0, posinf=0.0, neginf=0.0)
    ho = hm.run_harmony(X_pca, meta, [batch_col])
    X_h = _coerce_embedding_to_nobs_by_dims(ho.Z_corr, adata.n_obs, "X_harmony")
    return np.nan_to_num(X_h, nan=0.0, posinf=0.0, neginf=0.0)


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

    # Keep Scanorama dimensionality comparable to PCA/Harmony. Older Scanorama
    # versions may not accept dimred; if so, we truncate after integration.
    try:
        corrected_list = scanorama.correct_scanpy(
            batches, return_dimred=True, hvg=None, dimred=SCANORAMA_DIMRED
        )
    except TypeError:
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
    if X_scan.shape[1] > SCANORAMA_DIMRED:
        print(f"   > Truncating X_scanorama from {X_scan.shape[1]} to {SCANORAMA_DIMRED} dims for fair benchmarking")
        X_scan = X_scan[:, :SCANORAMA_DIMRED]
    return np.nan_to_num(X_scan, nan=0.0, posinf=0.0, neginf=0.0)


def run_genodr_on_matrix(X: np.ndarray, context: str) -> np.ndarray:
    try:
        import genomap.genoDR as gp
    except Exception as e:
        raise ImportError(f"genomap.genoDR is not available in this environment. Error: {e}")

    X = np.asarray(X)
    n_dim = int(min(GENODR_NDIM, X.shape[1]))
    Z = gp.genoDR(X, n_dim=n_dim, n_clusters=GENODR_NCLUST, colNum=30, rowNum=30)
    Z = _coerce_embedding_to_nobs_by_dims(Z, X.shape[0], context)
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)


def save_embedding_csv(adata: sc.AnnData, rep_key: str, out_path: Path) -> None:
    X = np.asarray(adata.obsm[rep_key])
    cols = [f"{rep_key}_{i+1}" for i in range(X.shape[1])]
    pd.DataFrame(X, index=adata.obs_names.astype(str), columns=cols).to_csv(out_path)
    print(f"Saved embedding: {out_path}")


def save_umap_csv(adata: sc.AnnData, out_path: Path) -> None:
    coords = np.asarray(adata.obsm["X_umap"])
    pd.DataFrame(coords, index=adata.obs_names.astype(str), columns=["UMAP1", "UMAP2"]).to_csv(out_path)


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


def plot_five_panel(adata: sc.AnnData, mode: str, ann_col: str | None, out_path: Path) -> None:
    """mode='celltype' or 'clusters'."""
    available = [m for m in METHODS if m["rep"] in adata.obsm and m["leiden"] in adata.obs]
    if not available:
        return

    if mode == "celltype" and ann_col and ann_col in adata.obs.columns:
        label_series = adata.obs[ann_col].astype(str).values
        legend_title = ann_col
        labels_by_stage = {m["stage"]: label_series for m in available}
    else:
        legend_title = "Leiden clusters"
        labels_by_stage = {m["stage"]: adata.obs[m["leiden"]].astype(str).values for m in available}
        # For cluster panels, use the union of labels across methods.
        label_series = np.concatenate(list(labels_by_stage.values()))

    color_map, handles, categories = _make_color_map(label_series)
    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(max(5 * n, 10), 5))
    if n == 1:
        axes = [axes]

    for ax, m in zip(axes, available):
        coords = _umap_from_rep(adata, m["rep"])
        labs = labels_by_stage[m["stage"]]
        for cat in sorted(set(labs), key=str):
            mask = labs == cat
            ax.scatter(coords[mask, 0], coords[mask, 1], s=2.5, c=[color_map.get(cat, (0.5, 0.5, 0.5, 1))],
                       linewidths=0, alpha=0.75, rasterized=True)
        if mode == "clusters":
            for cl in sorted(set(labs), key=str):
                mask = labs == cl
                if np.sum(mask) > 0:
                    ax.text(coords[mask, 0].mean(), coords[mask, 1].mean(), cl, fontsize=7, color="black")
        ax.set_title(m["stage"], fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    if mode == "celltype":
        fig.legend(handles=handles, labels=[h.get_label() for h in handles], loc="center left",
                   bbox_to_anchor=(0.99, 0.5), frameon=False, title=legend_title, fontsize=7,
                   title_fontsize=8, ncol=1)
        fig.subplots_adjust(right=0.88, wspace=0.15)
    else:
        fig.subplots_adjust(wspace=0.15)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_metric_bars(metrics_df: pd.DataFrame, out_path: Path) -> None:
    metric_cols = ["Silhouette"]
    metric_cols += [c for c in metrics_df.columns if c.startswith("ARI_vs_")]
    metric_cols += [c for c in metrics_df.columns if c.startswith("iLISI_") and c != "iLISI_normalized_0_to_1"]
    metric_cols += ["iLISI_normalized_0_to_1"] if "iLISI_normalized_0_to_1" in metrics_df.columns else []
    metric_cols = [c for c in metric_cols if c in metrics_df.columns]
    metric_cols = list(dict.fromkeys(metric_cols))
    if not metric_cols:
        return
    n = len(metric_cols)
    fig, axes = plt.subplots(1, n, figsize=(max(5, 3.7 * n), 4))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, metric_cols):
        vals = pd.to_numeric(metrics_df[col], errors="coerce")
        ax.bar(metrics_df["Stage"].astype(str), vals)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def add_ranks_and_selection(metrics_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    df = metrics_df.copy()
    score_cols = ["Silhouette"]
    score_cols += [c for c in df.columns if c.startswith("ARI_vs_")]
    score_cols += [c for c in df.columns if c.startswith("iLISI_") and c != "iLISI_normalized_0_to_1"]
    score_cols += ["iLISI_normalized_0_to_1"] if "iLISI_normalized_0_to_1" in df.columns else []
    score_cols = [c for c in dict.fromkeys(score_cols) if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any()]

    for col in score_cols:
        df[f"rank_{col}"] = pd.to_numeric(df[col], errors="coerce").rank(ascending=False, method="min")
    rank_cols = [f"rank_{c}" for c in score_cols]
    df["mean_metric_rank"] = df[rank_cols].mean(axis=1, skipna=True) if rank_cols else np.nan

    # Select downstream method.
    metric_for_selection = SELECTION_METRIC
    if metric_for_selection not in df.columns or not pd.to_numeric(df[metric_for_selection], errors="coerce").notna().any():
        metric_for_selection = "mean_metric_rank"
        selected_idx = df[metric_for_selection].idxmin()
        selected_value = df.loc[selected_idx, metric_for_selection]
        selection_direction = "min"
    else:
        selected_idx = pd.to_numeric(df[metric_for_selection], errors="coerce").idxmax()
        selected_value = df.loc[selected_idx, metric_for_selection]
        selection_direction = "max"

    selected_stage = str(df.loc[selected_idx, "Stage"])
    df["selected_for_downstream"] = df["Stage"].astype(str) == selected_stage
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
            rows.append({"criterion": f"best_{col}", "selected_stage": df.loc[ix, "Stage"], "value": vals.loc[ix], "direction": "max"})
    if df["mean_metric_rank"].notna().any():
        ix = df["mean_metric_rank"].idxmin()
        rows.append({"criterion": "best_mean_rank_across_available_metrics", "selected_stage": df.loc[ix, "Stage"], "value": df.loc[ix, "mean_metric_rank"], "direction": "min"})
    rows.append({
        "criterion": "selected_for_downstream",
        "selected_stage": selected_stage,
        "value": selected_value,
        "direction": selection_direction,
        "selection_metric": metric_for_selection,
    })
    return df, pd.DataFrame(rows), selected_stage


def write_failure_row(stage: str, rep: str, leiden: str, error: Exception, adata: sc.AnnData, batch_col: str | None,
                      ann_col: str | None, broad_ann_col: str | None) -> dict:
    return {
        "Stage": stage,
        "Embedding": rep,
        "Leiden": leiden,
        "Status": "failed",
        "Error": str(error),
        "n_cells": int(adata.n_obs),
        "n_hvg": int(adata.n_vars),
        "n_embedding_dims": np.nan,
        "n_clusters": np.nan,
        "Silhouette": np.nan,
        f"ARI_vs_{ann_col}" if ann_col else "ARI": np.nan,
        f"ARI_vs_{broad_ann_col}" if broad_ann_col else "ARI_broad": np.nan,
        f"iLISI_{batch_col}_k{ILISI_K}" if batch_col else "iLISI": np.nan,
        "iLISI_normalized_0_to_1": np.nan,
        "n_batch_categories": int(adata.obs[batch_col].nunique()) if batch_col and batch_col in adata.obs else np.nan,
        "silhouette_n_cells": np.nan,
        "ilisi_n_cells": np.nan,
    }


def plot_selected_umaps(adata: sc.AnnData, selected_rep: str, selected_leiden: str, ann_col: str | None,
                        tissue_col: str | None, batch_col: str | None) -> None:
    sc.pp.neighbors(adata, use_rep=selected_rep, n_neighbors=N_NEIGHBORS, random_state=SEED)
    sc.tl.umap(adata, random_state=SEED)

    sc.pl.umap(adata, color=[selected_leiden], show=False, legend_loc="right margin")
    plt.savefig(OUT_SELECTED_CLUSTER_UMAP, dpi=300, bbox_inches="tight")
    plt.close()

    if ann_col and ann_col in adata.obs:
        sc.pl.umap(adata, color=[ann_col], show=False, legend_loc="right margin")
        plt.savefig(OUT_SELECTED_CELLTYPE_UMAP, dpi=300, bbox_inches="tight")
        plt.close()
    if tissue_col and tissue_col in adata.obs:
        sc.pl.umap(adata, color=[tissue_col], show=False, legend_loc="right margin")
        plt.savefig(OUT_SELECTED_TISSUE_UMAP, dpi=300, bbox_inches="tight")
        plt.close()
    if batch_col and batch_col in adata.obs:
        sc.pl.umap(adata, color=[batch_col], show=False, legend_loc="right margin")
        plt.savefig(OUT_SELECTED_BATCH_UMAP, dpi=300, bbox_inches="tight")
        plt.close()


def save_selected_plotting_table(adata: sc.AnnData, selected_stage: str, selected_leiden: str, ann_col: str | None,
                                 broad_ann_col: str | None, tissue_col: str | None, batch_col: str | None) -> None:
    coords = np.asarray(adata.obsm["X_umap"])
    df = pd.DataFrame(coords, index=adata.obs_names.astype(str), columns=["UMAP1", "UMAP2"])
    df["leiden_geno"] = adata.obs[selected_leiden].astype(str).values
    df["selected_stage"] = selected_stage
    for m in METHODS:
        if m["leiden"] in adata.obs:
            df[m["leiden"]] = adata.obs[m["leiden"]].astype(str).values
    for col in [ann_col, broad_ann_col, tissue_col, batch_col]:
        if col and col in adata.obs.columns and col not in df.columns:
            df[col] = adata.obs[col].astype(str).values
    df.to_csv(OUT_PLOTTING_ALIAS)
    save_umap_csv(adata, OUT_UMAP_ALIAS)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    print("--- 02: ENDOMETRIOSIS UNIFIED EMBEDDING BENCHMARK ---")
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

    print(f"Batch categories in {batch_col}: {adata0.obs[batch_col].astype(str).nunique()}")
    _write_batch_composition_tables(adata0, batch_col=batch_col, tissue_col=tissue_col, ann_col=ann_col)

    adata_full = _copy_with_lognorm_X(adata0)

    print("\n[STAGE 0] Shared HVG selection on log-normalized expression")
    hvg_kwargs = {"n_top_genes": min(N_HVG, adata_full.n_vars)}
    if batch_col and batch_col in adata_full.obs.columns:
        hvg_kwargs["batch_key"] = batch_col
    sc.pp.highly_variable_genes(adata_full, **hvg_kwargs)
    hvg_mask = adata_full.var["highly_variable"].values
    hvg_genes = adata_full.var_names[hvg_mask].astype(str).tolist()
    pd.DataFrame({"gene": hvg_genes}).to_csv(OUT_HVG, index=False)
    adata = adata_full[:, hvg_mask].copy()
    print(f"HVGs used for ALL embeddings: {adata.n_vars}")
    print(f"Saved shared HVG list: {OUT_HVG}")

    sil_idx = _metric_subset_indices(adata.n_obs, MAX_CELLS_FOR_SILHOUETTE, SEED + 100)
    ilisi_idx = _metric_subset_indices(adata.n_obs, MAX_CELLS_FOR_ILISI, SEED + 200)

    metric_rows: list[dict] = []

    print("\n[STAGE 1] PCA baseline")
    try:
        adata_pca = adata.copy()
        sc.pp.scale(adata_pca, max_value=10)
        n_comps = max(2, min(N_PCS, adata_pca.n_obs - 1, adata_pca.n_vars - 1))
        sc.tl.pca(adata_pca, svd_solver="arpack", n_comps=n_comps, random_state=SEED)
        adata.obsm["X_pca"] = np.asarray(adata_pca.obsm["X_pca"])
        run_leiden(adata, "X_pca", "leiden_pca")
        save_embedding_csv(adata, "X_pca", OUT_EMBEDDINGS["PCA"])
        metric_rows.append(compute_metrics(adata, "PCA", "X_pca", "leiden_pca", ann_col, broad_ann_col, batch_col, sil_idx, ilisi_idx))
    except Exception as e:
        print(f"   ! PCA failed: {e}")
        metric_rows.append(write_failure_row("PCA", "X_pca", "leiden_pca", e, adata, batch_col, ann_col, broad_ann_col))

    print("\n[STAGE 2] Harmony integration")
    try:
        if "X_pca" not in adata.obsm:
            raise RuntimeError("PCA embedding missing; Harmony requires X_pca.")
        adata.obsm["X_harmony"] = run_harmony_integration(adata, batch_col)
        run_leiden(adata, "X_harmony", "leiden_harmony")
        save_embedding_csv(adata, "X_harmony", OUT_EMBEDDINGS["Harmony"])
        metric_rows.append(compute_metrics(adata, "Harmony", "X_harmony", "leiden_harmony", ann_col, broad_ann_col, batch_col, sil_idx, ilisi_idx))
    except Exception as e:
        print(f"   ! Harmony failed: {e}")
        metric_rows.append(write_failure_row("Harmony", "X_harmony", "leiden_harmony", e, adata, batch_col, ann_col, broad_ann_col))

    print("\n[STAGE 3] Harmony + GenoRefine")
    try:
        if "X_harmony" not in adata.obsm:
            raise RuntimeError("Harmony embedding missing; cannot run Harmony+GenoRefine.")
        adata.obsm["X_harmony_genorefine"] = run_genodr_on_matrix(adata.obsm["X_harmony"], "X_harmony_genorefine")
        run_leiden(adata, "X_harmony_genorefine", "leiden_harmony_genorefine")
        save_embedding_csv(adata, "X_harmony_genorefine", OUT_EMBEDDINGS["Harmony+GenoRefine"])
        metric_rows.append(compute_metrics(adata, "Harmony+GenoRefine", "X_harmony_genorefine", "leiden_harmony_genorefine", ann_col, broad_ann_col, batch_col, sil_idx, ilisi_idx))
    except Exception as e:
        print(f"   ! Harmony+GenoRefine failed: {e}")
        metric_rows.append(write_failure_row("Harmony+GenoRefine", "X_harmony_genorefine", "leiden_harmony_genorefine", e, adata, batch_col, ann_col, broad_ann_col))

    print("\n[STAGE 4] Scanorama integration")
    try:
        adata.obsm["X_scanorama"] = run_scanorama_integration(adata, batch_col)
        run_leiden(adata, "X_scanorama", "leiden_scanorama")
        save_embedding_csv(adata, "X_scanorama", OUT_EMBEDDINGS["Scanorama"])
        metric_rows.append(compute_metrics(adata, "Scanorama", "X_scanorama", "leiden_scanorama", ann_col, broad_ann_col, batch_col, sil_idx, ilisi_idx))
    except Exception as e:
        print(f"   ! Scanorama failed: {e}")
        metric_rows.append(write_failure_row("Scanorama", "X_scanorama", "leiden_scanorama", e, adata, batch_col, ann_col, broad_ann_col))

    print("\n[STAGE 5] Scanorama + GenoRefine")
    try:
        if "X_scanorama" not in adata.obsm:
            raise RuntimeError("Scanorama embedding missing; cannot run Scanorama+GenoRefine.")
        adata.obsm["X_scanorama_genorefine"] = run_genodr_on_matrix(adata.obsm["X_scanorama"], "X_scanorama_genorefine")
        run_leiden(adata, "X_scanorama_genorefine", "leiden_scanorama_genorefine")
        save_embedding_csv(adata, "X_scanorama_genorefine", OUT_EMBEDDINGS["Scanorama+GenoRefine"])
        metric_rows.append(compute_metrics(adata, "Scanorama+GenoRefine", "X_scanorama_genorefine", "leiden_scanorama_genorefine", ann_col, broad_ann_col, batch_col, sil_idx, ilisi_idx))
    except Exception as e:
        print(f"   ! Scanorama+GenoRefine failed: {e}")
        metric_rows.append(write_failure_row("Scanorama+GenoRefine", "X_scanorama_genorefine", "leiden_scanorama_genorefine", e, adata, batch_col, ann_col, broad_ann_col))

    print("\n[METRICS] Ranking methods")
    metrics_df = pd.DataFrame(metric_rows)
    ok_df = metrics_df[metrics_df["Status"].astype(str) == "ok"].copy()
    if ok_df.empty:
        metrics_df.to_csv(OUT_METRICS, index=False)
        raise RuntimeError("All embeddings failed. See metrics CSV for errors.")

    ranked_ok, selection_df, selected_stage = add_ranks_and_selection(ok_df)
    # Merge ranks back into all rows so failed rows are retained.
    rank_cols = [c for c in ranked_ok.columns if c.startswith("rank_") or c in {"mean_metric_rank", "selected_for_downstream", "best_by_silhouette", "best_by_mean_rank"}]
    metrics_df = metrics_df.merge(ranked_ok[["Stage"] + rank_cols], on="Stage", how="left")
    metrics_df.to_csv(OUT_METRICS, index=False)
    selection_df.to_csv(OUT_SELECTION, index=False)
    print(metrics_df.to_string(index=False))
    print(f"Saved benchmark metrics: {OUT_METRICS}")
    print(f"Saved selection summary: {OUT_SELECTION}")

    selected_rep = STAGE_TO_REP[selected_stage]
    selected_leiden = STAGE_TO_LEIDEN[selected_stage]
    print(f"\n[SELECTED] {selected_stage} using {SELECTION_METRIC}")

    print("\n[OUTPUTS] Labels for all methods + downstream alias")
    labels_df = pd.DataFrame(index=adata.obs_names.astype(str))
    for m in METHODS:
        if m["leiden"] in adata.obs:
            labels_df[m["leiden"]] = adata.obs[m["leiden"]].astype(str).values
    labels_df["leiden_geno"] = adata.obs[selected_leiden].astype(str).values
    labels_df["selected_stage"] = selected_stage
    labels_df.to_csv(OUT_ALL_LABELS)
    # Script 03 expects a labels CSV with leiden_geno.
    labels_df[["leiden_geno", "selected_stage"] + [c for c in labels_df.columns if c.startswith("leiden_") and c != "leiden_geno"]].to_csv(OUT_LABELS_ALIAS)
    print(f"Saved all-method labels: {OUT_ALL_LABELS}")
    print(f"Saved downstream labels alias: {OUT_LABELS_ALIAS}")

    print("\n[OUTPUTS] Selected-method UMAP and plotting table")
    plot_selected_umaps(adata, selected_rep, selected_leiden, ann_col, tissue_col, batch_col)
    save_selected_plotting_table(adata, selected_stage, selected_leiden, ann_col, broad_ann_col, tissue_col, batch_col)
    print(f"Saved downstream plotting alias: {OUT_PLOTTING_ALIAS}")

    print("\n[OUTPUTS] Marker genes for selected clusters on full log-normalized expression")
    adata_full.obs["leiden_geno"] = labels_df.loc[adata_full.obs_names.astype(str), "leiden_geno"].astype(str).values
    sc.tl.rank_genes_groups(adata_full, "leiden_geno", method="wilcoxon", use_raw=False)
    all_markers = []
    for cl in sorted(adata_full.obs["leiden_geno"].astype(str).unique(), key=str):
        df_cl = sc.get.rank_genes_groups_df(adata_full, group=cl).head(50)
        df_cl["cluster"] = cl
        df_cl["selected_stage"] = selected_stage
        all_markers.append(df_cl)
    pd.concat(all_markers, ignore_index=True).to_csv(OUT_MARKERS_ALIAS, index=False)
    print(f"Saved downstream markers alias: {OUT_MARKERS_ALIAS}")

    # Figures.
    plot_metric_bars(metrics_df[metrics_df["Status"] == "ok"].copy(), OUT_METRIC_BARS)
    if MAKE_FIVE_METHOD_PANELS:
        print("\n[FIGURES] Five-method UMAP panels; this may take time on 100k+ cells")
        try:
            plot_five_panel(adata, "celltype", ann_col, OUT_FIVE_PANEL_CELLTYPE)
            plot_five_panel(adata, "clusters", ann_col, OUT_FIVE_PANEL_CLUSTERS)
        except Exception as e:
            print(f"   ! Five-panel plotting failed: {e}")

    selected_meta = pd.DataFrame([{
        "selected_stage": selected_stage,
        "selection_metric": SELECTION_METRIC,
        "selected_embedding": selected_rep,
        "selected_leiden": selected_leiden,
        "downstream_label_col": "leiden_geno",
        "labels_alias": str(OUT_LABELS_ALIAS),
        "markers_alias": str(OUT_MARKERS_ALIAS),
        "plotting_table_alias": str(OUT_PLOTTING_ALIAS),
        "umap_alias": str(OUT_UMAP_ALIAS),
    }])
    selected_meta.to_csv(OUT_SELECTED_META, index=False)

    pd.DataFrame([{
        "script": "02_endo_embedding_benchmark_pipeline.py",
        "data_path": str(DATA_PATH),
        "n_cells": int(adata.n_obs),
        "n_genes_full": int(adata_full.n_vars),
        "n_hvg_shared": int(adata.n_vars),
        "n_pcs": int(n_comps) if "n_comps" in locals() else "",
        "n_neighbors": N_NEIGHBORS,
        "leiden_resolution": LEIDEN_RES,
        "genodr_n_dim": GENODR_NDIM,
        "genodr_n_clusters_param": GENODR_NCLUST,
        "scanorama_dimred": SCANORAMA_DIMRED,
        "standardize_embeddings_for_metrics": STANDARDIZE_EMBEDDINGS_FOR_METRICS,
        "batch_col_for_integration_and_ilisi": batch_col,
        "annotation_col_for_ari": ann_col or "",
        "broad_annotation_col_for_ari": broad_ann_col or "",
        "tissue_col_plot_only": tissue_col or "",
        "forbidden_batch_cols": ";".join(sorted(FORBIDDEN_BATCH_COLS)),
        "silhouette_sample_size": "full" if MAX_CELLS_FOR_SILHOUETTE is None else MAX_CELLS_FOR_SILHOUETTE,
        "ilisi_sample_size": "full" if MAX_CELLS_FOR_ILISI is None else MAX_CELLS_FOR_ILISI,
        "shared_hvg_csv": str(OUT_HVG),
        "metrics_csv": str(OUT_METRICS),
        "selection_csv": str(OUT_SELECTION),
        "selected_method_metadata_csv": str(OUT_SELECTED_META),
    }]).to_csv(OUT_META, index=False)

    print("\n--- COMPLETE ---")
    print(f"Benchmark metrics table:      {OUT_METRICS}")
    print(f"Selection summary:            {OUT_SELECTION}")
    print(f"Selected downstream method:   {selected_stage}")
    print(f"Downstream labels alias:      {OUT_LABELS_ALIAS}")
    print(f"Downstream markers alias:     {OUT_MARKERS_ALIAS}")
    print(f"Downstream plotting alias:    {OUT_PLOTTING_ALIAS}")


if __name__ == "__main__":
    main()
