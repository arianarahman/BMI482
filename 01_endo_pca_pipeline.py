"""
SCRIPT: 01_endo_pca_pipeline.py
PIPELINE STAGE: Endometriosis — PCA baseline/control branch

v4.2 metadata patch
-------------------
- Forces Tan/HCA donor/batch metadata to PID when present.
- Treats sample_type_rename as tissue/lesion biology, NOT as a batch column.
- Uses celltype as the primary annotation column when present.
- Uses layers['lognorm'] or adata.raw for expression.
- Creates a scaled HVG copy only for PCA; the saved input object is not modified.
- Marker genes are computed on log-normalized expression, not scaled values.

Expected Tan/HCA metadata mapping
---------------------------------
PID                 -> donor / batch metric column
sample_type_rename  -> tissue / lesion compartment, e.g. Ctrl, EuE, EcP, EcPA, EcO
celltype            -> fine cell annotation
celltype_main       -> broad cell annotation

Outputs
-------
./results/endo/figures/01_endo_pca_map.png
./results/endo/tables/01_endo_pca_markers.csv
./results/endo/tables/01_endo_pca_metrics.csv
./results/endo/tables/01_endo_pca_labels.csv
./results/endo/tables/01_endo_pca_metadata.csv
./results/endo/tables/01_endo_pca_plotting_table.csv
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# =========================
# PATHS
# =========================
DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")
OUT_FIG = Path("./results/endo/figures/01_endo_pca_map.png")
OUT_SIG = Path("./results/endo/tables/01_endo_pca_markers.csv")
OUT_METRICS = Path("./results/endo/tables/01_endo_pca_metrics.csv")
OUT_LABELS = Path("./results/endo/tables/01_endo_pca_labels.csv")
OUT_META = Path("./results/endo/tables/01_endo_pca_metadata.csv")
OUT_PLOTTING = Path("./results/endo/tables/01_endo_pca_plotting_table.csv")

for p in [OUT_FIG, OUT_SIG, OUT_METRICS, OUT_LABELS, OUT_META, OUT_PLOTTING]:
    p.parent.mkdir(parents=True, exist_ok=True)

# =========================
# CONFIG
# =========================
SEED = 42
N_HVG = 2000
N_PCS = 30
N_NEIGHBORS = 15
LEIDEN_RES = 0.5
ILISI_K = 90

# Hard-coded for the Tan et al. / GSE179640 h5ad you are using.
# Fallback candidates below are used only if these columns are absent.
HARD_CODE_ANN_COL = "celltype"
HARD_CODE_BROAD_ANN_COL = "celltype_main"
HARD_CODE_BATCH_COL = "PID"
HARD_CODE_TISSUE_COL = "sample_type_rename"

CELLTYPE_COL_CANDIDATES = [
    "celltype", "cell_type", "CellType", "cell_type_fine", "annotation", "annot",
    "label", "cell_ontology_class", "Cell_Type", "author_annotation", "major_cell_type",
    "cell_type_major", "subtype",
]

BROAD_CELLTYPE_COL_CANDIDATES = [
    "celltype_main", "cell_type_main", "major_cell_type", "cell_type_major", "broad_celltype",
]

# IMPORTANT: do not include generic "sample" here because it can match
# sample_type_rename, which is tissue biology rather than donor/batch.
BATCH_COL_CANDIDATES = [
    "PID", "pid", "donor_id", "DonorID", "donor", "patient", "patient_id",
    "subject", "subject_id", "individual", "individual_id", "batch", "Batch",
    "library", "library_id", "run", "lane", "orig.ident",
]

TISSUE_COL_CANDIDATES = [
    "sample_type_rename", "tissue_type", "tissue", "lesion_type", "condition",
    "disease_stage", "sample_group", "group",
]

# Columns that must never be used as batch metrics or Harmony batch variables.
FORBIDDEN_BATCH_COLUMNS = {
    "sample_type_rename", "tissue_type", "tissue", "lesion_type", "condition", "group",
    "disease", "disease_status", "stage", "sample_group",
}


# =========================
# HELPERS
# =========================
def _exact_column(adata: sc.AnnData, name: str | None) -> str | None:
    """Case-insensitive exact obs-column lookup."""
    if not name:
        return None
    lower_map = {str(c).lower(): str(c) for c in adata.obs.columns}
    return lower_map.get(str(name).lower())


def _find_column(
    adata: sc.AnnData,
    candidates: list[str],
    *,
    hard_code: str | None = None,
    allow_partial: bool = True,
    forbidden: set[str] | None = None,
) -> str | None:
    """Find an obs column safely.

    Exact matches are tried first. Partial matching is optional and should be disabled
    for batch columns to avoid accidentally selecting sample_type_rename.
    """
    forbidden_l = {x.lower() for x in (forbidden or set())}

    if hard_code:
        col = _exact_column(adata, hard_code)
        if col and col.lower() not in forbidden_l:
            return col

    lower_map = {str(c).lower(): str(c) for c in adata.obs.columns}
    for cand in candidates:
        key = str(cand).lower()
        if key in lower_map and key not in forbidden_l:
            return lower_map[key]

    if allow_partial:
        for c in adata.obs.columns:
            c_str = str(c)
            c_low = c_str.lower()
            if c_low in forbidden_l:
                continue
            for cand in candidates:
                cand_low = str(cand).lower()
                if cand_low and cand_low in c_low:
                    return c_str

    return None


def _copy_with_lognorm_X(adata: sc.AnnData) -> sc.AnnData:
    """Return a copy whose .X is log-normalized expression."""
    out = adata.copy()
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
        return out

    if out.raw is not None:
        raw = out.raw.to_adata()
        raw.obs = out.obs.copy()
        print("   ! lognorm layer not found; using adata.raw as expression.")
        return raw

    print("   ! WARNING: lognorm layer/raw not found; using adata.X as expression.")
    return out


def compute_ilisi_inverse_simpson(X, batch_labels, k: int = 90, metric: str = "euclidean", n_jobs: int = -1) -> float:
    """Compute mean inverse-Simpson diversity of donor/batch labels in kNN neighborhoods."""
    X = np.asarray(X)
    batch_labels = np.asarray(batch_labels).astype(str)

    if X.shape[0] < k + 1:
        k = max(5, min(k, X.shape[0] - 1))

    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=n_jobs)
    nn.fit(X)
    neigh = nn.kneighbors(return_distance=False)

    vals: list[float] = []
    for i in range(neigh.shape[0]):
        ids = neigh[i]
        ids = ids[ids != i][:k]
        if ids.size == 0:
            vals.append(1.0)
            continue
        _, counts = np.unique(batch_labels[ids], return_counts=True)
        p = counts / counts.sum()
        vals.append(float(1.0 / np.sum(p**2)))

    return float(np.mean(vals))


def _safe_rank_genes_groups(adata: sc.AnnData, groupby: str, out_path: Path) -> None:
    print("Computing PCA-cluster markers on log-normalized expression...")
    sc.tl.rank_genes_groups(adata, groupby, method="wilcoxon", use_raw=False)

    all_markers = []
    clusters = sorted(adata.obs[groupby].astype(str).unique(), key=str)
    for cl in clusters:
        df_cl = sc.get.rank_genes_groups_df(adata, group=cl).head(50)
        df_cl["cluster"] = cl
        all_markers.append(df_cl)

    if all_markers:
        pd.concat(all_markers, ignore_index=True).to_csv(out_path, index=False)
    else:
        pd.DataFrame().to_csv(out_path, index=False)


def _save_plotting_table(
    adata: sc.AnnData,
    out_path: Path,
    ann_col: str | None,
    broad_ann_col: str | None,
    tissue_col: str | None,
    batch_col: str | None,
) -> None:
    coords = np.asarray(adata.obsm["X_umap"])
    df = pd.DataFrame(coords, index=adata.obs_names.astype(str), columns=["UMAP1", "UMAP2"])
    df["leiden_pca"] = adata.obs["leiden_pca"].astype(str).values

    for col in [ann_col, broad_ann_col, tissue_col, batch_col]:
        if col and col in adata.obs.columns and col not in df.columns:
            df[col] = adata.obs[col].astype(str).values

    df.to_csv(out_path)


# =========================
# MAIN
# =========================
def main() -> None:
    print("--- 01: PCA BASELINE v4.2 metadata-safe ---")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data: {DATA_PATH}. Run script 00 first.")

    adata0 = sc.read_h5ad(DATA_PATH)
    adata0.obs_names = adata0.obs_names.astype(str)
    adata0.var_names = adata0.var_names.astype(str)
    adata0.var_names_make_unique()

    ann_col = _find_column(
        adata0,
        CELLTYPE_COL_CANDIDATES,
        hard_code=HARD_CODE_ANN_COL,
        allow_partial=True,
    )
    broad_ann_col = _find_column(
        adata0,
        BROAD_CELLTYPE_COL_CANDIDATES,
        hard_code=HARD_CODE_BROAD_ANN_COL,
        allow_partial=True,
    )
    tissue_col = _find_column(
        adata0,
        TISSUE_COL_CANDIDATES,
        hard_code=HARD_CODE_TISSUE_COL,
        allow_partial=True,
    )
    batch_col = _find_column(
        adata0,
        BATCH_COL_CANDIDATES,
        hard_code=HARD_CODE_BATCH_COL,
        allow_partial=False,
        forbidden=FORBIDDEN_BATCH_COLUMNS,
    )

    # Defensive check in case a future edit accidentally chooses the tissue column.
    if batch_col and tissue_col and batch_col == tissue_col:
        raise ValueError(
            f"Unsafe metadata choice: batch_col={batch_col!r} equals tissue_col={tissue_col!r}. "
            "Use PID/donor for batch metrics, not sample_type_rename/tissue biology."
        )

    print(f"Annotation column: {ann_col or 'None'}")
    print(f"Broad annotation column: {broad_ann_col or 'None'}")
    print(f"Tissue/lesion column for plots only: {tissue_col or 'None'}")
    print(f"Batch/donor column for metrics only: {batch_col or 'None'}")

    if batch_col == "sample_type_rename":
        raise ValueError("sample_type_rename was selected as batch_col; this should never happen.")

    # Work on log-normalized expression.
    adata = _copy_with_lognorm_X(adata0)

    # HVG selection on log-normalized X; donor-aware if PID/donor exists.
    hvg_kwargs = {"n_top_genes": min(N_HVG, adata.n_vars)}
    if batch_col and batch_col in adata.obs.columns and adata.obs[batch_col].nunique() > 1:
        hvg_kwargs["batch_key"] = batch_col
    sc.pp.highly_variable_genes(adata, **hvg_kwargs)

    # Scaled copy for PCA only; do not modify the saved h5ad or lognorm expression object.
    adata_pca = adata[:, adata.var["highly_variable"].values].copy()
    sc.pp.scale(adata_pca, max_value=10)
    n_comps = max(2, min(N_PCS, adata_pca.n_obs - 1, adata_pca.n_vars - 1))
    sc.tl.pca(adata_pca, svd_solver="arpack", n_comps=n_comps, random_state=SEED)
    sc.pp.neighbors(adata_pca, n_neighbors=N_NEIGHBORS, n_pcs=n_comps, random_state=SEED)
    sc.tl.leiden(adata_pca, resolution=LEIDEN_RES, key_added="leiden_pca", random_state=SEED)
    sc.tl.umap(adata_pca, random_state=SEED)

    # Copy labels/embeddings back to lognorm adata for marker DE and plots.
    adata.obs["leiden_pca"] = adata_pca.obs["leiden_pca"].astype(str).values
    adata.obsm["X_pca"] = adata_pca.obsm["X_pca"]
    adata.obsm["X_umap"] = adata_pca.obsm["X_umap"]

    _safe_rank_genes_groups(adata, "leiden_pca", OUT_SIG)

    # Internal QA figure: cluster, cell annotation, and tissue/lesion type.
    # Do not plot PID by default because donor legends are crowded; PID is used in metrics.
    color_keys = ["leiden_pca"]
    for col in [ann_col, tissue_col]:
        if col and col in adata.obs.columns and col not in color_keys:
            color_keys.append(col)
    sc.pl.umap(adata, color=color_keys, show=False, wspace=0.4)
    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close()

    metrics_rows: list[dict] = []
    X = np.asarray(adata.obsm["X_pca"])
    y = adata.obs["leiden_pca"].astype(str).values
    vc = pd.Series(y).value_counts()
    mask = np.isin(y, vc[vc >= 2].index)

    if len(np.unique(y[mask])) > 1:
        metrics_rows.append({"Metric": "Silhouette", "Value": float(silhouette_score(X[mask], y[mask]))})

    if ann_col and ann_col in adata.obs:
        y_true = adata.obs[ann_col].astype(str).values
        if len(np.unique(y_true)) > 1 and len(np.unique(y)) > 1:
            metrics_rows.append({"Metric": f"ARI_vs_{ann_col}", "Value": float(adjusted_rand_score(y_true, y))})

    if batch_col and batch_col in adata.obs and adata.obs[batch_col].nunique() > 1:
        metrics_rows.append({
            "Metric": f"iLISI_{batch_col}_k{ILISI_K}",
            "Value": compute_ilisi_inverse_simpson(X, adata.obs[batch_col], k=ILISI_K),
        })

    pd.DataFrame(metrics_rows).to_csv(OUT_METRICS, index=False)
    adata.obs[["leiden_pca"]].to_csv(OUT_LABELS)
    _save_plotting_table(adata, OUT_PLOTTING, ann_col, broad_ann_col, tissue_col, batch_col)

    pd.DataFrame([{
        "input_h5ad": str(DATA_PATH),
        "expression_used": "layers['lognorm'] if available; otherwise raw/X",
        "scaled_full_matrix_saved": False,
        "n_hvg": int(adata.var["highly_variable"].sum()),
        "n_pcs": int(n_comps),
        "annotation_col": ann_col or "",
        "broad_annotation_col": broad_ann_col or "",
        "tissue_col_for_plots_only": tissue_col or "",
        "batch_col_metrics_only": batch_col or "",
        "batch_safety_note": "sample_type_rename/tissue columns are never used as batch metrics",
    }]).to_csv(OUT_META, index=False)

    print(f"Saved figure:        {OUT_FIG}")
    print(f"Saved labels:        {OUT_LABELS}")
    print(f"Saved markers:       {OUT_SIG}")
    print(f"Saved metrics:       {OUT_METRICS}")
    print(f"Saved metadata:      {OUT_META}")
    print(f"Saved plotting table:{OUT_PLOTTING}")
    print("--- PCA BASELINE COMPLETE ---")


if __name__ == "__main__":
    main()
