"""
SCRIPT: 02_endo_genorefine_pipeline_harmony.py
PIPELINE STAGE: Endometriosis — Harmony + GenoRefine discovery branch

v4 changes
----------
- Output suffix corrected from ``_harmnoy`` to ``_harmony``.
- ``tissue_type``/``lesion_type`` are never used as Harmony batch covariates.
- Uses log-normalized expression for markers and scaled HVG copies for PCA only.
- Saves labels, embeddings, metrics, UMAP coordinates, and a plotting table for scripts 03/07/08.

Outputs use the suffix ``_harmony``.
"""

from __future__ import annotations

import os
import random
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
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

DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")
OUTPUT_SUFFIX = "_harmony"

def _out(path_str: str) -> Path:
    p = Path(path_str)
    return p.with_name(f"{p.stem}{OUTPUT_SUFFIX}{p.suffix}")

OUT_FIG = _out("./results/endo/figures/02_endo_genorefine_map.png")
OUT_UMAP_CLUST = _out("./results/endo/figures/02_endo_genorefine_clusters.png")
OUT_UMAP_BATCH = _out("./results/endo/figures/02_endo_genorefine_batch.png")
OUT_UMAP_TISSUE = _out("./results/endo/figures/02_endo_genorefine_tissue.png")
OUT_PANEL_COMPARE = _out("./results/endo/figures/02_endo_pca_harmony_genodr_panel.png")
OUT_SIG = _out("./results/endo/tables/02_endo_genorefine_markers.csv")
OUT_METRICS = _out("./results/endo/tables/02_endo_genorefine_metrics.csv")
OUT_LABELS = _out("./results/endo/tables/02_endo_genorefine_labels.csv")
OUT_META = _out("./results/endo/tables/02_endo_genorefine_metadata.csv")
OUT_EMBED_HARMONY = _out("./results/endo/tables/02_endo_harmony_embedding.csv")
OUT_EMBED_GENODR = _out("./results/endo/tables/02_endo_harmony_genorefine_embedding.csv")
OUT_UMAP_GENOREFINE = _out("./results/endo/tables/02_endo_genorefine_umap.csv")
OUT_PLOTTING_TABLE = _out("./results/endo/tables/02_endo_genorefine_plotting_table.csv")
for p in [OUT_FIG, OUT_UMAP_CLUST, OUT_UMAP_BATCH, OUT_UMAP_TISSUE, OUT_PANEL_COMPARE,
          OUT_SIG, OUT_METRICS, OUT_LABELS, OUT_META, OUT_EMBED_HARMONY, OUT_EMBED_GENODR,
          OUT_UMAP_GENOREFINE, OUT_PLOTTING_TABLE]:
    p.parent.mkdir(parents=True, exist_ok=True)

N_HVG = 2000
N_PCS = 30
N_NEIGHBORS = 15
LEIDEN_RES = 0.5
GENODR_NDIM = 32
GENODR_NCLUST = 20
ILISI_K = 90
HARD_CODE_BATCH_COL = "donor_id"
HARD_CODE_ANN_COL = "cell_type"
TISSUE_COL = "tissue_type"

CELLTYPE_COL_CANDIDATES = [
    "cell_type", "celltype", "CellType", "cell_type_fine", "annotation", "annot",
    "label", "cell_ontology_class", "Cell_Type", "author_annotation", "major_cell_type",
    "cell_type_major", "subtype",
]
# Deliberately excludes tissue_type/tissue/lesion_type to avoid removing disease biology.
BATCH_COL_CANDIDATES = [
    "donor_id", "DonorID", "donor", "patient", "patient_id", "sample", "Sample",
    "sample_id", "batch", "Batch", "orig.ident", "library", "run", "lane",
]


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


def _copy_with_lognorm_X(adata: sc.AnnData) -> sc.AnnData:
    out = adata.copy()
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
    elif out.raw is not None:
        raw = out.raw.to_adata(); raw.obs = out.obs.copy(); out = raw
    else:
        print("   ! WARNING: lognorm layer/raw unavailable; using adata.X.")
    return out


def _coerce_embedding(Z, n_obs: int, context: str) -> np.ndarray:
    X = Z.to_numpy() if hasattr(Z, "to_numpy") else np.asarray(Z)
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None] if X.shape[0] == n_obs else X[None, :]
    if X.shape[0] == n_obs:
        return X
    if X.shape[1] == n_obs:
        print(f"   > {context}: transposing {X.shape}")
        return X.T
    raise ValueError(f"{context}: cannot align shape {X.shape} to n_obs={n_obs}")


def run_harmony(adata: sc.AnnData, batch_col: str) -> np.ndarray:
    import harmonypy as hm
    meta = adata.obs.copy()
    meta[batch_col] = meta[batch_col].astype(str).values
    X_pca = np.nan_to_num(np.asarray(adata.obsm["X_pca"]), nan=0.0, posinf=0.0, neginf=0.0)
    ho = hm.run_harmony(X_pca, meta, [batch_col])
    return np.nan_to_num(_coerce_embedding(ho.Z_corr, adata.n_obs, "Harmony"), nan=0.0, posinf=0.0, neginf=0.0)


def run_genodr(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    try:
        import genomap.genoDR as gp
        n_dim = int(min(GENODR_NDIM, X.shape[1]))
        Z = gp.genoDR(X, n_dim=n_dim, n_clusters=GENODR_NCLUST, colNum=30, rowNum=30)
        return np.asarray(Z)
    except Exception as e:
        print(f"   ! GenoDR failed/unavailable ({e}); falling back to Harmony embedding.")
        return X


def compute_ilisi(X, batch_labels, k=90):
    X = np.asarray(X); labs = np.asarray(batch_labels).astype(str)
    if X.shape[0] < k + 1:
        k = max(5, min(k, X.shape[0] - 1))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    neigh = nn.kneighbors(return_distance=False)
    vals = []
    for i in range(neigh.shape[0]):
        ids = neigh[i]; ids = ids[ids != i][:k]
        if ids.size == 0:
            vals.append(1.0); continue
        _, counts = np.unique(labs[ids], return_counts=True)
        p = counts / counts.sum()
        vals.append(1.0 / np.sum(p ** 2))
    return float(np.mean(vals))


def compute_metrics(adata, rep_key, leiden_key, ann_col=None, batch_col=None):
    X = np.asarray(adata.obsm[rep_key])
    y = adata.obs[leiden_key].astype(str).values
    vc = pd.Series(y).value_counts()
    mask = np.isin(y, vc[vc >= 2].index)
    sil = np.nan
    if len(np.unique(y[mask])) > 1:
        sil = float(silhouette_score(X[mask], y[mask]))
    ari = np.nan
    if ann_col and ann_col in adata.obs:
        y_true = adata.obs[ann_col].astype(str).values
        if len(np.unique(y_true)) > 1 and len(np.unique(y)) > 1:
            ari = float(adjusted_rand_score(y_true, y))
    ilisi = np.nan
    if batch_col and batch_col in adata.obs and adata.obs[batch_col].nunique() > 1:
        ilisi = compute_ilisi(X, adata.obs[batch_col].astype(str).values, k=ILISI_K)
    return sil, ari, ilisi


def run_leiden(adata, rep_key, key):
    sc.pp.neighbors(adata, use_rep=rep_key, n_neighbors=N_NEIGHBORS, random_state=SEED)
    sc.tl.leiden(adata, resolution=LEIDEN_RES, key_added=key, random_state=SEED)


def save_embedding_csv(adata, rep_key, path):
    X = np.asarray(adata.obsm[rep_key])
    pd.DataFrame(X, index=adata.obs_names.astype(str), columns=[f"{rep_key}_{i+1}" for i in range(X.shape[1])]).to_csv(path)


def plot_umap(adata, color, path, title=None):
    sc.pl.umap(adata, color=color, show=False, wspace=0.4)
    if title:
        plt.suptitle(title)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_panel(adata, ann_col, out_path):
    if ann_col is None or ann_col not in adata.obs:
        return
    coords = []
    for rep in ["X_pca", "X_harmony", "X_harmony_genodr"]:
        tmp = adata.copy()
        sc.pp.neighbors(tmp, use_rep=rep, n_neighbors=N_NEIGHBORS, random_state=SEED)
        sc.tl.umap(tmp, random_state=SEED)
        coords.append(np.asarray(tmp.obsm["X_umap"]))
    labels = adata.obs[ann_col].astype(str)
    cats = sorted(labels.unique())
    cmap = plt.get_cmap("tab20", len(cats))
    colors = {c: cmap(i) for i, c in enumerate(cats)}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    titles = ["PCA", "Harmony", "Harmony + GenoRefine"]
    for ax, title, xy in zip(axes, titles, coords):
        for c in cats:
            m = labels.values == c
            ax.scatter(xy[m, 0], xy[m, 1], s=3, c=[colors[c]], alpha=0.7, linewidths=0, rasterized=True)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    axes[-1].legend(cats, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    print("--- 02: HARMONY + GENOREFINE v4 ---")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data: {DATA_PATH}. Run script 00 first.")
    adata0 = sc.read_h5ad(DATA_PATH)
    adata0.obs_names = adata0.obs_names.astype(str)
    adata0.var_names = adata0.var_names.astype(str)
    adata0.var_names_make_unique()
    adata = _copy_with_lognorm_X(adata0)

    ann_col = HARD_CODE_ANN_COL if HARD_CODE_ANN_COL in adata.obs else _find_col(adata, CELLTYPE_COL_CANDIDATES)
    batch_col = HARD_CODE_BATCH_COL if HARD_CODE_BATCH_COL in adata.obs else _find_col(adata, BATCH_COL_CANDIDATES)
    tissue_col = TISSUE_COL if TISSUE_COL in adata.obs else _find_col(adata, ["tissue_type", "tissue", "lesion_type", "condition"])
    print(f"Annotation column: {ann_col or 'None'}")
    print(f"Harmony batch column: {batch_col or 'None'}")
    print(f"Tissue column for plots only: {tissue_col or 'None'}")
    if not batch_col:
        raise RuntimeError("No donor/sample/batch column found for Harmony. Set HARD_CODE_BATCH_COL.")

    hvg_kwargs = {"n_top_genes": min(N_HVG, adata.n_vars), "batch_key": batch_col}
    sc.pp.highly_variable_genes(adata, **hvg_kwargs)
    adata_hvg = adata[:, adata.var["highly_variable"].values].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    n_pcs = max(2, min(N_PCS, adata_hvg.n_obs - 1, adata_hvg.n_vars - 1))
    sc.tl.pca(adata_hvg, svd_solver="arpack", n_comps=n_pcs, random_state=SEED)

    run_leiden(adata_hvg, "X_pca", "leiden_pca")
    adata_hvg.obsm["X_harmony"] = run_harmony(adata_hvg, batch_col)
    run_leiden(adata_hvg, "X_harmony", "leiden_harmony")
    adata_hvg.obsm["X_harmony_genodr"] = run_genodr(adata_hvg.obsm["X_harmony"])
    run_leiden(adata_hvg, "X_harmony_genodr", "leiden_harmony_genodr")

    # Move discovery labels/embeddings to full gene expression object.
    for key in ["leiden_pca", "leiden_harmony", "leiden_harmony_genodr"]:
        adata.obs[key] = adata_hvg.obs[key].astype(str).values
    for rep in ["X_pca", "X_harmony", "X_harmony_genodr"]:
        adata.obsm[rep] = np.asarray(adata_hvg.obsm[rep])

    print("Computing GenoRefine markers on log-normalized full-gene expression...")
    sc.tl.rank_genes_groups(adata, "leiden_harmony_genodr", method="wilcoxon", use_raw=False)
    markers = []
    for cl in sorted(adata.obs["leiden_harmony_genodr"].astype(str).unique(), key=str):
        df_cl = sc.get.rank_genes_groups_df(adata, group=cl).head(50)
        df_cl["cluster"] = cl
        markers.append(df_cl)
    pd.concat(markers, ignore_index=True).to_csv(OUT_SIG, index=False)

    sil_pca, ari_pca, ilisi_pca = compute_metrics(adata, "X_pca", "leiden_pca", ann_col, batch_col)
    sil_h, ari_h, ilisi_h = compute_metrics(adata, "X_harmony", "leiden_harmony", ann_col, batch_col)
    sil_g, ari_g, ilisi_g = compute_metrics(adata, "X_harmony_genodr", "leiden_harmony_genodr", ann_col, batch_col)
    pd.DataFrame([
        {"Stage": "PCA", "Embedding": "X_pca", "Leiden": "leiden_pca", "Silhouette": sil_pca, "ARI": ari_pca, "iLISI": ilisi_pca},
        {"Stage": "Harmony", "Embedding": "X_harmony", "Leiden": "leiden_harmony", "Silhouette": sil_h, "ARI": ari_h, "iLISI": ilisi_h},
        {"Stage": "Harmony+GenoDR", "Embedding": "X_harmony_genodr", "Leiden": "leiden_harmony_genodr", "Silhouette": sil_g, "ARI": ari_g, "iLISI": ilisi_g},
    ]).to_csv(OUT_METRICS, index=False)

    labels = pd.DataFrame(index=adata.obs_names.astype(str))
    labels["leiden_geno"] = adata.obs["leiden_harmony_genodr"].astype(str).values
    labels["leiden_harmony"] = adata.obs["leiden_harmony"].astype(str).values
    labels["leiden_pca"] = adata.obs["leiden_pca"].astype(str).values
    labels.to_csv(OUT_LABELS)
    save_embedding_csv(adata, "X_harmony", OUT_EMBED_HARMONY)
    save_embedding_csv(adata, "X_harmony_genodr", OUT_EMBED_GENODR)

    sc.pp.neighbors(adata, use_rep="X_harmony_genodr", n_neighbors=N_NEIGHBORS, random_state=SEED)
    sc.tl.umap(adata, random_state=SEED)
    pd.DataFrame(np.asarray(adata.obsm["X_umap"]), index=adata.obs_names.astype(str), columns=["UMAP1", "UMAP2"]).to_csv(OUT_UMAP_GENOREFINE)
    plot_df = pd.DataFrame(np.asarray(adata.obsm["X_umap"]), index=adata.obs_names.astype(str), columns=["UMAP1", "UMAP2"])
    plot_df["leiden_geno"] = labels["leiden_geno"].values
    for col in [ann_col, batch_col, tissue_col]:
        if col and col in adata.obs:
            plot_df[col] = adata.obs[col].astype(str).values
    plot_df.to_csv(OUT_PLOTTING_TABLE)

    plot_umap(adata, ["leiden_harmony_genodr"], OUT_UMAP_CLUST, "GenoRefine clusters")
    plot_umap(adata, ["leiden_harmony_genodr"], OUT_FIG, "GenoRefine clusters")
    if batch_col:
        plot_umap(adata, [batch_col], OUT_UMAP_BATCH, f"{batch_col}")
    if tissue_col:
        plot_umap(adata, [tissue_col], OUT_UMAP_TISSUE, f"{tissue_col}")
    plot_panel(adata, ann_col, OUT_PANEL_COMPARE)

    pd.DataFrame([{
        "integrator": "harmony",
        "mode": "unsupervised_genorefine_v4",
        "output_suffix": OUTPUT_SUFFIX,
        "expression_for_markers": "lognorm",
        "scaled_full_matrix_saved": False,
        "batch_col": batch_col,
        "batch_col_excludes_tissue": True,
        "annotation_col": ann_col or "",
        "tissue_col_plot_only": tissue_col or "",
        "n_hvg": int(adata.var["highly_variable"].sum()),
        "n_pcs": n_pcs,
        "genodr_n_dim": GENODR_NDIM,
        "genodr_n_clusters": GENODR_NCLUST,
        "n_genorefine_clusters": int(adata.obs["leiden_harmony_genodr"].nunique()),
    }]).to_csv(OUT_META, index=False)

    print(f"Saved labels: {OUT_LABELS}")
    print(f"Saved markers: {OUT_SIG}")
    print(f"Saved plotting table: {OUT_PLOTTING_TABLE}")


if __name__ == "__main__":
    main()
