"""
SCRIPT: 03_endo_resistance_selection.py
PIPELINE STAGE: Endometriosis — immune-pain hub selection and signature extraction

v4.2 scientific changes
-----------------------
1. Biological hub scoring is kept separate from druggability.
2. Uses the FULL log-normalized expression matrix from data/processed/endo_preprocessed.h5ad for all biological scoring, not HVG-only matrices.
3. Adds transparent sub-scores for T-cell suppression, macrophage tolerance,
   neuroimmune pain, CGRP/RAMP1 macrophage biology, efferocytosis context,
   perivascular angiogenesis, fibrosis, lesion-type enrichment, and cytotoxic penalty.
4. Adds CGRP/RAMP1 macrophage and efferocytosis-context modules.
5. Removes the incorrect PTGS2→PTGER4 ligand-receptor pair.
6. Models PTGS2/PTGES/PGE2 as a mediator-production × receptor-response axis.
7. Reads unsuffixed Script 02 selected-method outputs by default, with Scanorama/Harmony fallbacks.
8. Loads the full preprocessed log-normalized gene matrix for all biological
   scoring, marker extraction, LR/mediator scoring, and neuroimmune target
   checks. HVGs are used only upstream for embedding/clustering.
9. Reads the selected Script 02 labels/UMAP aliases first, then falls back to
   Scanorama- or Harmony-specific files.

Primary output
--------------
../results/endo/tables/03_endo_resistance_cluster_ranking_harmony.csv
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.preprocessing import minmax_scale

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")

# Script 03 must score biology from the full preprocessed expression object above.
# These Script 02 files provide only cluster labels, markers for preview, and UMAP
# coordinates. They are deliberately NOT used as the expression matrix.
# Unsuffixed files are produced by the unified 02 embedding benchmark script;
# method-specific files are retained as fallbacks.
LABELS_PATH_CANDIDATES = [
    Path("./results/endo/tables/02_endo_genorefine_labels_harmony.csv"),
]
MARKERS_PATH_CANDIDATES = [
    Path("./results/endo/tables/02_endo_genorefine_markers_harmony.csv"),
]
PLOTTING_TABLE_PATH_CANDIDATES = [
    Path("./results/endo/tables/02_endo_genorefine_plotting_table_harmony.csv"),
]

OUT_RANK = Path("./results/endo/tables/03_endo_resistance_cluster_ranking_harmony.csv")
OUT_SUMMARY = Path("./results/endo/tables/03_endo_resistance_cluster_summary_harmony.csv")
OUT_SIG = Path("./results/endo/tables/03_endo_resistance_signature_harmony.csv")
OUT_LR = Path("./results/endo/tables/03_endo_resistance_lr_scores_harmony.csv")
OUT_MEDIATOR = Path("./results/endo/tables/03_endo_pge2_mediator_axis_scores_harmony.csv")
OUT_NEURO = Path("./results/endo/tables/03_endo_resistance_neuroimmune_scores_harmony.csv")
OUT_MODULE_COVERAGE = Path("./results/endo/tables/03_endo_module_gene_coverage_harmony.csv")
OUT_META = Path("./results/endo/tables/03_endo_resistance_metadata_harmony.csv")
OUT_PRIORITY_GENE_PRESENCE = Path("./results/endo/tables/03_endo_priority_neuroimmune_gene_presence_harmony.csv")

OUT_UMAP = Path("./results/endo/figures/03_endo_resistance_umap_harmony.png")
OUT_LR_HEATMAP = Path("./results/endo/figures/03_endo_resistance_lr_heatmap_harmony.png")
OUT_NEURO_UMAP = Path("./results/endo/figures/03_endo_neuroimmune_module_umap_harmony.png")
for p in [OUT_RANK, OUT_SUMMARY, OUT_SIG, OUT_LR, OUT_MEDIATOR, OUT_NEURO,
          OUT_MODULE_COVERAGE, OUT_META, OUT_PRIORITY_GENE_PRESENCE,
          OUT_UMAP, OUT_LR_HEATMAP, OUT_NEURO_UMAP]:
    p.parent.mkdir(parents=True, exist_ok=True)

GENO_LABEL_COL = "leiden_geno"

# Exact Tan/HCA metadata names are listed first.
HARD_CODE_ANN_COL = "celltype"
HARD_CODE_BROAD_ANN_COL = "celltype_main"
HARD_CODE_TISSUE_COL = "sample_type_rename"
HARD_CODE_DONOR_COL = "PID"

ANN_COL_CANDIDATES = [
    "cell_type", "celltype", "CellType", "cell_type_fine", "annotation", "annot",
    "label", "cell_ontology_class", "Cell_Type", "author_annotation", "major_cell_type",
    "cell_type_major", "subtype",
]
TISSUE_COL_CANDIDATES = [
    "sample_type_rename", "tissue_type", "tissue", "lesion_type",
    "sample_type", "condition", "group"
]
T_CELL_ANN_KEYWORDS = ["t cell", "t-cell", "tcell", "cd8", "cd4", "lymphocyte", "nk"]
T_CELL_MARKERS = ["CD3D", "CD3E", "CD2", "TRBC1", "TRBC2", "IL7R", "LTB", "CD8A"]

# These genes are intentionally not required to be HVGs. Script 03 checks that
# biological scoring has access to the full log-normalized gene universe, because
# neuroimmune/drug-discovery genes can be sparse and may be excluded from HVGs.
CRITICAL_NON_HVG_PRONE_GENES = [
    "CALCA", "CALCB", "TAC1", "TRPV1", "NTRK1", "NTRK2", "NGF", "NGFR",
    "PTGER2", "PTGER4", "RAMP1", "CALCRL", "MERTK", "AXL", "GAS6", "MFGE8",
]
MIN_EXPECTED_FULL_GENE_SPACE = 10000

MODULES = {
    "T_Cell_Suppression": [
        "CD274", "PDCD1LG2", "LGALS9", "PVR", "NECTIN2", "TGFB1", "TGFB2",
        "IL10", "IL6", "SPP1", "CXCL12", "CCL2", "CSF1", "IDO1", "ENTPD1",
    ],
    "Macrophage_Tolerance": [
        "LYZ", "LST1", "CD68", "CD163", "MRC1", "FOLR2", "MSR1", "APOE",
        "C1QA", "C1QB", "C1QC", "IL10", "TGFB1", "CSF1R", "SPP1", "MERTK",
    ],
    "Neuroimmune_Pain": [
        "TAC1", "TACR1", "NGF", "NTRK1", "NGFR", "BDNF", "NTRK2", "IGF1", "IGF1R",
        "CALCA", "CALCB", "CALCRL", "RAMP1", "PTGS2", "PTGES", "PTGER2", "PTGER4",
        "IL1B", "IL1R1", "TNF", "TNFRSF1A", "TRPV1", "UCHL1", "KITLG", "KIT",
    ],
    "CGRP_RAMP1_Macrophage_Axis": [
        "CALCA", "CALCB", "RAMP1", "CALCRL", "LYZ", "LST1", "CD68", "MSR1",
        "MERTK", "AXL", "GAS6", "MFGE8", "IL10", "TGFB1", "VEGFA", "SPP1",
    ],
    "Efferocytosis_Clearance_Raw": [
        "MERTK", "AXL", "TYRO3", "GAS6", "PROS1", "MFGE8", "TIMD4", "CD36", "MARCO", "APOE",
    ],
    "Perivascular_Angiogenic": [
        "RGS5", "ACTA2", "MCAM", "PDGFRB", "ABCC9", "CSPG4", "NOTCH3",
        "VEGFA", "VEGFB", "ANGPT1", "ANGPT2", "TEK", "PECAM1", "VWF", "CDH5",
    ],
    "Fibrosis_Remodeling": [
        "COL1A1", "COL1A2", "COL3A1", "FN1", "LUM", "DCN", "ACTA2", "TAGLN",
        "MMP2", "MMP9", "TIMP1", "TGFB1", "TGFB2", "FAP", "LOX", "POSTN",
    ],
    "Cytotoxic_T_Cell": ["CD8A", "NKG7", "GZMB", "GZMH", "PRF1", "IFNG", "GNLY", "CXCL9"],
}

# Complex-aware communication axes. Receptor complex expression is scored by the
# weakest expressed required subunit, which is intentionally conservative.
TCELL_SUPPRESSION_AXES = [
    {"axis": "PDL1_PD1", "ligands": ["CD274"], "receptors": ["PDCD1"], "kind": "LR"},
    {"axis": "PDL2_PD1", "ligands": ["PDCD1LG2"], "receptors": ["PDCD1"], "kind": "LR"},
    {"axis": "Galectin9_TIM3", "ligands": ["LGALS9"], "receptors": ["HAVCR2"], "kind": "LR"},
    {"axis": "PVR_TIGIT", "ligands": ["PVR", "NECTIN2"], "receptors": ["TIGIT"], "kind": "LR"},
    {"axis": "TGFB_TGFBR", "ligands": ["TGFB1", "TGFB2"], "receptors": ["TGFBR1", "TGFBR2"], "kind": "complex_LR"},
    {"axis": "IL10_IL10R", "ligands": ["IL10"], "receptors": ["IL10RA", "IL10RB"], "kind": "complex_LR"},
    {"axis": "IL6_IL6R", "ligands": ["IL6"], "receptors": ["IL6R", "IL6ST"], "kind": "complex_LR"},
    {"axis": "SPP1_CD44", "ligands": ["SPP1"], "receptors": ["CD44"], "kind": "LR"},
    {"axis": "CXCL12_CXCR4", "ligands": ["CXCL12"], "receptors": ["CXCR4"], "kind": "LR"},
    {"axis": "CCL2_CCR2", "ligands": ["CCL2"], "receptors": ["CCR2"], "kind": "LR"},
]

PGE2_PRODUCTION_GENES = ["PTGS2", "PTGES", "PLA2G4A"]
PGE2_RESPONSE_GENES = ["PTGER2", "PTGER4"]

# These are intentionally checked in the FULL gene matrix, not the HVG subset.
# Several are sparse/non-HVG genes but are central to the immune-pain hypothesis.
PRIORITY_NEUROIMMUNE_GENES = [
    "CALCA", "CALCB", "TAC1", "TACR1", "TRPV1", "NTRK1", "NTRK2",
    "NGF", "NGFR", "BDNF", "IGF1", "IGF1R", "PTGS2", "PTGES",
    "PTGER2", "PTGER4", "RAMP1", "CALCRL", "MERTK", "AXL",
    "GAS6", "MFGE8", "IL1B", "TNF", "TNFRSF1A", "UCHL1",
]

POSITIVE_WEIGHTS = {
    "score_tcell_suppression": 0.18,
    "score_macrophage_tolerance": 0.15,
    "score_neuroimmune_pain": 0.17,
    "score_cgrp_ramp1_macrophage": 0.14,
    "score_efferocytosis_context": 0.08,
    "score_perivascular_angiogenic": 0.10,
    "score_fibrosis_remodeling": 0.10,
    "score_lesion_type_enrichment": 0.08,
}
CYTOTOXIC_PENALTY_WEIGHT = -0.10
T_CELL_ANNOTATION_PENALTY = -0.10

LESION_WEIGHTS = {
    "ctrl": 0.0, "control": 0.0, "normal": 0.0,
    "eue": 0.25, "eutopic": 0.25,
    "ecpa": 0.65, "adjacent": 0.65,
    "eco": 0.85, "ovarian": 0.85,
    "ecp": 1.0, "peritoneal": 1.0,
}


def _first_existing_path(candidates, label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    msg = "\n".join([f"  - {p}" for p in candidates])
    raise FileNotFoundError(f"Missing required {label}. Tried:\n{msg}")


def _resolve_label_col(labels: pd.DataFrame) -> str:
    candidates = [
        GENO_LABEL_COL,
        "leiden_selected",
        "leiden_scanorama_genodr",
        "leiden_harmony_genodr",
        "leiden_genodr",
        "cluster",
        "clusters",
    ]
    for c in candidates:
        if c in labels.columns:
            return c
    raise ValueError(
        f"Could not find a GenoRefine/selected cluster label column in labels file. "
        f"Expected one of {candidates}; found {list(labels.columns)}"
    )


def _assert_full_lognorm_gene_space(adata: sc.AnnData) -> dict:
    found = [g for g in CRITICAL_NON_HVG_PRONE_GENES if g in adata.var_names]
    missing = [g for g in CRITICAL_NON_HVG_PRONE_GENES if g not in adata.var_names]
    if adata.n_vars < MIN_EXPECTED_FULL_GENE_SPACE:
        raise ValueError(
            f"Script 03 appears to be running on a restricted gene matrix ({adata.n_vars} genes). "
            f"Use the full preprocessed h5ad at {DATA_PATH}, not an HVG-only Script 02 object. "
            "Embedding methods may use HVGs, but biological module/LR/drug scores must use full log-normalized expression."
        )
    return {
        "n_genes_available_for_scoring": int(adata.n_vars),
        "critical_non_hvg_prone_genes_found": ";".join(found),
        "critical_non_hvg_prone_genes_missing": ";".join(missing),
    }


def _find_col(adata, candidates):
    lower = {c.lower(): c for c in adata.obs.columns}
    for cand in candidates:
        if cand and cand.lower() in lower:
            return lower[cand.lower()]
    for c in adata.obs.columns:
        for cand in candidates:
            if cand and cand.lower() in c.lower():
                return c
    return None


def _resolve_existing_path(label: str, candidates: list[Path], required: bool = True) -> Path | None:
    for p in candidates:
        if p.exists():
            print(f"{label}: {p}")
            return p
    msg = f"Missing {label}; checked: " + "; ".join(str(p) for p in candidates)
    if required:
        raise FileNotFoundError(msg)
    print(f"   ! {msg}")
    return None


def _copy_with_lognorm_X(adata):
    """Return a copy whose X is full log-normalized expression, not scaled/HVG-only.

    This is intentionally separate from the HVG-restricted embedding object used in
    Script 02. Module scores, LR scores, mediator-axis scores, neuroimmune genes,
    and selected-hub marker DE must all see the full gene universe.
    """
    out = adata.copy()
    layer_used = "X"
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
        layer_used = "layers['lognorm']"
    elif out.raw is not None:
        raw = out.raw.to_adata()
        raw.obs = out.obs.copy()
        out = raw
        layer_used = "raw.to_adata()"
    else:
        print("   ! WARNING: using adata.X; lognorm layer/raw not found.")

    if out.n_vars < MIN_EXPECTED_FULL_GENE_SPACE:
        raise ValueError(
            f"Script 03 appears to be running on only {out.n_vars:,} genes. "
            "Biological scoring must use the full log-normalized matrix, not the HVG subset. "
            "Check DATA_PATH and ensure it points to data/processed/endo_preprocessed.h5ad."
        )

    out.uns["script03_expression_layer_used"] = layer_used
    out.uns["script03_full_matrix_policy"] = (
        "Full log-normalized expression is used for modules, LR scores, mediator scores, "
        "neuroimmune genes, and marker DE; HVGs are used only upstream for embeddings."
    )
    return out


def normalize_series(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0).astype(float).values
    if len(vals) == 0 or np.allclose(vals.max(), vals.min()):
        return pd.Series(np.zeros_like(vals, dtype=float), index=s.index)
    return pd.Series(minmax_scale(vals), index=s.index)


def find_gene_column(df: pd.DataFrame):
    for c in ["names", "gene", "Gene", "symbol", "Symbol", "GENE", "target", "Target"]:
        if c in df.columns:
            return c
    return None


def _dense_gene(adata, mask, gene):
    if gene not in adata.var_names or mask.sum() == 0:
        return np.array([], dtype=float)
    x = adata[mask, gene].X
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x).ravel().astype(float)


def _activity(adata, mask, genes, mode="mean") -> float:
    vals = []
    for g in genes:
        x = _dense_gene(adata, mask, g)
        if x.size:
            vals.append(float(np.mean(x) * np.mean(x > 0)))
    if not vals:
        return 0.0
    if mode == "min":
        return float(np.min(vals))
    if mode == "max":
        return float(np.max(vals))
    return float(np.mean(vals))


def _mean_frac(adata, mask, gene):
    x = _dense_gene(adata, mask, gene)
    if x.size == 0:
        return 0.0, 0.0
    return float(np.mean(x)), float(np.mean(x > 0))


def _score_module(adata, module_name, genes):
    valid = [g for g in genes if g in adata.var_names]
    col = f"Module_{module_name}"
    if len(valid) >= 2:
        sc.tl.score_genes(adata, valid, score_name=col, use_raw=False)
    elif len(valid) == 1:
        adata.obs[col] = _dense_gene(adata, np.ones(adata.n_obs, dtype=bool), valid[0])
    else:
        adata.obs[col] = 0.0
    return valid


def _write_priority_gene_presence(adata, out_path: Path) -> None:
    rows = []
    for gene in PRIORITY_NEUROIMMUNE_GENES:
        present = gene in adata.var_names
        if present:
            x = _dense_gene(adata, np.ones(adata.n_obs, dtype=bool), gene)
            rows.append({
                "gene": gene,
                "present_in_full_lognorm_matrix": True,
                "mean_expr_all_cells": float(np.mean(x)) if x.size else 0.0,
                "frac_expr_all_cells": float(np.mean(x > 0)) if x.size else 0.0,
            })
        else:
            rows.append({
                "gene": gene,
                "present_in_full_lognorm_matrix": False,
                "mean_expr_all_cells": 0.0,
                "frac_expr_all_cells": 0.0,
            })
    pd.DataFrame(rows).to_csv(out_path, index=False)


def _detect_t_cells(adata, ann_col=None):
    if ann_col and ann_col in adata.obs.columns:
        ann = adata.obs[ann_col].astype(str).str.lower()
        mask = np.zeros(adata.n_obs, dtype=bool)
        for kw in T_CELL_ANN_KEYWORDS:
            mask |= ann.str.contains(re.escape(kw), regex=True).values
        if mask.sum() >= max(25, int(0.005 * adata.n_obs)):
            return mask, "annotation"
    valid = [g for g in T_CELL_MARKERS if g in adata.var_names]
    if len(valid) >= 2:
        sc.tl.score_genes(adata, valid, score_name="TCell_Score", use_raw=False)
        thresh = float(adata.obs["TCell_Score"].quantile(0.85))
        return adata.obs["TCell_Score"].values >= thresh, "marker_score"
    return np.zeros(adata.n_obs, dtype=bool), "none"


def _axis_score(adata, sender_mask, receiver_mask, axis):
    ligand_activity = _activity(adata, sender_mask, axis["ligands"], mode="mean")
    receptor_activity = _activity(adata, receiver_mask, axis["receptors"], mode="min" if len(axis["receptors"]) > 1 else "mean")
    return float(ligand_activity * receptor_activity), ligand_activity, receptor_activity


def _pge2_axis_score(adata, sender_mask, receiver_mask):
    prod = _activity(adata, sender_mask, PGE2_PRODUCTION_GENES, mode="mean")
    resp = _activity(adata, receiver_mask, PGE2_RESPONSE_GENES, mode="mean")
    return float(prod * resp), prod, resp


def _tissue_weight(value: str) -> float:
    v = str(value).lower()
    for key, weight in LESION_WEIGHTS.items():
        if key in v:
            return weight
    return 0.5 if v and v != "nan" else 0.0


def _plot_umap(plot_df, best_cluster, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = np.where(plot_df["Is_Selected_Immune_Pain_Hub"].values, "#B71C1C", "#BDBDBD")
    axes[0].scatter(plot_df["UMAP1"], plot_df["UMAP2"], c=colors, s=3, linewidths=0, alpha=0.85, rasterized=True)
    axes[0].set_title("Selected immune-pain hub")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    clusters = sorted(plot_df["leiden_geno"].astype(str).unique(), key=str)
    cmap = plt.get_cmap("tab20", len(clusters))
    color_map = {c: cmap(i) for i, c in enumerate(clusters)}
    for cl in clusters:
        m = plot_df["leiden_geno"].astype(str) == cl
        axes[1].scatter(plot_df.loc[m, "UMAP1"], plot_df.loc[m, "UMAP2"], s=3, c=[color_map[cl]], linewidths=0, alpha=0.8, rasterized=True)
        axes[1].text(plot_df.loc[m, "UMAP1"].mean(), plot_df.loc[m, "UMAP2"].mean(), cl,
                     fontsize=10 if cl == str(best_cluster) else 8,
                     color="#B71C1C" if cl == str(best_cluster) else "black",
                     weight="bold" if cl == str(best_cluster) else "normal")
    axes[1].set_title("GenoRefine clusters")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_neuroimmune_umap(adata, plot_df, out_path):
    col = "Module_Neuroimmune_Pain"
    if col not in adata.obs:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    s = ax.scatter(plot_df["UMAP1"], plot_df["UMAP2"], c=adata.obs[col].values, cmap="Reds", s=3, linewidths=0, alpha=0.85, rasterized=True)
    plt.colorbar(s, ax=ax, label="Neuroimmune pain module score")
    ax.set_title("Neuroimmune-supportive lesion environment")
    ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    print("--- 03: ENDO IMMUNE-PAIN HUB SELECTION v4.2 FULL-LOGNORM ---")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing full preprocessed input: {DATA_PATH}")

    labels_path = _first_existing_path(LABELS_PATH_CANDIDATES, "Script 02 labels file")
    markers_path = _first_existing_path(MARKERS_PATH_CANDIDATES, "Script 02 markers file")
    plotting_table_path = _first_existing_path(PLOTTING_TABLE_PATH_CANDIDATES, "Script 02 plotting table")
    print(f"Using labels: {labels_path}")
    print(f"Using markers for preview: {markers_path}")
    print(f"Using UMAP/plotting table: {plotting_table_path}")

    if "harmony" not in str(labels_path).lower():
        raise ValueError(f"Harmony validation run expected Harmony labels, but got: {labels_path}")
    if "harmony" not in str(markers_path).lower():
        raise ValueError(f"Harmony validation run expected Harmony markers, but got: {markers_path}")
    if "harmony" not in str(plotting_table_path).lower():
        raise ValueError(f"Harmony validation run expected Harmony plotting table, but got: {plotting_table_path}")

    adata0 = sc.read_h5ad(DATA_PATH)
    adata0.obs_names = adata0.obs_names.astype(str)
    adata0.var_names = adata0.var_names.astype(str)
    adata0.var_names_make_unique()
    adata = _copy_with_lognorm_X(adata0)
    full_gene_meta = _assert_full_lognorm_gene_space(adata)
    print(
        "Expression matrix for Script 03: full lognorm "
        f"({adata.n_obs:,} cells × {adata.n_vars:,} genes). Not HVG-only."
    )
    if full_gene_meta["critical_non_hvg_prone_genes_missing"]:
        print(
            "   ! Missing critical neuroimmune genes from var_names: "
            + full_gene_meta["critical_non_hvg_prone_genes_missing"]
        )

    labels = pd.read_csv(labels_path, index_col=0)
    labels.index = labels.index.astype(str)
    label_col = _resolve_label_col(labels)
    if label_col != GENO_LABEL_COL:
        print(f"Using label column '{label_col}' as '{GENO_LABEL_COL}'")
    common = adata.obs_names.intersection(labels.index)
    if len(common) == 0:
        raise ValueError("No overlapping cells between full preprocessed AnnData and Script 02 labels.")
    adata = adata[common].copy()
    adata.obs[GENO_LABEL_COL] = labels.loc[adata.obs_names, label_col].astype(str).values

    markers = pd.read_csv(markers_path)
    plot_df = pd.read_csv(plotting_table_path, index_col=0)
    plot_df.index = plot_df.index.astype(str)
    common = adata.obs_names.intersection(plot_df.index)
    adata = adata[common].copy()
    plot_df = plot_df.loc[adata.obs_names].copy()
    adata.obs[GENO_LABEL_COL] = labels.loc[adata.obs_names, label_col].astype(str).values

    ann_col = HARD_CODE_ANN_COL if HARD_CODE_ANN_COL in adata.obs.columns else _find_col(adata, ANN_COL_CANDIDATES)
    tissue_col = HARD_CODE_TISSUE_COL if HARD_CODE_TISSUE_COL in adata.obs.columns else _find_col(adata, TISSUE_COL_CANDIDATES)
    tcell_mask, tcell_mode = _detect_t_cells(adata, ann_col)
    print(f"Annotation: {ann_col or 'None'} | tissue: {tissue_col or 'None'} | T cells: {int(tcell_mask.sum())} ({tcell_mode})")

    coverage_rows = []
    for module, genes in MODULES.items():
        used = _score_module(adata, module, genes)
        coverage_rows.append({
            "module": module,
            "n_genes_defined": len(genes),
            "n_genes_found": len(used),
            "genes_found": ";".join(used),
            "matrix_scope": "full_log_normalized_all_genes_not_HVG_subset",
        })
    required_found = [g for g in CRITICAL_NON_HVG_PRONE_GENES if g in adata.var_names]
    coverage_rows.append({
        "module": "Full_Matrix_Required_Neuroimmune_Drug_Genes",
        "n_genes_defined": len(CRITICAL_NON_HVG_PRONE_GENES),
        "n_genes_found": len(required_found),
        "genes_found": ";".join(required_found),
        "matrix_scope": "sentinel_check_full_log_normalized_matrix",
    })
    pd.DataFrame(coverage_rows).to_csv(OUT_MODULE_COVERAGE, index=False)
    _write_priority_gene_presence(adata, OUT_PRIORITY_GENE_PRESENCE)

    # Contextual efferocytosis: raw efferocytosis score multiplied by pro-endo macrophage context.
    context_genes = ["IL10", "TGFB1", "SPP1", "VEGFA", "RAMP1", "CALCRL"]
    used_context = _score_module(adata, "Efferocytosis_ProEndo_Context_Genes", context_genes)
    raw = pd.to_numeric(adata.obs["Module_Efferocytosis_Clearance_Raw"], errors="coerce").fillna(0)
    ctx = pd.to_numeric(adata.obs["Module_Efferocytosis_ProEndo_Context_Genes"], errors="coerce").fillna(0)
    raw_n = normalize_series(raw)
    ctx_n = normalize_series(ctx)
    adata.obs["Module_Efferocytosis_ProEndo_Context"] = raw_n.values * ctx_n.values

    print("Running cluster marker DE on log-normalized expression...")
    sc.tl.rank_genes_groups(adata, GENO_LABEL_COL, method="wilcoxon", use_raw=False)

    rows, lr_rows, med_rows, neuro_rows = [], [], [], []
    cluster_ids = sorted(adata.obs[GENO_LABEL_COL].astype(str).unique(), key=str)
    for cl in cluster_ids:
        mask = adata.obs[GENO_LABEL_COL].astype(str).values == str(cl)
        n = int(mask.sum())
        row = {"cluster": str(cl), "n_cells": n, "fraction": float(n / adata.n_obs)}
        for module in MODULES:
            row[f"{module}_mean"] = float(np.nanmean(pd.to_numeric(adata.obs.loc[mask, f"Module_{module}"], errors="coerce"))) if n else 0.0
        row["Efferocytosis_ProEndo_Context_mean"] = float(np.nanmean(adata.obs.loc[mask, "Module_Efferocytosis_ProEndo_Context"])) if n else 0.0

        if ann_col and ann_col in adata.obs:
            vc = adata.obs.loc[mask, ann_col].astype(str).value_counts()
            row["top_annotation"] = vc.index[0] if len(vc) else ""
            row["top_annotation_fraction"] = float(vc.iloc[0] / vc.sum()) if len(vc) else 0.0
        else:
            row["top_annotation"] = ""; row["top_annotation_fraction"] = 0.0

        if tissue_col and tissue_col in adata.obs:
            tvals = adata.obs.loc[mask, tissue_col].astype(str)
            vc_t = tvals.value_counts()
            row["dominant_tissue"] = vc_t.index[0] if len(vc_t) else ""
            row["dominant_tissue_fraction"] = float(vc_t.iloc[0] / vc_t.sum()) if len(vc_t) else 0.0
            row["lesion_type_enrichment_raw"] = float(np.mean([_tissue_weight(x) for x in tvals])) if len(tvals) else 0.0
        else:
            row["dominant_tissue"] = ""; row["dominant_tissue_fraction"] = 0.0; row["lesion_type_enrichment_raw"] = np.nan

        # Prefer markers recomputed here on the full log-normalized matrix. The
        # optional Script 02 marker file is used only as a fallback/traceability file.
        try:
            full_marker_df = sc.get.rank_genes_groups_df(adata, group=str(cl)).head(100)
            gcol_full = find_gene_column(full_marker_df)
            genes = full_marker_df[gcol_full].astype(str).tolist() if gcol_full else []
        except Exception:
            genes = []
        if not genes and not markers.empty and "cluster" in markers.columns:
            sub_mark = markers[markers["cluster"].astype(str) == str(cl)].copy()
            gcol = find_gene_column(sub_mark)
            genes = sub_mark[gcol].astype(str).head(100).tolist() if gcol else []
        row["top_markers_preview"] = ";".join(genes[:10])

        lr_total = 0.0
        for axis in TCELL_SUPPRESSION_AXES:
            score, la, ra = _axis_score(adata, mask, tcell_mask, axis)
            lr_total += score
            lr_rows.append({
                "cluster": str(cl), "axis": axis["axis"], "kind": axis["kind"],
                "ligands": ";".join(axis["ligands"]), "receptors": ";".join(axis["receptors"]),
                "receiver": "cytotoxic/T-cell compartment", "ligand_activity": la,
                "receptor_activity": ra, "score": score,
            })
        row["tcell_suppression_lr_total_raw"] = lr_total

        pge2_score, prod, resp = _pge2_axis_score(adata, mask, tcell_mask)
        med_rows.append({
            "cluster": str(cl), "mediator_axis": "PTGS2/PTGES_to_PGE2_to_PTGER2/PTGER4",
            "sender_production_genes": ";".join(PGE2_PRODUCTION_GENES),
            "receiver_response_genes": ";".join(PGE2_RESPONSE_GENES),
            "receiver": "cytotoxic/T-cell compartment", "production_activity": prod,
            "response_activity": resp, "mediator_axis_score": pge2_score,
        })
        row["pge2_mediator_axis_raw"] = pge2_score

        for gene in ["TAC1", "TACR1", "NGF", "NTRK1", "NGFR", "CALCA", "CALCB", "RAMP1", "CALCRL", "PTGS2", "PTGES", "PTGER2", "PTGER4", "IL1B", "TNF", "TRPV1", "UCHL1"]:
            if gene in adata.var_names:
                mean, frac = _mean_frac(adata, mask, gene)
                neuro_rows.append({"cluster": str(cl), "gene": gene, "mean_expr": mean, "frac_expr": frac})
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No clusters found.")
    lr_df = pd.DataFrame(lr_rows)
    med_df = pd.DataFrame(med_rows)

    df["score_tcell_suppression"] = normalize_series(df["T_Cell_Suppression_mean"] + df["tcell_suppression_lr_total_raw"])
    df["score_macrophage_tolerance"] = normalize_series(df["Macrophage_Tolerance_mean"])
    df["score_neuroimmune_pain"] = normalize_series(df["Neuroimmune_Pain_mean"])
    df["score_cgrp_ramp1_macrophage"] = normalize_series(df["CGRP_RAMP1_Macrophage_Axis_mean"])
    df["score_efferocytosis_context"] = normalize_series(df["Efferocytosis_ProEndo_Context_mean"])
    df["score_perivascular_angiogenic"] = normalize_series(df["Perivascular_Angiogenic_mean"])
    df["score_fibrosis_remodeling"] = normalize_series(df["Fibrosis_Remodeling_mean"])
    df["score_lesion_type_enrichment"] = normalize_series(df["lesion_type_enrichment_raw"]) if tissue_col else 0.0
    df["score_cytotoxic_t_penalty"] = normalize_series(df["Cytotoxic_T_Cell_mean"])

    available_weights = dict(POSITIVE_WEIGHTS)
    if not tissue_col:
        available_weights.pop("score_lesion_type_enrichment", None)
    total_positive = sum(available_weights.values())
    norm_weights = {k: v / total_positive for k, v in available_weights.items()}
    df["immune_pain_hub_score_positive"] = 0.0
    for col, w in norm_weights.items():
        df["immune_pain_hub_score_positive"] += w * df[col]
    df["cytotoxic_t_penalty_component"] = CYTOTOXIC_PENALTY_WEIGHT * df["score_cytotoxic_t_penalty"]
    df["immune_pain_hub_score"] = df["immune_pain_hub_score_positive"] + df["cytotoxic_t_penalty_component"]

    ann_lower = df["top_annotation"].astype(str).str.lower()
    t_annot = np.zeros(len(df), dtype=bool)
    for kw in T_CELL_ANN_KEYWORDS:
        t_annot |= ann_lower.str.contains(re.escape(kw), regex=True).values
    df["t_cell_annotation_penalty"] = np.where(t_annot, T_CELL_ANNOTATION_PENALTY, 0.0)
    df["immune_pain_hub_score"] += df["t_cell_annotation_penalty"]

    df = df.sort_values("immune_pain_hub_score", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    best = str(df.iloc[0]["cluster"])
    print(f"Selected immune-pain hub: cluster {best}")

    sig_df = sc.get.rank_genes_groups_df(adata, group=best).head(150).copy()
    sig_df["cluster"] = best

    df.to_csv(OUT_RANK, index=False)
    df[df["cluster"].astype(str) == best].to_csv(OUT_SUMMARY, index=False)
    sig_df.to_csv(OUT_SIG, index=False)
    lr_df.to_csv(OUT_LR, index=False)
    med_df.to_csv(OUT_MEDIATOR, index=False)
    pd.DataFrame(neuro_rows).to_csv(OUT_NEURO, index=False)

    meta = {
        "selected_cluster": best,
        "discovery_method": "harmony",
        "analysis_role": "validation_harmony_genorefine",
        "selected_score": float(df.iloc[0]["immune_pain_hub_score"]),
        "labels_file_used": str(labels_path),
        "markers_file_used": str(markers_path),
        "plotting_table_used": str(plotting_table_path),
        "score_col": "immune_pain_hub_score",
        "annotation_col": ann_col or "",
        "tissue_col": tissue_col or "",
        "tcell_detection_mode": tcell_mode,
        "n_cells_total": adata.n_obs,
        "n_clusters_considered": len(cluster_ids),
        "expression_layer_used": "full_lognorm_layer_not_HVG",
        "full_preprocessed_h5ad": str(DATA_PATH),
        "label_col_used_from_script02": label_col,
        "druggability_used_in_hub_selection": False,
        "ptgs2_ptger4_modeled_as_direct_lr": False,
        "pge2_mediator_axis_output": str(OUT_MEDIATOR),
        "context_genes_for_efferocytosis": ";".join(used_context),
    }
    meta.update(full_gene_meta)
    for k, v in norm_weights.items():
        meta[f"normalized_weight_{k}"] = v
    meta["cytotoxic_penalty_weight"] = CYTOTOXIC_PENALTY_WEIGHT
    pd.DataFrame([meta]).to_csv(OUT_META, index=False)

    plot_df = plot_df.copy()
    plot_df["leiden_geno"] = adata.obs[GENO_LABEL_COL].astype(str).values
    plot_df["Is_Selected_Immune_Pain_Hub"] = plot_df["leiden_geno"].astype(str) == best
    _plot_umap(plot_df, best, OUT_UMAP)
    _plot_neuroimmune_umap(adata, plot_df, OUT_NEURO_UMAP)

    top_clusters = df["cluster"].astype(str).head(min(8, len(df))).tolist()
    lr_heat = lr_df[lr_df["cluster"].astype(str).isin(top_clusters)].copy()
    if not lr_heat.empty:
        mat = lr_heat.pivot_table(index="axis", columns="cluster", values="score", fill_value=0.0)
        cols = [best] + [c for c in mat.columns.astype(str) if c != best]
        mat = mat[[c for c in cols if c in mat.columns]]
        plt.figure(figsize=(max(7, 1.1 * mat.shape[1] + 2), max(5, 0.55 * mat.shape[0] + 2)))
        plt.imshow(mat.values, aspect="auto", cmap="Reds")
        plt.xticks(range(mat.shape[1]), mat.columns.astype(str), rotation=45, ha="right")
        plt.yticks(range(mat.shape[0]), mat.index.astype(str))
        plt.colorbar(label="T-cell suppression axis score")
        plt.title("Endometriosis immune-pain hub: T-cell suppression axes")
        plt.tight_layout()
        plt.savefig(OUT_LR_HEATMAP, dpi=300)
        plt.close()

    print(f"Ranking: {OUT_RANK}")
    print(f"Signature: {OUT_SIG}")
    print(f"PGE2 mediator scores: {OUT_MEDIATOR}")


if __name__ == "__main__":
    main()
