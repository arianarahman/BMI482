"""
SCRIPT: 07_endo_communication_analysis.py
PIPELINE STAGE: Endometriosis — SCANORAMA top-five T-cell suppression + neuroimmune communication

v4 changes
----------
- Uses log-normalized expression, not scaled expression.
- Removes PTGS2→PTGER4 as a ligand-receptor pair.
- Adds PGE2 mediator-axis scoring: PTGS2/PTGES/PLA2G4A production × PTGER2/PTGER4 response.
- T-cell suppression is sent to a cytotoxic T-cell compartment.
- Pain/neuroimmune analysis is sent to neuroimmune-responsive lesion compartments
  rather than approximating pain signaling as hub→T cells.
- Adds conservative heteromeric receptor logic for CGRP, TGF-beta, IL-6, and IL-10 axes.
- Exports a small CellPhoneDB/LIANA-compatible panel h5ad and metadata table for validation.

Outputs
-------
07_endo_tcell_suppression_summary.csv
07_endo_neuroimmune_pain_summary.csv
07_endo_pge2_mediator_axis_summary.csv
07_endo_cellphonedb_liana_panel.h5ad
"""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

warnings.filterwarnings("ignore")

DATA_PATH = Path("./data/processed/endo_preprocessed.h5ad")
LABELS_PATH = Path("./results/endo/tables/02_endo_genorefine_labels_scanorama.csv")
RESIST_META = Path("./results/endo/tables/03_endo_resistance_metadata_scanorama.csv")
RESIST_RANK = Path("./results/endo/tables/03_endo_resistance_cluster_ranking_scanorama.csv")

OUT_TCELL_SUM = Path("./results/endo/tables/07_endo_tcell_suppression_summary_scanorama.csv")
OUT_TCELL_MAT = Path("./results/endo/tables/07_endo_tcell_suppression_matrix_scanorama.csv")
OUT_NEURO_SUM = Path("./results/endo/tables/07_endo_neuroimmune_pain_summary_scanorama.csv")
OUT_NEURO_MAT = Path("./results/endo/tables/07_endo_neuroimmune_pain_matrix_scanorama.csv")
OUT_PGE2_SUM = Path("./results/endo/tables/07_endo_pge2_mediator_axis_summary_scanorama.csv")
OUT_PGE2_MAT = Path("./results/endo/tables/07_endo_pge2_mediator_axis_matrix_scanorama.csv")
OUT_COMPARTMENTS = Path("./results/endo/tables/07_endo_receiver_compartment_summary_scanorama.csv")
OUT_CCC_META = Path("./results/endo/tables/07_endo_cellphonedb_liana_metadata_scanorama.tsv")
OUT_CCC_PANEL = Path("./results/endo/tables/07_endo_cellphonedb_liana_axis_panel_scanorama.tsv")
OUT_CCC_H5AD = Path("./results/endo/tables/07_endo_cellphonedb_liana_panel_scanorama.h5ad")

OUT_TCELL_HEAT = Path("./results/endo/figures/07_endo_tcell_suppression_heatmap_scanorama.png")
OUT_NEURO_HEAT = Path("./results/endo/figures/07_endo_neuroimmune_pain_heatmap_scanorama.png")
OUT_PGE2_HEAT = Path("./results/endo/figures/07_endo_pge2_mediator_axis_heatmap_scanorama.png")
OUT_BAR = Path("./results/endo/figures/07_endo_resistance_vs_other_communication_scanorama.png")
OUT_TISSUE_BAR = Path("./results/endo/figures/07_endo_tissue_stratified_communication_scanorama.png")
for p in [OUT_TCELL_SUM, OUT_TCELL_MAT, OUT_NEURO_SUM, OUT_NEURO_MAT, OUT_PGE2_SUM, OUT_PGE2_MAT,
          OUT_COMPARTMENTS, OUT_CCC_META, OUT_CCC_PANEL, OUT_CCC_H5AD, OUT_TCELL_HEAT, OUT_NEURO_HEAT,
          OUT_PGE2_HEAT, OUT_BAR, OUT_TISSUE_BAR]:
    p.parent.mkdir(parents=True, exist_ok=True)

GENO_LABEL_COL = "leiden_geno"
TOP_K_CLUSTERS = 5  # top five ranked clusters for main multicompartment model
MIN_CELLS_PER_CLUSTER = 25
MIN_CELLS_PER_RECEIVER = 25
EXPORT_CCC_VALIDATION_PANEL = True

ANN_COL_CANDIDATES = ["cell_type", "celltype", "CellType", "cell_type_fine", "annotation", "annot", "label", "cell_ontology_class", "Cell_Type", "author_annotation", "major_cell_type"]
TISSUE_COL_CANDIDATES = ["sample_type_rename", "tissue_type", "tissue", "lesion_type", "sample_type", "condition", "group"]
T_CELL_ANN_KEYWORDS = ["t cell", "t-cell", "tcell", "cd8", "cd4", "lymphocyte"]
CYTOTOXIC_T_MARKERS = ["CD8A", "CD8B", "NKG7", "GZMB", "GZMH", "PRF1", "GNLY", "IFNG"]
T_CELL_MARKERS = ["CD3D", "CD3E", "CD2", "TRAC", "TRBC1", "TRBC2"]

TCELL_SUPPRESSION_AXES = [
    {"axis": "PDL1_PD1", "ligands": ["CD274"], "receptors": ["PDCD1"], "receiver": "Cytotoxic_T", "kind": "LR"},
    {"axis": "PDL2_PD1", "ligands": ["PDCD1LG2"], "receptors": ["PDCD1"], "receiver": "Cytotoxic_T", "kind": "LR"},
    {"axis": "Galectin9_TIM3", "ligands": ["LGALS9"], "receptors": ["HAVCR2"], "receiver": "Cytotoxic_T", "kind": "LR"},
    {"axis": "FGL1_LAG3", "ligands": ["FGL1"], "receptors": ["LAG3"], "receiver": "Cytotoxic_T", "kind": "LR"},
    {"axis": "PVR_TIGIT", "ligands": ["PVR", "NECTIN2"], "receptors": ["TIGIT"], "receiver": "Cytotoxic_T", "kind": "LR"},
    {"axis": "TGFB_TGFBR", "ligands": ["TGFB1", "TGFB2"], "receptors": ["TGFBR1", "TGFBR2"], "receiver": "Cytotoxic_T", "kind": "complex_LR"},
    {"axis": "IL10_IL10R", "ligands": ["IL10"], "receptors": ["IL10RA", "IL10RB"], "receiver": "Cytotoxic_T", "kind": "complex_LR"},
    {"axis": "IL6_IL6R", "ligands": ["IL6"], "receptors": ["IL6R", "IL6ST"], "receiver": "Cytotoxic_T", "kind": "complex_LR"},
    {"axis": "SPP1_CD44", "ligands": ["SPP1"], "receptors": ["CD44"], "receiver": "Cytotoxic_T", "kind": "LR"},
    {"axis": "CXCL12_CXCR4", "ligands": ["CXCL12"], "receptors": ["CXCR4"], "receiver": "Cytotoxic_T", "kind": "LR"},
    {"axis": "CCL2_CCR2", "ligands": ["CCL2"], "receptors": ["CCR2"], "receiver": "Cytotoxic_T", "kind": "LR"},
]

NEUROIMMUNE_AXES = [
    {"axis": "TAC1_TACR1", "ligands": ["TAC1"], "receptors": ["TACR1"], "kind": "LR"},
    {"axis": "NGF_NTRK1", "ligands": ["NGF"], "receptors": ["NTRK1"], "kind": "LR"},
    {"axis": "NGF_NGFR", "ligands": ["NGF"], "receptors": ["NGFR"], "kind": "LR"},
    {"axis": "BDNF_NTRK2", "ligands": ["BDNF"], "receptors": ["NTRK2"], "kind": "LR"},
    {"axis": "IGF1_IGF1R", "ligands": ["IGF1"], "receptors": ["IGF1R"], "kind": "LR"},
    {"axis": "CGRP_CALCRL_RAMP1", "ligands": ["CALCA", "CALCB"], "receptors": ["CALCRL", "RAMP1"], "kind": "complex_LR"},
    {"axis": "IL1B_IL1R1", "ligands": ["IL1B"], "receptors": ["IL1R1"], "kind": "LR"},
    {"axis": "TNF_TNFR1", "ligands": ["TNF"], "receptors": ["TNFRSF1A"], "kind": "LR"},
    {"axis": "TNF_TNFR2", "ligands": ["TNF"], "receptors": ["TNFRSF1B"], "kind": "LR"},
    {"axis": "KITLG_KIT", "ligands": ["KITLG"], "receptors": ["KIT"], "kind": "LR"},
]
PGE2_PRODUCTION_GENES = ["PTGS2", "PTGES", "PLA2G4A"]
PGE2_RESPONSE_GENES = ["PTGER2", "PTGER4"]
NEUROIMMUNE_RECEPTOR_GENES = ["TACR1", "NTRK1", "NGFR", "NTRK2", "IGF1R", "CALCRL", "RAMP1", "IL1R1", "TNFRSF1A", "TNFRSF1B", "KIT", "PTGER2", "PTGER4"]

RECEIVER_KEYWORDS = {
    "Mast_Cells": ["mast"],
    "Myeloid_Macrophage": ["macrophage", "myeloid", "monocyte", "dc", "dendritic"],
    "Stromal_Fibroblast": ["stromal", "fibroblast", "stroma", "fib", "mesenchymal"],
    "Perivascular_Endothelial": ["perivascular", "endothelial", "mural", "pericyte", "rgs5", "vascular"],
    "Epithelial": ["epithelial", "epithelium", "epi", "glandular"],
}


def _read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty CSV: {path}")
    return df


def _copy_with_lognorm_X(adata):
    out = adata.copy()
    if "lognorm" in out.layers:
        out.X = out.layers["lognorm"].copy()
    elif out.raw is not None:
        raw = out.raw.to_adata(); raw.obs = out.obs.copy(); out = raw
    else:
        print("   ! WARNING: lognorm layer/raw unavailable; using adata.X.")
    return out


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


def _ensure_labels(adata, labels_path):
    if GENO_LABEL_COL in adata.obs:
        adata.obs[GENO_LABEL_COL] = adata.obs[GENO_LABEL_COL].astype(str); return adata
    labels = pd.read_csv(labels_path, index_col=0)
    labels.index = labels.index.astype(str); adata.obs.index = adata.obs.index.astype(str)
    if GENO_LABEL_COL not in labels.columns:
        raise ValueError(f"Labels missing {GENO_LABEL_COL}: {labels_path}")
    common = adata.obs.index.intersection(labels.index)
    adata = adata[common].copy()
    adata.obs[GENO_LABEL_COL] = labels.loc[adata.obs_names, GENO_LABEL_COL].astype(str).values
    return adata


def _dense_gene(adata, mask, gene):
    if gene not in adata.var_names or mask.sum() == 0:
        return np.array([], dtype=float)
    x = adata[mask, gene].X
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x).ravel().astype(float)


def _activity(adata, mask, genes, mode="mean"):
    vals = []
    for g in genes:
        x = _dense_gene(adata, mask, g)
        if x.size:
            vals.append(float(np.mean(x) * np.mean(x > 0)))
    if not vals:
        return 0.0
    if mode == "min": return float(np.min(vals))
    if mode == "max": return float(np.max(vals))
    return float(np.mean(vals))


def _axis_score(adata, sender_mask, receiver_mask, axis):
    lig = _activity(adata, sender_mask, axis["ligands"], mode="mean")
    rec = _activity(adata, receiver_mask, axis["receptors"], mode="min" if len(axis["receptors"]) > 1 else "mean")
    return float(lig * rec), lig, rec


def _pge2_score(adata, sender_mask, receiver_mask):
    prod = _activity(adata, sender_mask, PGE2_PRODUCTION_GENES, mode="mean")
    resp = _activity(adata, receiver_mask, PGE2_RESPONSE_GENES, mode="mean")
    return float(prod * resp), prod, resp


def _detect_t_cells(adata, ann_col=None):
    if ann_col and ann_col in adata.obs:
        ann = adata.obs[ann_col].astype(str).str.lower()
        mask = np.zeros(adata.n_obs, dtype=bool)
        for kw in T_CELL_ANN_KEYWORDS:
            mask |= ann.str.contains(re.escape(kw), regex=True).values
        if mask.sum() >= max(25, int(0.005 * adata.n_obs)):
            return mask, "annotation"
    valid = [g for g in T_CELL_MARKERS if g in adata.var_names]
    if len(valid) >= 2:
        sc.tl.score_genes(adata, valid, score_name="TCell_Score", use_raw=False)
        return adata.obs["TCell_Score"].values >= float(adata.obs["TCell_Score"].quantile(0.85)), "marker_score"
    return np.zeros(adata.n_obs, dtype=bool), "none"


def _detect_cytotoxic_t_cells(adata, ann_col=None):
    tmask, mode = _detect_t_cells(adata, ann_col)
    valid = [g for g in CYTOTOXIC_T_MARKERS if g in adata.var_names]
    if len(valid) >= 2 and tmask.sum() > 0:
        sc.tl.score_genes(adata, valid, score_name="Cytotoxic_T_Score", use_raw=False)
        vals = adata.obs["Cytotoxic_T_Score"].values
        thresh = np.quantile(vals[tmask], 0.50)
        cmask = tmask & (vals >= thresh)
        if cmask.sum() >= max(25, int(0.0025 * adata.n_obs)):
            return cmask, f"{mode}+cytotoxic_marker_score"
    return tmask, mode + "_all_tcells_fallback"


def _load_selected_cluster():
    meta = _read_csv(RESIST_META)
    return str(meta.iloc[0]["selected_cluster"])


def _load_top_clusters(k):
    df = _read_csv(RESIST_RANK)
    score_col = next((c for c in ["immune_pain_hub_score", "resistance_score", "score"] if c in df.columns), None)
    if score_col:
        df = df.sort_values(score_col, ascending=False)
    elif "rank" in df.columns:
        df = df.sort_values("rank")
    out, seen = [], set()
    for cl in df["cluster"].astype(str):
        if cl not in seen:
            seen.add(cl); out.append(cl)
    return out[:k]


def _annotation_receiver_masks(adata, ann_col):
    masks = {}
    if ann_col and ann_col in adata.obs:
        ann = adata.obs[ann_col].astype(str).str.lower()
        for name, kws in RECEIVER_KEYWORDS.items():
            m = np.zeros(adata.n_obs, dtype=bool)
            for kw in kws:
                m |= ann.str.contains(kw, regex=False).values
            if m.sum() >= MIN_CELLS_PER_RECEIVER:
                masks[name] = m
    # Add receptor-positive lesion compartment independent of annotation.
    valid = [g for g in NEUROIMMUNE_RECEPTOR_GENES if g in adata.var_names]
    if len(valid) >= 2:
        sc.tl.score_genes(adata, valid, score_name="Neuroimmune_Receptor_Readiness", use_raw=False)
        m = adata.obs["Neuroimmune_Receptor_Readiness"].values >= float(adata.obs["Neuroimmune_Receptor_Readiness"].quantile(0.85))
        if m.sum() >= MIN_CELLS_PER_RECEIVER:
            masks["Neuroimmune_Receptor_Positive"] = m
    return masks


def _compute(adata, clusters, receiver_masks, axes, selected_cluster, analysis):
    rows = []
    for cl in clusters:
        sender = adata.obs[GENO_LABEL_COL].astype(str).values == str(cl)
        if sender.sum() < MIN_CELLS_PER_CLUSTER:
            continue
        for receiver_name, receiver in receiver_masks.items():
            if receiver.sum() < MIN_CELLS_PER_RECEIVER:
                continue
            for axis in axes:
                score, lig, rec = _axis_score(adata, sender, receiver, axis)
                rows.append({
                    "analysis": analysis, "cluster": str(cl), "receiver_compartment": receiver_name,
                    "axis": axis["axis"], "kind": axis["kind"], "ligands": ";".join(axis["ligands"]),
                    "receptors": ";".join(axis["receptors"]), "n_sender": int(sender.sum()), "n_receiver": int(receiver.sum()),
                    "ligand_activity_sender": lig, "receptor_activity_receiver": rec, "communication_score": score,
                    "is_selected_hub": str(cl) == str(selected_cluster),
                })
    return pd.DataFrame(rows)


def _compute_pge2(adata, clusters, receiver_masks, selected_cluster):
    rows = []
    for cl in clusters:
        sender = adata.obs[GENO_LABEL_COL].astype(str).values == str(cl)
        if sender.sum() < MIN_CELLS_PER_CLUSTER:
            continue
        for receiver_name, receiver in receiver_masks.items():
            score, prod, resp = _pge2_score(adata, sender, receiver)
            rows.append({"cluster": str(cl), "receiver_compartment": receiver_name,
                         "mediator_axis": "PTGS2/PTGES/PLA2G4A_to_PGE2_to_PTGER2/PTGER4",
                         "sender_production_genes": ";".join(PGE2_PRODUCTION_GENES), "receiver_response_genes": ";".join(PGE2_RESPONSE_GENES),
                         "production_activity_sender": prod, "response_activity_receiver": resp, "mediator_axis_score": score,
                         "n_sender": int(sender.sum()), "n_receiver": int(receiver.sum()), "is_selected_hub": str(cl) == str(selected_cluster)})
    return pd.DataFrame(rows)


def _matrix_heatmap(df, out_mat, out_fig, title, score_col, index_col="axis"):
    if df.empty:
        return
    df = df.copy(); df[score_col] = pd.to_numeric(df[score_col], errors="coerce").fillna(0)
    df["cluster_receiver"] = df["cluster"].astype(str) + "→" + df["receiver_compartment"].astype(str)
    mat = df.pivot_table(index=index_col, columns="cluster_receiver", values=score_col, aggfunc="max", fill_value=0.0)
    mat.to_csv(out_mat)
    keep = mat.max(axis=1).sort_values(ascending=False).head(min(30, mat.shape[0])).index
    mat = mat.loc[keep]
    plt.figure(figsize=(max(9, 0.45 * mat.shape[1] + 3), max(5, 0.4 * mat.shape[0] + 2)))
    plt.imshow(mat.values, aspect="auto", cmap="Reds")
    plt.xticks(range(mat.shape[1]), mat.columns.astype(str), rotation=60, ha="right", fontsize=7)
    plt.yticks(range(mat.shape[0]), mat.index.astype(str), fontsize=8)
    plt.colorbar(label=score_col)
    plt.title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()


def _bar_total(df, selected_cluster, out_path):
    if df.empty:
        return
    tot = df.groupby("cluster", as_index=False)["communication_score"].sum().sort_values("communication_score")
    colors = ["#B71C1C" if str(c) == str(selected_cluster) else "#BDBDBD" for c in tot["cluster"]]
    plt.figure(figsize=(9, max(4, 0.45 * len(tot))))
    plt.barh(tot["cluster"].astype(str), tot["communication_score"], color=colors)
    plt.xlabel("Total cytotoxic T-cell suppression communication score")
    plt.ylabel("GenoRefine cluster")
    plt.title("Immune-pain hub vs other clusters: cytotoxic T-cell suppression")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _tissue_stratified(adata, selected_cluster, tissue_col, cytotoxic_mask, out_path):
    if not tissue_col or tissue_col not in adata.obs:
        return
    hub = adata.obs[GENO_LABEL_COL].astype(str).values == str(selected_cluster)
    rows = []
    for tissue in sorted(adata.obs.loc[hub, tissue_col].astype(str).unique()):
        sender = hub & (adata.obs[tissue_col].astype(str).values == tissue)
        if sender.sum() < 10:
            continue
        total = 0.0
        for axis in TCELL_SUPPRESSION_AXES:
            s, _, _ = _axis_score(adata, sender, cytotoxic_mask, axis)
            total += s
        rows.append({"tissue_type": tissue, "total_tcell_suppression": total, "n_sender_cells": int(sender.sum())})
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("total_tcell_suppression", ascending=False)
    colors_map = {"EcP": "#B71C1C", "EcO": "#E53935", "EuE": "#FB8C00", "EcPA": "#FFA726", "Ctrl": "#78909C"}
    plt.figure(figsize=(8, 4))
    plt.bar(df["tissue_type"], df["total_tcell_suppression"], color=[colors_map.get(x, "#BDBDBD") for x in df["tissue_type"]])
    plt.ylabel("Total T-cell suppression score")
    plt.xlabel("Tissue type")
    plt.title(f"Selected hub cluster {selected_cluster}: tissue-stratified T-cell suppression")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _export_ccc_validation_panel(adata, ann_col, tissue_col):
    genes = set(PGE2_PRODUCTION_GENES + PGE2_RESPONSE_GENES)
    for axis in TCELL_SUPPRESSION_AXES + NEUROIMMUNE_AXES:
        genes.update(axis["ligands"]); genes.update(axis["receptors"])
    genes = sorted([g for g in genes if g in adata.var_names])
    panel_rows = []
    for axis in TCELL_SUPPRESSION_AXES + NEUROIMMUNE_AXES:
        panel_rows.append({"axis": axis["axis"], "kind": axis["kind"], "ligands": ";".join(axis["ligands"]), "receptors": ";".join(axis["receptors"])})
    panel_rows.append({"axis": "PGE2_mediator", "kind": "mediator_axis", "ligands": ";".join(PGE2_PRODUCTION_GENES), "receptors": ";".join(PGE2_RESPONSE_GENES)})
    pd.DataFrame(panel_rows).to_csv(OUT_CCC_PANEL, sep="\t", index=False)
    meta = pd.DataFrame(index=adata.obs_names.astype(str))
    meta["Cell"] = meta.index
    meta["cell_type"] = adata.obs[ann_col].astype(str).values if ann_col and ann_col in adata.obs else "NA"
    meta["leiden_geno"] = adata.obs[GENO_LABEL_COL].astype(str).values
    meta["tissue_type"] = adata.obs[tissue_col].astype(str).values if tissue_col and tissue_col in adata.obs else "NA"
    meta.to_csv(OUT_CCC_META, sep="\t", index=False)
    if EXPORT_CCC_VALIDATION_PANEL and genes:
        panel = adata[:, genes].copy()
        panel.write_h5ad(OUT_CCC_H5AD)


def main() -> None:
    print("--- 07: SCANORAMA TOP5 COMMUNICATION ANALYSIS v4 ---")
    required = [DATA_PATH, LABELS_PATH, RESIST_META, RESIST_RANK]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required SCANORAMA Script 07 input(s):\\n  " + "\\n  ".join(missing))
    if "scanorama" not in str(LABELS_PATH).lower() or "scanorama" not in str(RESIST_RANK).lower():
        raise ValueError("This Script 07 file must use SCANORAMA specific labels/ranking/metadata.")

    adata0 = sc.read_h5ad(DATA_PATH)
    adata0.obs_names = adata0.obs_names.astype(str); adata0.var_names = adata0.var_names.astype(str); adata0.var_names_make_unique()
    adata = _copy_with_lognorm_X(adata0)
    adata = _ensure_labels(adata, LABELS_PATH)
    selected = _load_selected_cluster()
    clusters = _load_top_clusters(TOP_K_CLUSTERS)
    if selected not in clusters:
        clusters = [selected] + [c for c in clusters if c != selected]
        clusters = clusters[:TOP_K_CLUSTERS]
    ann_col = _find_col(adata, ANN_COL_CANDIDATES)
    tissue_col = _find_col(adata, TISSUE_COL_CANDIDATES)
    print(f"Selected hub={selected}; clusters={clusters}; ann={ann_col}; tissue={tissue_col}")

    cytotoxic_mask, cytotoxic_mode = _detect_cytotoxic_t_cells(adata, ann_col)
    if cytotoxic_mask.sum() == 0:
        raise ValueError("No cytotoxic/T-cell compartment detected.")
    receiver_masks = _annotation_receiver_masks(adata, ann_col)
    if not receiver_masks:
        raise ValueError("No neuroimmune-responsive receiver compartments detected.")
    pd.DataFrame([{"receiver_compartment": "Cytotoxic_T", "n_cells": int(cytotoxic_mask.sum()), "detection_mode": cytotoxic_mode}] +
                 [{"receiver_compartment": k, "n_cells": int(v.sum()), "detection_mode": "annotation_or_receptor_score"} for k, v in receiver_masks.items()]).to_csv(OUT_COMPARTMENTS, index=False)

    tcell_df = _compute(adata, clusters, {"Cytotoxic_T": cytotoxic_mask}, TCELL_SUPPRESSION_AXES, selected, "T_cell_suppression")
    neuro_df = _compute(adata, clusters, receiver_masks, NEUROIMMUNE_AXES, selected, "Neuroimmune_pain")
    pge2_df = _compute_pge2(adata, clusters, receiver_masks, selected)

    if not tcell_df.empty:
        totals = tcell_df.groupby("cluster", as_index=False)["communication_score"].sum().rename(columns={"communication_score": "total_tcell_suppression"})
        tcell_df = tcell_df.merge(totals, on="cluster", how="left").sort_values(["is_selected_hub", "total_tcell_suppression", "communication_score"], ascending=[False, False, False])
        tcell_df.to_csv(OUT_TCELL_SUM, index=False)
        _matrix_heatmap(tcell_df, OUT_TCELL_MAT, OUT_TCELL_HEAT, "Endometriosis cytotoxic T-cell suppression axes", "communication_score")
        _bar_total(tcell_df, selected, OUT_BAR)
    if not neuro_df.empty:
        neuro_df.to_csv(OUT_NEURO_SUM, index=False)
        _matrix_heatmap(neuro_df, OUT_NEURO_MAT, OUT_NEURO_HEAT, "Endometriosis neuroimmune-responsive communication", "communication_score")
    if not pge2_df.empty:
        pge2_df.to_csv(OUT_PGE2_SUM, index=False)
        _matrix_heatmap(pge2_df.rename(columns={"mediator_axis": "axis"}), OUT_PGE2_MAT, OUT_PGE2_HEAT, "PGE2 mediator-production × receptor-response axis", "mediator_axis_score")

    _tissue_stratified(adata, selected, tissue_col, cytotoxic_mask, OUT_TISSUE_BAR)
    _export_ccc_validation_panel(adata, ann_col, tissue_col)
    print(f"T-cell suppression: {OUT_TCELL_SUM}")
    print(f"Neuroimmune communication: {OUT_NEURO_SUM}")
    print(f"PGE2 mediator axis: {OUT_PGE2_SUM}")
    print(f"CellPhoneDB/LIANA panel h5ad: {OUT_CCC_H5AD}")


if __name__ == "__main__":
    main()
