#!/usr/bin/env python
# 05_endo_multicluster_drug_query_pipeline.py
#
# PIPELINE STAGE:
# Endometriosis — Harmony multi-cluster niche drug prioritization
#
# Purpose:
#   Builds a multi-compartment drug model from the top-ranked Script 03 Harmony
#   immune-pain/T-cell suppressive clusters rather than only the single selected hub.
#
# Main idea:
#   - Script 03 identifies a ranked lesion niche.
#   - This script takes the top N clusters, extracts per-cluster marker/signature genes,
#     annotates each gene by therapeutic track, queries DGIdb, and writes cluster-specific
#     drug candidate tables.
#
# Default inputs:
#   ./results/endo/tables/03_endo_resistance_cluster_ranking_harmony.csv
#   ./results/endo/tables/03_endo_resistance_signature_harmony.csv
#   ./results/endo/tables/03_endo_resistance_lr_scores_harmony.csv
#   ./results/endo/tables/03_endo_pge2_mediator_axis_scores_harmony.csv
#   ./results/endo/pseudobulk/04_endo_pseudobulk_top_genes.csv
#   ./results/endo/pseudobulk/04_endo_pseudobulk_neuroimmune_genes.csv
#
# Key outputs:
#   ./results/endo/tables/05_endo_multicluster_drug_candidates_harmony.csv
#   ./results/endo/tables/05_endo_multicluster_drug_candidates_long_harmony.csv
#   ./results/endo/tables/05_endo_multicluster_cluster_summary_harmony.csv
#   ./results/endo/tables/05_endo_multicluster_shortlists_harmony.csv
#
# Notes:
#   - DGIdb requires internet access when run locally.
#   - If DGIdb is unavailable, the script still writes annotated gene-level target tables
#     with Evidence_Source="DGIdb_no_hit_or_offline".
#   - This script does not replace the single-hub 05 pipeline; it complements it.

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import json
import time
import warnings

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

DISEASE = "endometriosis"
METHOD = "harmony_genorefine"
TOP_N_CLUSTERS = 5
TOP_N_GENES_PER_CLUSTER = 120
REQUIRE_FDA_APPROVED = False

TABLE_DIR = Path("./results/endo/tables")
PSEUDO_DIR = Path("./results/endo/pseudobulk")
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RANK_PATH = TABLE_DIR / "03_endo_resistance_cluster_ranking_harmony.csv"
SIG_PATH = TABLE_DIR / "03_endo_resistance_signature_harmony.csv"
LR_PATH = TABLE_DIR / "03_endo_resistance_lr_scores_harmony.csv"
PGE2_PATH = TABLE_DIR / "03_endo_pge2_mediator_axis_scores_harmony.csv"
PSEUDOBULK_TOP = PSEUDO_DIR / "04_endo_pseudobulk_top_genes.csv"
PSEUDOBULK_NI = PSEUDO_DIR / "04_endo_pseudobulk_neuroimmune_genes.csv"
SPECIFICITY_PATH = TABLE_DIR / "06_endo_resistance_specificity_summary_harmony.csv"

OUT_MASTER = TABLE_DIR / "05_endo_multicluster_drug_candidates_harmony.csv"
OUT_LONG = TABLE_DIR / "05_endo_multicluster_drug_candidates_long_harmony.csv"
OUT_NO_DRUGS = TABLE_DIR / "05_endo_multicluster_no_drugs_harmony.csv"
OUT_CLUSTER_SUMMARY = TABLE_DIR / "05_endo_multicluster_cluster_summary_harmony.csv"
OUT_SHORTLISTS = TABLE_DIR / "05_endo_multicluster_shortlists_harmony.csv"
OUT_GENE_INPUTS = TABLE_DIR / "05_endo_multicluster_gene_inputs_harmony.csv"
OUT_CLUE_JSON = TABLE_DIR / "05_endo_multicluster_clue_signatures_harmony.json"
OUT_RUN_SUMMARY = TABLE_DIR / "05_endo_multicluster_run_summary_harmony.csv"

DGIDB_URL = "https://dgidb.org/api/graphql"
DGIDB_TIMEOUT = 60
DGIDB_CHUNK = 50
DGIDB_SLEEP_S = 0.25

# ---------------------------------------------------------------------
# Therapeutic tracks and curated targets
# ---------------------------------------------------------------------
PAIN_GENES = {
    "PTGS2", "PTGES", "PTGER2", "PTGER4", "NGF", "NTRK1", "NGFR", "TAC1", "TACR1",
    "CALCA", "CALCB", "RAMP1", "CALCRL", "TRPV1", "IL1B", "IL1R1", "TNF", "TNFRSF1A",
    "BDNF", "NTRK2", "IGF1", "IGF1R", "UCHL1",
}
IMMUNE_GENES = {
    "CD274", "PDCD1", "PDCD1LG2", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "LGALS9", "TGFB1",
    "TGFBR1", "TGFBR2", "IL10", "IL10RA", "IL10RB", "IL6", "IL6R", "IL6ST", "CXCL12",
    "CXCR4", "CCL2", "CCR2", "SPP1", "CD44", "TOX", "ENTPD1", "CSF1", "CSF1R",
}
FIBROSIS_ANGIO_GENES = {
    "VEGFA", "VEGFB", "FLT1", "KDR", "PDGFRB", "ANGPT1", "ANGPT2", "TEK", "RGS5", "ACTA2",
    "FAP", "COL1A1", "COL1A2", "COL3A1", "FN1", "LOX", "POSTN", "MMP2", "MMP9",
    "COL6A2", "COL14A1", "COL1A1", "COL1A2", "DCN", "LUM", "FBLN1", "MGP", "CCDC80",
}
CGRP_RAMP1_GENES = {
    "CALCA", "CALCB", "RAMP1", "CALCRL", "LYZ", "LST1", "CD68", "MSR1", "MERTK", "AXL",
    "GAS6", "MFGE8", "IL10", "TGFB1", "VEGFA", "SPP1",
}
EFFEROCYTOSIS_GENES = {
    "MERTK", "AXL", "TYRO3", "GAS6", "PROS1", "MFGE8", "TIMD4", "CD36", "MARCO", "APOE",
}
PERIVASCULAR_GENES = {
    "RGS5", "ACTA2", "MCAM", "PDGFRB", "ABCC9", "CSPG4", "NOTCH3", "TEK", "PECAM1", "VWF", "CDH5",
}
CURATED_PRIORITY = (
    PAIN_GENES | IMMUNE_GENES | FIBROSIS_ANGIO_GENES |
    CGRP_RAMP1_GENES | EFFEROCYTOSIS_GENES | PERIVASCULAR_GENES
)

INTERVENTION_DIRECTION: Dict[str, Tuple[str, str]] = {
    "CALCA": ("inhibit_ligand", "Neutralize CGRP ligand; migraine-class CGRP antibodies provide clinical tractability but require endometriosis validation."),
    "CALCB": ("inhibit_ligand", "Neutralize CGRP-beta ligand; endometriosis validation required."),
    "RAMP1": ("block_receptor_axis", "Block CGRP receptor-axis component RAMP1/CALCRL."),
    "CALCRL": ("block_receptor_axis", "Block CGRP receptor-axis component CALCRL/RAMP1."),
    "NGF": ("inhibit_ligand", "Anti-NGF pathway to reduce nociceptor sensitization; safety and endometriosis validation required."),
    "NTRK1": ("block_receptor", "TrkA/NGF pathway blockade."),
    "TAC1": ("inhibit_ligand", "Substance P ligand-axis hypothesis."),
    "TACR1": ("block_receptor", "NK1R antagonist strategy."),
    "PTGS2": ("block_enzyme", "COX-2 inhibition to reduce PGE2 production."),
    "PTGES": ("block_enzyme", "mPGES-1 inhibition to reduce PGE2 production."),
    "PTGER2": ("block_receptor", "EP2 antagonist strategy."),
    "PTGER4": ("block_receptor", "EP4 antagonist strategy."),
    "IL1B": ("inhibit_ligand", "IL-1β blockade."),
    "IL1R1": ("block_receptor", "IL-1 receptor blockade."),
    "TNF": ("inhibit_ligand", "Anti-TNF; systemic immunosuppression caution."),
    "TGFB1": ("inhibit_ligand", "TGF-beta blockade; local delivery or mechanistic validation preferred."),
    "TGFBR1": ("block_receptor", "TGF-beta receptor pathway inhibition."),
    "TGFBR2": ("block_receptor", "TGF-beta receptor pathway inhibition."),
    "IL10": ("mechanistic_probe_only", "IL-10 blockade is context-dependent and may worsen inflammation."),
    "IL6": ("inhibit_ligand", "IL-6 pathway blockade."),
    "IL6R": ("block_receptor", "IL-6 receptor blockade."),
    "CXCL12": ("inhibit_ligand", "CXCL12 neutralization to reduce immune exclusion/T-cell suppression."),
    "CXCR4": ("block_receptor", "CXCR4 antagonist strategy."),
    "CCL2": ("inhibit_ligand", "Block monocyte recruitment."),
    "CCR2": ("block_receptor", "CCR2 antagonist strategy."),
    "CSF1R": ("reprogram_or_deplete_cell_state", "Macrophage survival/reprogramming target."),
    "SPP1": ("inhibit_ligand", "Osteopontin blockade; stromal/myeloid immune-exclusion hypothesis."),
    "CD44": ("block_receptor", "Block SPP1/CD44 axis."),
    "VEGFA": ("inhibit_ligand", "Anti-VEGF vascular/remodeling hypothesis; reproductive safety caution."),
    "PDGFRB": ("block_receptor", "PDGFR-beta inhibition for perivascular/fibrotic remodeling."),
    "MERTK": ("context_dependent_reprogramming", "Efferocytosis/TAM receptor target; direction depends on pro-endo macrophage context."),
    "AXL": ("reprogram_cell_state", "AXL inhibition may reduce tolerogenic macrophage programming."),
    "GAS6": ("inhibit_ligand", "GAS6/TAM receptor axis blockade."),
    "TRPV1": ("block_receptor", "Peripheral TRPV1 blockade; 10x capture caveat."),
    "FAP": ("target_fibroblast_state", "Activated fibroblast state marker; local targeting requires caution."),
    "LOX": ("block_enzyme", "Matrix crosslinking inhibition hypothesis."),
    "MMP2": ("block_enzyme", "Matrix remodeling target; broad MMP inhibition safety caveat."),
    "MMP9": ("block_enzyme", "Matrix remodeling target; broad MMP inhibition safety caveat."),
}

TRANSLATION_CAUTION: Dict[str, Tuple[str, str]] = {
    "CD274": ("HIGH", "Checkpoint blockade in benign disease is mechanistic/probe-only; immune-related adverse-event risk."),
    "PDCD1": ("HIGH", "Checkpoint blockade in benign disease is mechanistic/probe-only; immune-related adverse-event risk."),
    "CTLA4": ("HIGH", "High systemic toxicity relative to benign disease indication."),
    "TGFB1": ("MODERATE", "Systemic TGF-beta blockade is context-dependent; local delivery preferred."),
    "IL10": ("MODERATE", "Systemic IL-10 blockade may worsen inflammation."),
    "VEGFA": ("MODERATE", "Anti-angiogenic therapy has reproductive/vascular safety concerns."),
    "CSF1R": ("MODERATE", "Macrophage depletion/reprogramming may affect host defense and tissue repair."),
    "MERTK": ("MODERATE", "Direction is context-dependent; do not interpret high efferocytosis score as simply harmful or protective."),
    "NGF": ("MODERATE", "Anti-NGF class has important safety/regulatory history; endometriosis-specific risk evaluation required."),
    "CALCA": ("LOW", "CGRP-pathway agents are clinically tractable in migraine; endometriosis-specific efficacy and reproductive safety require validation."),
    "RAMP1": ("LOW", "CGRP receptor-axis is clinically tractable; endometriosis-specific validation required."),
    "PTGS2": ("LOW", "COX-2 inhibitors are clinically available; long-term cardiovascular/GI risks."),
}

EFFEROCYTOSIS_CONTEXT_WARNING = (
    "Interpret only in context: high MERTK/AXL/GAS6/MFGE8 with IL10/TGFB1/SPP1/CGRP-RAMP1 support may indicate a pro-endometriosis macrophage state, not active resolution."
)


def _read_csv_optional(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _gene_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["names", "gene", "Gene", "symbol", "Symbol", "GENE", "Target", "target"]:
        if c in df.columns:
            return c
    return None


def _score_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["scores", "score", "logfoldchanges", "log2FoldChange", "immune_pain_hub_score", "padj"]:
        if c in df.columns:
            return c
    return None


def _track(gene: str) -> str:
    g = gene.upper()
    tracks = []
    if g in PAIN_GENES:
        tracks.append("Pain/Neuroimmune")
    if g in IMMUNE_GENES:
        tracks.append("Immune_Tolerance")
    if g in FIBROSIS_ANGIO_GENES:
        tracks.append("Fibrosis/Angiogenesis")
    if g in CGRP_RAMP1_GENES:
        tracks.append("CGRP_RAMP1_Macrophage")
    if g in EFFEROCYTOSIS_GENES:
        tracks.append("Efferocytosis_Context")
    if g in PERIVASCULAR_GENES:
        tracks.append("Perivascular")
    return ";".join(tracks) if tracks else "Other"


def _direction(gene: str) -> Tuple[str, str]:
    g = gene.upper()
    if g in INTERVENTION_DIRECTION:
        return INTERVENTION_DIRECTION[g]
    if g.startswith("IL") or g.startswith("CXCL") or g.startswith("CCL") or g in {"TNF", "TGFB1", "VEGFA", "NGF", "BDNF"}:
        return "inhibit_ligand", "Ligand/cytokine/growth-factor default direction."
    if g.endswith("R") or g.startswith("NTRK") or g.startswith("PTGER"):
        return "block_receptor", "Receptor default direction."
    if g.startswith("PTGS") or g.startswith("PTGES") or g.startswith("MMP") or g == "LOX":
        return "block_enzyme", "Enzyme default direction."
    return "mechanistic_probe_only", "No clear therapeutic direction; prioritize as biological mechanism/probe."


def _caution(gene: str) -> Tuple[str, str]:
    g = gene.upper()
    return TRANSLATION_CAUTION.get(g, ("NONE", ""))


def _top_clusters(rank: pd.DataFrame) -> pd.DataFrame:
    if rank.empty:
        raise FileNotFoundError(f"Missing or empty cluster ranking: {RANK_PATH}")
    df = rank.copy()
    if "rank" in df.columns:
        df = df.sort_values("rank", ascending=True)
    elif "immune_pain_hub_score" in df.columns:
        df = df.sort_values("immune_pain_hub_score", ascending=False)
    else:
        raise ValueError("Ranking file must contain 'rank' or 'immune_pain_hub_score'.")
    df["cluster"] = df["cluster"].astype(str)
    return df.head(TOP_N_CLUSTERS).copy()


def _parse_marker_preview(s: str) -> list[str]:
    out, seen = [], set()
    for g in str(s).replace(",", ";").split(";"):
        g = g.strip()
        if g and g.lower() != "nan" and g.upper() not in seen:
            seen.add(g.upper())
            out.append(g)
    return out


def _cluster_gene_inputs(rank_top: pd.DataFrame, selected_sig: pd.DataFrame) -> pd.DataFrame:
    """Create per-cluster gene input table.

    Script 03 currently exports the full ranked table and a single selected-cluster signature.
    For all top clusters, we use top_markers_preview plus curated biology genes supported by
    each cluster's high module/axis scores. The selected cluster additionally receives its
    full top signature from Script 03.
    """
    rows = []

    selected_sig_genes = []
    selected_sig_scores = {}
    if not selected_sig.empty:
        gcol = _gene_col(selected_sig) or selected_sig.columns[0]
        scol = _score_col(selected_sig)
        for _, r in selected_sig.iterrows():
            g = str(r[gcol]).strip()
            if not g or g.lower() == "nan":
                continue
            if g.upper() not in {x.upper() for x in selected_sig_genes}:
                selected_sig_genes.append(g)
            if scol:
                try:
                    selected_sig_scores[g.upper()] = float(r[scol])
                except Exception:
                    pass

    # Gene families added according to high module scores.
    module_gene_map = {
        "score_tcell_suppression": ["CXCL12", "CXCR4", "CCL2", "CCR2", "IL6", "IL6R", "IL6ST", "TGFB1", "TGFBR1", "TGFBR2", "SPP1", "CD44", "CD274", "PDCD1LG2", "LGALS9", "PVR", "TIGIT"],
        "score_macrophage_tolerance": ["LYZ", "LST1", "CD68", "CD163", "MRC1", "FOLR2", "MSR1", "APOE", "C1QA", "C1QB", "C1QC", "IL10", "TGFB1", "CSF1R", "SPP1", "MERTK"],
        "score_neuroimmune_pain": ["TAC1", "TACR1", "NGF", "NTRK1", "NGFR", "BDNF", "NTRK2", "IGF1", "IGF1R", "CALCA", "CALCB", "CALCRL", "RAMP1", "PTGS2", "PTGES", "PTGER2", "PTGER4", "IL1B", "IL1R1", "TNF", "TNFRSF1A", "TRPV1", "UCHL1"],
        "score_cgrp_ramp1_macrophage": ["CALCA", "CALCB", "RAMP1", "CALCRL", "LYZ", "LST1", "CD68", "MSR1", "MERTK", "AXL", "GAS6", "MFGE8", "IL10", "TGFB1", "VEGFA", "SPP1"],
        "score_efferocytosis_context": ["MERTK", "AXL", "TYRO3", "GAS6", "PROS1", "MFGE8", "TIMD4", "CD36", "MARCO", "APOE"],
        "score_perivascular_angiogenic": ["RGS5", "ACTA2", "MCAM", "PDGFRB", "ABCC9", "CSPG4", "NOTCH3", "VEGFA", "VEGFB", "ANGPT1", "ANGPT2", "TEK", "PECAM1", "VWF", "CDH5"],
        "score_fibrosis_remodeling": ["COL1A1", "COL1A2", "COL3A1", "FN1", "LUM", "DCN", "ACTA2", "TAGLN", "MMP2", "MMP9", "TIMP1", "TGFB1", "TGFB2", "FAP", "LOX", "POSTN"],
    }

    for i, r in rank_top.reset_index(drop=True).iterrows():
        cluster = str(r["cluster"])
        cluster_rank = int(r.get("rank", i + 1))
        top_annotation = str(r.get("top_annotation", ""))
        dominant_tissue = str(r.get("dominant_tissue", ""))
        hub_score = r.get("immune_pain_hub_score", np.nan)

        genes = []
        source_map = {}

        # Marker preview from ranking file.
        for g in _parse_marker_preview(r.get("top_markers_preview", "")):
            genes.append(g)
            source_map[g.upper()] = "cluster_marker_preview"

        # Add full selected signature only for the top selected cluster.
        if cluster_rank == 1:
            for g in selected_sig_genes[:TOP_N_GENES_PER_CLUSTER]:
                genes.append(g)
                source_map.setdefault(g.upper(), "selected_cluster_full_signature")

        # Add module-informed curated genes for high-scoring modules.
        for score_col, gene_list in module_gene_map.items():
            val = pd.to_numeric(pd.Series([r.get(score_col, np.nan)]), errors="coerce").iloc[0]
            if pd.notna(val) and float(val) >= 0.60:
                for g in gene_list:
                    genes.append(g)
                    source_map.setdefault(g.upper(), f"module_supported:{score_col}")

        # Deduplicate.
        clean, seen = [], set()
        for g in genes:
            g = str(g).strip()
            if g and g.upper() not in seen:
                seen.add(g.upper())
                clean.append(g)

        for g in clean[:TOP_N_GENES_PER_CLUSTER]:
            rows.append({
                "Cluster": cluster,
                "Cluster_Rank": cluster_rank,
                "Cluster_Annotation": top_annotation,
                "Dominant_Tissue": dominant_tissue,
                "Cluster_Hub_Score": hub_score,
                "Gene": g,
                "Gene_Input_Source": source_map.get(g.upper(), "curated_or_unknown"),
                "Signature_Score": selected_sig_scores.get(g.upper(), np.nan),
            })

    return pd.DataFrame(rows)


def _evidence_context() -> dict:
    lr = _read_csv_optional(LR_PATH)
    pge2 = _read_csv_optional(PGE2_PATH)
    pseudo = pd.concat([_read_csv_optional(PSEUDOBULK_TOP), _read_csv_optional(PSEUDOBULK_NI)], ignore_index=True)
    spec = _read_csv_optional(SPECIFICITY_PATH)

    lr_genes_by_cluster: dict[str, set[str]] = {}
    if not lr.empty and "cluster" in lr.columns:
        for _, r in lr.iterrows():
            cl = str(r.get("cluster", ""))
            lr_genes_by_cluster.setdefault(cl, set())
            for col in ["ligands", "receptors", "ligand", "receptor"]:
                if col in lr.columns:
                    for g in str(r.get(col, "")).replace(",", ";").split(";"):
                        if g.strip():
                            lr_genes_by_cluster[cl].add(g.strip().upper())

    pge2_clusters = set()
    if not pge2.empty and "cluster" in pge2.columns:
        pge2_clusters = set(pge2["cluster"].astype(str))

    pseudo_map = {}
    if not pseudo.empty and "gene" in pseudo.columns:
        for g, sub in pseudo.groupby(pseudo["gene"].astype(str).str.upper()):
            sub2 = sub.copy()
            if "padj" in sub2.columns:
                sub2["padj"] = pd.to_numeric(sub2["padj"], errors="coerce").fillna(1)
                sub2 = sub2.sort_values("padj")
            r = sub2.iloc[0]
            pseudo_map[g] = {
                "pseudobulk_supported": bool(float(r.get("padj", 1)) < 0.10) if "padj" in sub2.columns else True,
                "pseudobulk_best_comparison": str(r.get("comparison", "")),
                "pseudobulk_best_cell_type": str(r.get("cell_type", "")),
                "pseudobulk_best_log2FC": r.get("log2FoldChange", np.nan),
                "pseudobulk_best_padj": r.get("padj", np.nan),
            }

    spec_map = {}
    if not spec.empty and "Gene" in spec.columns:
        for g, sub in spec.groupby(spec["Gene"].astype(str).str.upper()):
            r = sub.iloc[0]
            delta = pd.to_numeric(pd.Series([r.get("delta_mean", np.nan)]), errors="coerce").iloc[0]
            spec_map[g] = {
                "specificity_supported": bool(pd.notna(delta) and delta > 0),
                "specificity_delta_mean": delta,
            }

    return {
        "lr_genes_by_cluster": lr_genes_by_cluster,
        "pge2_clusters": pge2_clusters,
        "pseudo_map": pseudo_map,
        "spec_map": spec_map,
    }


def _annotate_gene(row: pd.Series, context: dict) -> dict:
    gene = str(row["Gene"]).strip()
    g = gene.upper()
    cluster = str(row["Cluster"])
    direction, direction_note = _direction(gene)
    caution_level, caution_text = _caution(gene)

    present_in_cluster_marker = str(row.get("Gene_Input_Source", "")).startswith("cluster_marker")
    present_in_selected_signature = "signature" in str(row.get("Gene_Input_Source", "")).lower()
    module_supported = "module_supported" in str(row.get("Gene_Input_Source", ""))

    lr_supported = g in context["lr_genes_by_cluster"].get(cluster, set())
    pge2_supported = (cluster in context["pge2_clusters"]) and (g in {"PTGS2", "PTGES", "PLA2G4A", "PTGER2", "PTGER4"})

    pseudo = context["pseudo_map"].get(g, {})
    spec = context["spec_map"].get(g, {})
    pseudo_supported = bool(pseudo.get("pseudobulk_supported", False))
    specificity_supported = bool(spec.get("specificity_supported", False))

    curated = g in CURATED_PRIORITY
    evidence_score = sum([
        present_in_cluster_marker,
        present_in_selected_signature,
        module_supported,
        lr_supported,
        pge2_supported,
        pseudo_supported,
        specificity_supported,
        curated,
    ])

    if evidence_score >= 5:
        priority_tier = "Tier 1"
    elif evidence_score >= 3:
        priority_tier = "Tier 2"
    else:
        priority_tier = "Tier 3"

    if curated and evidence_score >= 3:
        source_class = "data_supported_curated_priority"
    elif curated:
        source_class = "curated_priority"
    elif evidence_score >= 2:
        source_class = "data_supported"
    else:
        source_class = "mechanistic_or_signature_only"

    return {
        "Disease": DISEASE,
        "Method": METHOD,
        "Cluster": cluster,
        "Cluster_Rank": int(row.get("Cluster_Rank", 0)),
        "Cluster_Annotation": row.get("Cluster_Annotation", ""),
        "Dominant_Tissue": row.get("Dominant_Tissue", ""),
        "Cluster_Hub_Score": row.get("Cluster_Hub_Score", np.nan),
        "Gene": gene,
        "Therapeutic_Track": _track(gene),
        "Target_Source_Class": source_class,
        "Priority_Tier": priority_tier,
        "Evidence_Score_0_to_8": int(evidence_score),
        "Gene_Input_Source": row.get("Gene_Input_Source", ""),
        "Signature_Score": row.get("Signature_Score", np.nan),
        "present_in_cluster_marker_preview": bool(present_in_cluster_marker),
        "present_in_selected_cluster_signature": bool(present_in_selected_signature),
        "module_supported": bool(module_supported),
        "ligand_receptor_supported_in_same_cluster": bool(lr_supported),
        "pge2_mediator_supported_in_same_cluster": bool(pge2_supported),
        "pseudobulk_supported": bool(pseudo_supported),
        "pseudobulk_best_comparison": pseudo.get("pseudobulk_best_comparison", ""),
        "pseudobulk_best_cell_type": pseudo.get("pseudobulk_best_cell_type", ""),
        "pseudobulk_best_log2FC": pseudo.get("pseudobulk_best_log2FC", np.nan),
        "pseudobulk_best_padj": pseudo.get("pseudobulk_best_padj", np.nan),
        "specificity_supported": bool(specificity_supported),
        "specificity_delta_mean": spec.get("specificity_delta_mean", np.nan),
        "Desired_Intervention_Direction": direction,
        "Intervention_Rationale": direction_note,
        "Translation_Caution_Level": caution_level,
        "Translation_Caution_Text": caution_text,
        "Efferocytosis_Context_Warning": EFFEROCYTOSIS_CONTEXT_WARNING if g in EFFEROCYTOSIS_GENES else "",
    }


def chunked(xs: List[str], n: int) -> Iterable[List[str]]:
    for i in range(0, len(xs), n):
        yield xs[i:i+n]


def query_dgidb(genes: List[str]) -> Optional[dict]:
    if not genes:
        return None
    query = """
    query getInteractions($names: [String!]!) {
      genes(names: $names) {
        nodes {
          name
          interactions {
            drug { name approved }
            interactionScore
          }
        }
      }
    }"""
    try:
        resp = requests.post(
            DGIDB_URL,
            json={"query": query, "variables": {"names": genes}},
            timeout=DGIDB_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"DGIdb query failed for chunk ({len(genes)} genes): {e}")
        return None


def _uniq_sorted(vals):
    return sorted({str(v) for v in vals if str(v).strip() and str(v).lower() != "nan"})


def _write_cluster_clue_signatures(gene_inputs: pd.DataFrame) -> None:
    payload = {}
    for cl, sub in gene_inputs.groupby("Cluster"):
        # This is intentionally a cluster marker/module input signature, not a DE-derived
        # up/down causal perturbation result.
        genes = []
        seen = set()
        for g in sub["Gene"].astype(str).tolist():
            if g and g.upper() not in seen:
                seen.add(g.upper())
                genes.append(g)
        payload[str(cl)] = {
            "up": genes[:150],
            "down": [],
            "note": "Cluster-specific marker/module signature for CLUE/LINCS-style exploratory query; no down genes inferred here.",
        }
    OUT_CLUE_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    print("--- 05: HARMONY MULTI-CLUSTER ENDO DRUG PRIORITIZATION ---")
    print(f"Method: {METHOD}")
    print(f"Top clusters: {TOP_N_CLUSTERS}")

    required = [RANK_PATH, SIG_PATH, LR_PATH, PGE2_PATH]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required Harmony Script 03 input(s):\n  " + "\n  ".join(missing))
    if "harmony" not in str(RANK_PATH).lower():
        raise ValueError("This Harmony multi-cluster script must use Harmony-specific Script 03 outputs.")

    rank = _read_csv_optional(RANK_PATH)
    sig = _read_csv_optional(SIG_PATH)

    rank_top = _top_clusters(rank)
    print("Top clusters selected:")
    print(rank_top[["rank", "cluster", "top_annotation", "dominant_tissue", "immune_pain_hub_score"]].to_string(index=False))

    gene_inputs = _cluster_gene_inputs(rank_top, sig)
    if gene_inputs.empty:
        raise ValueError("No cluster gene inputs were generated.")
    gene_inputs.to_csv(OUT_GENE_INPUTS, index=False)

    context = _evidence_context()
    base_rows = [_annotate_gene(r, context) for _, r in gene_inputs.iterrows()]
    base_df = pd.DataFrame(base_rows)

    # Query DGIdb once for all unique genes, then map back to cluster-specific rows.
    unique_genes = []
    seen = set()
    for g in base_df["Gene"].astype(str).tolist():
        if g and g.upper() not in seen:
            seen.add(g.upper())
            unique_genes.append(g)
    print(f"Cluster-gene rows: {len(base_df)}")
    print(f"Unique genes queried/annotated: {len(unique_genes)}")

    drug_rows_by_gene: dict[str, list[dict]] = {g.upper(): [] for g in unique_genes}
    for chunk in chunked(unique_genes, DGIDB_CHUNK):
        data = query_dgidb(chunk)
        time.sleep(DGIDB_SLEEP_S)
        if not data:
            continue
        nodes = (((data.get("data") or {}).get("genes") or {}).get("nodes") or [])
        for node in nodes:
            gene = str(node.get("name") or "").strip()
            if not gene:
                continue
            for inter in node.get("interactions") or []:
                drug = inter.get("drug") or {}
                drug_name = drug.get("name")
                approved = bool(drug.get("approved", False))
                if REQUIRE_FDA_APPROVED and not approved:
                    continue
                if not drug_name:
                    continue
                drug_rows_by_gene.setdefault(gene.upper(), []).append({
                    "Drug": drug_name,
                    "Approved": approved,
                    "Interaction_Score": inter.get("interactionScore"),
                    "Evidence_Source": "DGIdb",
                })

    long_rows = []
    no_drug_rows = []
    for _, base in base_df.iterrows():
        g = str(base["Gene"]).upper()
        hits = drug_rows_by_gene.get(g, [])
        if hits:
            for hit in hits:
                long_rows.append({**base.to_dict(), **hit})
        else:
            no_drug_rows.append({
                **base.to_dict(),
                "Drug": "",
                "Approved": False,
                "Interaction_Score": np.nan,
                "Evidence_Source": "DGIdb_no_hit_or_offline",
            })

    long_df = pd.DataFrame(long_rows)
    no_df = pd.DataFrame(no_drug_rows)
    pd.concat([long_df, no_df], ignore_index=True).to_csv(OUT_LONG, index=False)
    no_df.to_csv(OUT_NO_DRUGS, index=False)

    # Aggregate to one row per Cluster-Gene.
    if not long_df.empty:
        group_cols = [c for c in base_df.columns if c in long_df.columns]
        master = long_df.groupby(group_cols, as_index=False, dropna=False).agg({
            "Drug": _uniq_sorted,
            "Approved": lambda x: int(np.sum(x)),
            "Evidence_Source": lambda x: ";".join(sorted(set(map(str, x)))),
        }).rename(columns={
            "Drug": "Drugs_Total",
            "Approved": "Num_Approved_Interactions",
        })
        approved_map = (
            long_df[long_df["Approved"]]
            .groupby(["Cluster", "Gene"])["Drug"]
            .apply(_uniq_sorted)
            .to_dict()
        )
        master["Drugs_Approved"] = master.apply(
            lambda r: approved_map.get((r["Cluster"], r["Gene"]), []),
            axis=1,
        )
        master["Num_Drugs_Total"] = master["Drugs_Total"].apply(len)
        master["Num_Drugs_Approved"] = master["Drugs_Approved"].apply(len)
    else:
        master = pd.DataFrame(columns=list(base_df.columns) + [
            "Drugs_Total", "Drugs_Approved", "Num_Drugs_Total", "Num_Drugs_Approved",
            "Num_Approved_Interactions", "Evidence_Source",
        ])

    # Add genes with no drugs.
    hit_pairs = set(zip(master.get("Cluster", pd.Series(dtype=str)).astype(str), master.get("Gene", pd.Series(dtype=str)).astype(str)))
    missing_rows = []
    for _, base in base_df.iterrows():
        pair = (str(base["Cluster"]), str(base["Gene"]))
        if pair not in hit_pairs:
            missing_rows.append({
                **base.to_dict(),
                "Drugs_Total": [],
                "Drugs_Approved": [],
                "Num_Drugs_Total": 0,
                "Num_Drugs_Approved": 0,
                "Num_Approved_Interactions": 0,
                "Evidence_Source": "DGIdb_no_hit_or_offline",
            })
    if missing_rows:
        master = pd.concat([master, pd.DataFrame(missing_rows)], ignore_index=True)

    if not master.empty:
        master = master.sort_values(
            ["Cluster_Rank", "Priority_Tier", "Evidence_Score_0_to_8", "Num_Drugs_Approved", "Num_Drugs_Total"],
            ascending=[True, True, False, False, False],
        )
    master.to_csv(OUT_MASTER, index=False)

    # Shortlist: cluster-specific high evidence and/or druggable genes.
    shortlist = master[
        (master["Evidence_Score_0_to_8"].fillna(0).astype(float) >= 3) |
        (master["Num_Drugs_Total"].fillna(0).astype(float) > 0)
    ].copy()
    if not shortlist.empty:
        shortlist = shortlist.sort_values(
            ["Cluster_Rank", "Priority_Tier", "Evidence_Score_0_to_8", "Num_Drugs_Approved", "Num_Drugs_Total"],
            ascending=[True, True, False, False, False],
        )
    shortlist.to_csv(OUT_SHORTLISTS, index=False)

    # Cluster-level summary.
    cluster_summary_rows = []
    for cl, sub in master.groupby("Cluster"):
        tracks = ";".join(_uniq_sorted(";".join(sub["Therapeutic_Track"].fillna("").astype(str)).split(";")))
        cluster_summary_rows.append({
            "Cluster": cl,
            "Cluster_Rank": int(pd.to_numeric(sub["Cluster_Rank"], errors="coerce").dropna().iloc[0]) if sub["Cluster_Rank"].notna().any() else np.nan,
            "Cluster_Annotation": sub["Cluster_Annotation"].iloc[0],
            "Dominant_Tissue": sub["Dominant_Tissue"].iloc[0],
            "Cluster_Hub_Score": sub["Cluster_Hub_Score"].iloc[0],
            "N_Genes": int(sub["Gene"].nunique()),
            "N_Genes_With_Drugs": int((sub["Num_Drugs_Total"].fillna(0).astype(float) > 0).sum()),
            "N_Genes_With_Approved_Drugs": int((sub["Num_Drugs_Approved"].fillna(0).astype(float) > 0).sum()),
            "Top_Therapeutic_Tracks": tracks,
            "Top_Tier1_Genes": ";".join(sub.loc[sub["Priority_Tier"] == "Tier 1", "Gene"].astype(str).head(20).tolist()),
            "Top_Druggable_Genes": ";".join(sub.loc[sub["Num_Drugs_Total"].fillna(0).astype(float) > 0, "Gene"].astype(str).head(20).tolist()),
        })
    pd.DataFrame(cluster_summary_rows).sort_values("Cluster_Rank").to_csv(OUT_CLUSTER_SUMMARY, index=False)

    _write_cluster_clue_signatures(gene_inputs)

    pd.DataFrame([{
        "Disease": DISEASE,
        "Method": METHOD,
        "Top_N_Clusters": TOP_N_CLUSTERS,
        "Top_N_Genes_Per_Cluster": TOP_N_GENES_PER_CLUSTER,
        "Cluster_Gene_Input_Rows": len(gene_inputs),
        "Unique_Genes": len(unique_genes),
        "Master_Rows": len(master),
        "Long_Rows": len(long_df) + len(no_df),
        "Shortlist_Rows": len(shortlist),
        "Genes_With_DGIdb_Hits": int((master["Num_Drugs_Total"].fillna(0).astype(float) > 0).sum()) if not master.empty else 0,
        "Genes_With_Approved_Drugs": int((master["Num_Drugs_Approved"].fillna(0).astype(float) > 0).sum()) if not master.empty else 0,
        "REQUIRE_FDA_APPROVED": REQUIRE_FDA_APPROVED,
        "Ranking_Input": str(RANK_PATH),
        "Signature_Input": str(SIG_PATH),
        "LR_Input": str(LR_PATH),
        "PGE2_Input": str(PGE2_PATH),
        "Pseudobulk_Top_Input": str(PSEUDOBULK_TOP),
        "Pseudobulk_Neuroimmune_Input": str(PSEUDOBULK_NI),
        "Specificity_Input": str(SPECIFICITY_PATH),
        "Master_Output": str(OUT_MASTER),
        "Cluster_Summary_Output": str(OUT_CLUSTER_SUMMARY),
        "Shortlist_Output": str(OUT_SHORTLISTS),
    }]).to_csv(OUT_RUN_SUMMARY, index=False)

    print("Saved:")
    print(f"  {OUT_MASTER}")
    print(f"  {OUT_LONG}")
    print(f"  {OUT_CLUSTER_SUMMARY}")
    print(f"  {OUT_SHORTLISTS}")
    print(f"  {OUT_GENE_INPUTS}")
    print(f"  {OUT_RUN_SUMMARY}")
    print("--- DONE ---")


if __name__ == "__main__":
    main()
