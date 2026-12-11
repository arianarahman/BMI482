# BMI482: A Fibroblast, Myeloid and Perivascular Neuroimmune Niche in Endometriosis

Code and summary results for **Ariana Rahman's BMI 482 Capstone I project** (Arizona State University, Fall 2026). Mentor: Dr. Tauhid Islam, Department of Radiation Oncology, Stanford University.

The project builds and audits a reproducible single-cell RNA-seq workflow. It asks whether fibroblast, myeloid and perivascular cells in endometriosis share a neuroimmune-associated program, and how well that result holds up under donor-aware statistics, two integration methods, an established communication method and screening in public reference datasets.

> Results are computational hypotheses. Expression-based communication scores do not measure signaling, cell contact or pain, and the public resources overlap, so cross-dataset results are reported as screening, not independent replication.

## Data (not included)

Raw and processed expression files are too large for GitHub and are publicly available:

| Resource | Source | Role |
|---|---|---|
| Tan et al. 2022, *Nat Cell Biol* | [GEO GSE179640](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE179640) | Discovery (104,248 cells after QC, 14 donors) |
| Fonseca et al. 2023, *Nat Genet* | [GEO GSE213216](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE213216) | External endometriosis screening |
| Marečková et al. 2024, *Nat Genet* (HECA) | [Reproductive Cell Atlas](https://www.reproductivecellatlas.org/endometrium_reference.html) | Contextual reference (source studies overlap) |
| Wang et al. 2020, *Nat Med* | [GEO GSE111976](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE111976) | Normal endometrium reference |

Place inputs under `data/raw/` and processed files under `data/processed/`. The `data/` folder is ignored by git.

## Scripts and report sections

Run the scripts from the repository root, in numeric order.

| Stage | Script(s) | Report section |
|---|---|---|
| Data import | `00_prepare_GSE213216_to_h5ad.py`, `00_prepare_HECA_to_h5ad.py`, `00b_make_HECA_case_control_metadata_template.py`, `00d_download_convert_Wang2020_GSE111976.R` | 2.1 Data sources and provenance |
| QC and preprocessing | `00_endo_preprocessing.py` | 2.2, 3.1 |
| Baseline PCA | `01_endo_pca_pipeline.py` | 2.3 |
| Integration + GenoRefine | `02_endo_scanorama_genorefine_pipeline.py`, `02_endo_genorefine_pipeline_harmony.py`, `02_a_endo_export_harmony_genorefine_outputs.py` | 2.3 |
| Embedding benchmark | `02_endo_embedding_benchmark_pipeline_v2.py` | 2.3, 3.2 (Table 2, Figure 2) |
| Hub scoring | `03_endo_resistance_selection_scanorama.py`, `03_endo_resistance_selection_harmony_STRICT.py` | 2.4, 3.3 |
| Donor-level pseudobulk tests | `04_endo_celltype_pseudobulk_de_no_labels_fixed_donor_relaxed.py` | 2.5, 3.4 |
| Exploratory drug-target query | `05_endo_multicluster_drug_query_pipeline*.py` | Not used for report conclusions |
| Hub specificity and T-cell analyses | `06_*.py`, `06A_endo_tcell_exclusion_cytotoxic_deficit_analysis.py` | 2.4 (supporting) |
| Custom communication scores | `07_endo_communication_analysis_top5_*.py` | 2.6, 3.5 |
| Branch benchmarks | `08_endo_benchmark_pipeline_*.py` | 2.8 |
| CellPhoneDB by donor and tissue | `08_endo_cellphonedb_donor_tissue.py`, `09_endo_cellphonedb_summarize.py` | 2.6, 3.5 (Table 3, Figure 3) |
| Ecosystem figure | `09_endo_neuroimmune_ecosystem_figure_fixed_no_tabulate.py` | 3.3 |
| Cross-dataset signatures | `10_endo_crosscohort_validation_pipeline_v5.py` | 2.7, 3.7 (Figure 5) |
| External cluster annotation | `11_endo_external_top_cluster_annotation.py` | 2.7, 3.7 |

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_pipeline.sh
```

CellPhoneDB was run in a separate environment. The pinned versions are in `env/cellphonedb-environment-lock.txt` (CellPhoneDB 5.0.1, database v5.0.0, scikit-learn 1.4.2):

```bash
python 08_endo_cellphonedb_donor_tissue.py prepare
python 08_endo_cellphonedb_donor_tissue.py run
python 09_endo_cellphonedb_summarize.py
```

Fixed settings: 2,000 highly variable genes, 30 dimensions, 15 neighbors, Leiden resolution 0.5 and seed 42. Signature tests use 10,000 expression-matched permutations in 20 bins. CellPhoneDB uses 1,000 permutations and a 10% expression threshold.

## Included results

Small summary tables and figures that support the report are in `results/` and `figures/`:

- `results/benchmark/`: embedding metrics and QC summary
- `results/hubs/`: hub rankings for both branches
- `results/pseudobulk/`: summary of 35 donor-level comparisons (original run; see Known issues for the raw-count rerun)
- `results/cellphonedb/`: README, input audit, quality checks and focus summaries
- `results/crosscohort/`: signature screening and external cluster annotation
- `results/provenance/`: dataset metadata audit and raw-count audit

## Known issues (documented in the report, section 3.8)

1. In the processed discovery file, the layer named `counts` holds transformed values. Integer counts are in the `raw` layer, and newer analyses use `raw`. Stage 04 (pseudobulk) originally read `counts`. A rerun from the verified `raw` layer confirmed the primary result: no gene passes the strict screen (adjusted p < 0.05, |log2FC| ≥ 0.5) in any of the 35 comparisons. Under the exploratory relaxed screen (adjusted p < 0.10, |log2FC| ≥ 0.25), 34 comparisons still have no genes, but perivascular/endothelial EcP vs EuE has 1,703 genes. `results/pseudobulk/04_endo_pseudobulk_summary.csv` holds the original run, which shows zero relaxed genes. Other scripts that read `counts` still need to be checked.
2. The cluster counts in the benchmark (27 Scanorama, 23 Harmony) differ from those in the downstream hub tables (25, 30). Compare hubs by annotation and markers, not by cluster number.
3. The HECA import overlaps with the other resources. Donor mapping is pending.

These are planned BMI 483 tasks.
