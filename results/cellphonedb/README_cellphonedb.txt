CELLPhoneDB FOLLOW-UP: ENDOMETRIOSIS DISCOVERY DATASET
Analysis date: 2026-11-08

Purpose
Run an established cell-communication inference method in addition to the
project's earlier custom pathway scores. Prioritize candidate interactions
toward the inherited broad T-lymphocyte annotation, not an inferred CD8-only
or exhausted T-cell population. Full all-cell-type interaction outputs are kept.

Data and units
Source: data/processed/endo_preprocessed.h5ad, layers/raw, read-only.
104,248 cells, 26,272 genes, 14 donor identifiers (Tan discovery reference).
Cell types are original source annotations. Refined Harmony and Scanorama
clusters are not treated as independent datasets.
Analysis partitions: donor PID x tissue category sample_type_rename.
A partition is not assumed to be an individual physical section, and repeated
tissues from one donor are not independent patients.
Cell types require at least 20 cells in a partition. Partitions must contain at
least 20 T-lymphocytes and one other qualifying cell type.
29 partitions from 13 donors qualify, retaining 96,956 cells.
E11__EcO is excluded for insufficient T-cell coverage.

Input processing
All stored raw entries checked for finite, nonnegative integer values.
Normalize each cell by its full measured gene-count total, scale to 10,000,
and apply natural log(1+x); preserve zeros. Only then restrict to 1,248
measured genes represented in the CellPhoneDB gene catalog.
No imputation, z-scaling, batch-corrected gene expression, or cell subsampling.
The full source count matrix and earlier result files are not modified.
The input audit, gene lists, cell metadata, exclusions, and sample sizes are
saved in input_audit.json and inputs/.

CellPhoneDB settings
Software: CellPhoneDB 5.0.1; database release v5.0.0.
Database archive and SHA256 retained; environment-lock.txt records packages.
Official database: https://github.com/ventolab/cellphonedb-data/tree/v5.0.0
Method: cpdb_statistical_analysis_method.call, score_interactions=True.
1000 label permutations within each donor/tissue partition.
10% expression threshold; fixed seed 20261108; one thread per partition.
No provided microenvironments, differential-expression list, or TF activities.
No cell-type adjacency is assumed beyond belonging to the same donor/tissue.
Fresh outputs are stored under runs/<donor>__<tissue>/.
Only partitions with completed.json count as successfully completed analyses.

Interpretation
CellPhoneDB p-values assess cell-type specificity under label permutation;
they are not patient-level disease p-values or interaction probabilities.
Scores are relative expression-based ranks, not molecular signaling strength.
Scores from partitions with different cell-type composition need caution;
do not interpret absolute cross-partition differences as biological effects.
Expression eligibility, nominal p-values, and scores are different outputs.
For any summary, preserve donor identity and tissue category. Do not pool
cells or repeated tissues to claim an independent patient sample size.
PGE2 is represented in database v5 by PTGES, PTGES2, or PTGES3 enzyme proxies.
These are distinct from the earlier custom PTGS2/PTGES/PLA2G4A composite.
Neither calculation measures PGE2 concentration, receptor activation, or
functional T-cell suppression. Absence under the threshold is not proof of
biological absence; low capture, rare populations, and annotation resolution
are relevant limitations. No causal conclusion or new disease-control test
is claimed. COMET protein/spatial assessment remains a separate evidence layer.

Reproduction (PowerShell from project root)
& '.venv-cellphonedb/Scripts/python.exe' -u '08_endo_cellphonedb_donor_tissue.py' prepare
& '.venv-cellphonedb/Scripts/python.exe' -u '08_endo_cellphonedb_donor_tissue.py' run
& '.venv-cellphonedb/Scripts/python.exe' -u '09_endo_cellphonedb_summarize.py'

Summary methods
The summary retains native CellPhoneDB permutation p-values, expression-based
interaction scores, and the underlying detection percentages separately.
For multiple-testing adjustment, convert native k/1000 to (k+1)/1001, then
apply Benjamini-Hochberg within each donor/tissue partition across all returned
non-T sender to T-receiver comparisons. This includes p=1 filtered rows.
This conservative add-one adjustment avoids reporting literal zero p-values.
With 1000 permutations the adjusted minimum is 1/1001; this finite resolution
can limit detection after correcting thousands of comparisons. A lack of
adjusted support does not establish absence of a biological interaction.
The adjusted result is an exploratory within-partition specificity assessment,
not a patient-level hypothesis test. Native nominal results remain available.
Tissue-specific recurrence counts use unique donors. The separate all-tissue
ranking counts a donor at most once per interaction; it uses support in ANY
sampled tissue and therefore favors donors with more tissue categories.
Focus summaries show CXCL12-CXCR4, CD274-PDCD1, and six separate PGE2 enzyme
proxy/receptor combinations. The six PGE2 rows are not independent replications.
The overview shows fibroblast 1 and myeloid 3 as preselected illustrative
sender groups; all eligible non-T senders remain in the downloadable tables.

Compatibility note
The first scoring attempt failed with scikit-learn 1.9.1 because CellPhoneDB's
internal protein table includes duplicated gene names (NRXN1). Its independent
gene-symbol input had no duplicates. scikit-learn 1.4.2 and umap-learn 0.5.7
were selected in the isolated environment; no CellPhoneDB algorithm or
database entries were modified. Failed attempts are retained only in logs.

Official method documentation
https://cellphonedb.readthedocs.io/en/stable/RESULTS-DOCUMENTATION.html
