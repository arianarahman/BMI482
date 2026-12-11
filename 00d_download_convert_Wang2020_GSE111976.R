library(Matrix)
library(anndata)  # install with: install.packages("anndata")

WANG_DIR   <- "data/wang2020/"
OUTPUT_DIR <- "data/processed/"

dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)
H5AD_FILE <- file.path(OUTPUT_DIR, "Wang2020_normal_eutopic_preprocessed.h5ad")

find_file <- function(pattern, wang_dir) {
  hits <- list.files(wang_dir, pattern = pattern, full.names = TRUE, recursive = TRUE)
  if (length(hits) > 0) return(hits[1])
  stop("Cannot find: ", pattern)
}

LOCAL_RDS    <- find_file("\\.rds$", WANG_DIR)
SUMMARY_META <- find_file("summary_10x_day_donor", WANG_DIR)

# ── 1. Load data ──────────────────────────────────────────────
message("Loading sparse matrix...")
counts <- readRDS(LOCAL_RDS)

message("Loading metadata...")
meta <- read.csv(SUMMARY_META)
rownames(meta) <- meta$cell_name

# ── 2. Match cells ────────────────────────────────────────────
cells_in_both  <- intersect(colnames(counts), rownames(meta))
counts_matched <- counts[, cells_in_both]
meta_matched   <- meta[cells_in_both, ]

message("Matched cells: ", length(cells_in_both))

# ── 3. Normalise (log1p of CPM) ───────────────────────────────
message("Normalising...")
col_sums       <- Matrix::colSums(counts_matched)
counts_norm    <- Matrix::t(Matrix::t(counts_matched) / col_sums) * 10000
counts_log     <- log1p(counts_norm)

# ── 4. Add metadata columns ───────────────────────────────────
meta_matched$disease_status <- "control"
meta_matched$source_dataset <- "Wang2020_GSE111976"

# ── 5. Build obs dataframe ────────────────────────────────────
obs_df <- data.frame(
  cell_name      = meta_matched$cell_name,
  donor_id       = as.character(meta_matched$donor),
  cycle_day      = as.integer(meta_matched$day),
  cell_type_wang = as.character(meta_matched$cell_type),
  disease_status = "control",
  source_dataset = "Wang2020_GSE111976",
  row.names      = meta_matched$cell_name,
  stringsAsFactors = FALSE
)

# ── 6. Build var dataframe ────────────────────────────────────
var_df <- data.frame(
  gene_name = rownames(counts_matched),
  row.names = rownames(counts_matched),
  stringsAsFactors = FALSE
)

# ── 7. Create AnnData object ──────────────────────────────────
# anndata expects cells x genes (transpose the matrix)
message("Creating AnnData object...")
adata <- AnnData(
  X    = t(counts_log),       # cells x genes, normalised
  obs  = obs_df,
  var  = var_df,
  layers = list(
    counts = t(counts_matched) # raw counts layer
  )
)

# ── 8. Write h5ad ─────────────────────────────────────────────
message("Writing h5ad to: ", H5AD_FILE)
adata$write_h5ad(H5AD_FILE)

message("DONE")
message("Cells: ", nrow(adata))
message("Genes: ", ncol(adata))
message("h5ad:  ", H5AD_FILE)
message("")
message("Add to DATASETS in v4 pipeline:")
message("  'Wang_Normal': Path(r'", gsub("\\\\", "/", H5AD_FILE), "')")