#!/usr/bin/env python
# 00b_make_HECA_case_control_metadata_template.py
#
# Purpose:
#   Create a HECA sample-level metadata template from:
#     ./data/processed/HECA_external_validation_preprocessed.h5ad
#
# Output:
#   ./data/processed/HECA_sample_metadata_case_control_TEMPLATE.csv
#
# You then manually review/fill the "status" column:
#   endometriosis
#   control
#   unknown
#
# Save a completed copy as:
#   ./data/processed/HECA_sample_metadata_case_control.csv
#
# Then rerun:
#   python .\10_endo_crosscohort_validation_pipeline_HECA_aware.py
# or a later HECA-aware script that reads this metadata file.

from __future__ import annotations

from pathlib import Path
import pandas as pd
import scanpy as sc

DATA_PATH = Path("./data/processed/HECA_preprocessed.h5ad")
OUT_TEMPLATE = Path("./data/processed/HECA_sample_metadata_case_control_TEMPLATE.csv")
OUT_COLUMNS = Path("./data/processed/HECA_obs_columns_preview.csv")

# Optional simple rule-based guesses.
# These are only guesses. You must review before using in the paper.
ENDO_HINTS = ["Endo", "ENDOX", "FENOX", "endometriosis"]
CONTROL_HINTS = ["control", "normal", "healthy", "Garcia", "Wang", "Sanger", "Subfertility", "Huang", "Lai"]


def guess_status(text: str) -> str:
    s = str(text)
    if any(h.lower() in s.lower() for h in ENDO_HINTS):
        return "endometriosis"
    if any(h.lower() in s.lower() for h in CONTROL_HINTS):
        return "control"
    return "unknown"


def main() -> None:
    print("--- Create HECA case/control metadata template ---")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing HECA h5ad: {DATA_PATH}")

    adata = sc.read_h5ad(DATA_PATH)
    obs = adata.obs.copy()

    # Save obs column preview so you can inspect what metadata is available.
    preview_rows = []
    for col in obs.columns:
        vals = obs[col].astype(str)
        vc = vals.value_counts().head(20)
        preview_rows.append({
            "obs_column": col,
            "n_unique": vals.nunique(),
            "top_values": " | ".join([f"{idx}: {cnt}" for idx, cnt in vc.items()])
        })
    pd.DataFrame(preview_rows).to_csv(OUT_COLUMNS, index=False)
    print(f"Saved obs column preview: {OUT_COLUMNS}")

    # Build sample-level table.
    candidate_cols = [c for c in ["sample_id", "batch_sample_id", "uuid_folder", "heca_file_prefix", "source_dataset", "sample_prefix"] if c in obs.columns]
    if not candidate_cols:
        raise ValueError("No sample-level columns found. Expected sample_id, batch_sample_id, uuid_folder, or heca_file_prefix.")

    # Use sample_id if available, otherwise first candidate.
    sample_col = "sample_id" if "sample_id" in obs.columns else candidate_cols[0]

    rows = []
    grouped = obs.groupby(sample_col, observed=True)
    for sample_id, d in grouped:
        row = {
            "sample_id": str(sample_id),
            "status": guess_status(str(sample_id)),
            "reviewed_status": "",
            "n_cells": int(d.shape[0]),
            "notes": "",
        }

        for c in candidate_cols:
            vals = d[c].astype(str).value_counts().head(5)
            row[c] = " | ".join([f"{idx} ({cnt})" for idx, cnt in vals.items()])

        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["status", "sample_id"])
    df.to_csv(OUT_TEMPLATE, index=False)

    print(f"Saved template: {OUT_TEMPLATE}")
    print()
    print("Next steps:")
    print("1. Open HECA_sample_metadata_case_control_TEMPLATE.csv in Excel.")
    print("2. Review the guessed 'status' column.")
    print("3. Put the final label in 'status' or 'reviewed_status': endometriosis, control, or unknown.")
    print("4. Save as HECA_sample_metadata_case_control.csv in the same folder.")
    print("--- DONE ---")


if __name__ == "__main__":
    main()
