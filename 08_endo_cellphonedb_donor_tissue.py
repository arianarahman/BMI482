"""Sample-aware CellPhoneDB follow-up; original expression files remain read-only.

Run with the isolated .venv-cellphonedb Python.
prepare: audit raw counts and normalize by the full measured library before
restricting to database genes. run: CPDB separately per donor and tissue category.
This is exploratory interaction inference, not a disease contrast or functional test.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import time
import zipfile

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(key, '1')

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/endo/cellphonedb_v5_2026-11-08'
SOURCE = ROOT / 'data/processed/endo_preprocessed.h5ad'
DB = OUT / 'database/cellphonedb_v5.0.0.zip'
MIN_CELLS = 20
THRESHOLD = 0.1
ITERATIONS = 1000
SEED = 20261108


def read_column(group, key):
    obj = group[key]
    if isinstance(obj, h5py.Dataset):
        arr = obj[:]
    else:
        codes = obj['codes'][:]
        if (codes < 0).any():
            raise ValueError(f'Missing category in {key}')
        arr = obj['categories'][:][codes]
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in arr])


def prepare():
    (OUT / 'inputs').mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DB) as z:
        dbgenes = pd.read_csv(z.open('gene_table.csv'))
    permitted = set(dbgenes.hgnc_symbol.dropna()) | set(dbgenes.gene_name.dropna())
    with h5py.File(SOURCE, 'r') as f:
        genes = read_column(f['var'], f['var'].attrs['_index'])
        assert len(genes) == len(set(genes)), 'Duplicate input symbols require explicit resolution'
        idx = np.flatnonzero(np.isin(genes, list(permitted)))
        obs = pd.DataFrame({
            'original_cell_id': read_column(f['obs'], f['obs'].attrs['_index']),
            'donor': read_column(f['obs'], 'PID'),
            'tissue': read_column(f['obs'], 'sample_type_rename'),
            'source_celltype': read_column(f['obs'], 'celltype'),
        })
        obs['Cell'] = [f'c{i:06d}' for i in range(len(obs))]
        obs['cell_type'] = obs.source_celltype.map(lambda x: re.sub(r'[^A-Za-z0-9_]', '_', x))
        assert obs[['source_celltype', 'cell_type']].drop_duplicates().cell_type.is_unique
        obs['stratum'] = obs.donor + '__' + obs.tissue
        raw = f['layers/raw']
        assert raw.attrs['encoding-type'] == 'csr_matrix'
        ptr = raw['indptr'][:]
        blocks, libsize = [], []
        audit = {'noninteger_entries': 0, 'negative_entries': 0, 'nonfinite_entries': 0}
        for a in range(0, len(obs), 5000):
            b = min(a + 5000, len(obs))
            lo, hi = int(ptr[a]), int(ptr[b])
            vals = raw['data'][lo:hi]
            cols = raw['indices'][lo:hi]
            audit['noninteger_entries'] += int(np.count_nonzero(vals != np.floor(vals)))
            audit['negative_entries'] += int(np.count_nonzero(vals < 0))
            audit['nonfinite_entries'] += int(np.count_nonzero(~np.isfinite(vals)))
            x = sparse.csr_matrix((vals, cols, ptr[a:b+1] - lo), shape=(b-a, len(genes)))
            totals = np.asarray(x.sum(axis=1)).ravel()
            assert (totals > 0).all()
            libsize.extend(totals.tolist())
            x = x[:, idx].astype(np.float32)
            x = sparse.diags(10000.0 / totals).dot(x).tocsr()
            x.data = np.log1p(x.data)
            x.eliminate_zeros()
            blocks.append(x)
            print(f'Audited and normalized {b}/{len(obs)} cells', flush=True)
        assert not any(audit.values()), audit
    matrix = sparse.vstack(blocks, format='csr')
    assert np.isfinite(matrix.data).all() and (matrix.data >= 0).all()
    obs['full_library_counts'] = libsize
    obs.to_csv(OUT / 'inputs/cell_metadata.csv', index=False)
    sizes = obs.groupby(['stratum', 'donor', 'tissue', 'cell_type', 'source_celltype'], observed=True).size().rename('n_cells').reset_index()
    sizes['eligible_celltype'] = sizes.n_cells >= MIN_CELLS
    sizes.to_csv(OUT / 'inputs/celltype_sample_sizes.csv', index=False)
    pd.DataFrame({'gene': genes[idx]}).to_csv(OUT / 'inputs/included_database_genes.csv', index=False)
    pd.DataFrame({'gene': sorted(permitted - set(genes))}).to_csv(OUT / 'inputs/database_symbols_absent.csv', index=False)
    detection, strata = [], []
    marker_genes = ['CXCL12','CXCR4','CD274','PDCD1','PTGS2','PTGES','PTGES2','PTGES3','PLA2G4A','PTGER2','PTGER4']
    for name, group in obs.groupby('stratum', sort=True):
        eligible_types = sizes.loc[sizes.stratum.eq(name) & sizes.eligible_celltype, 'cell_type'].tolist()
        n_t = int(group.cell_type.eq('T_lymphocytes').sum())
        use = group.index[group.cell_type.isin(eligible_types)].to_numpy()
        eligible = n_t >= MIN_CELLS and len(eligible_types) >= 2
        strata.append(dict(stratum=name, donor=group.donor.iloc[0], tissue=group.tissue.iloc[0],
                           n_total=len(group), n_T_cells=n_t, n_used=len(use), n_celltypes=len(eligible_types),
                           eligible=eligible, exclusion_reason='' if eligible else 'fewer than 20 T cells or fewer than 2 eligible cell types'))
        if not eligible:
            continue
        subobs = obs.loc[use].set_index('Cell')
        sub = ad.AnnData(matrix[use], obs=subobs, var=pd.DataFrame(index=genes[idx]))
        sub.write_h5ad(OUT / f'inputs/{name}.h5ad', compression='gzip')
        subobs[['cell_type']].reset_index().to_csv(OUT / f'inputs/{name}_meta.tsv', sep='\t', index=False)
        for ct in eligible_types:
            mask = sub.obs.cell_type.eq(ct).to_numpy()
            for gene in marker_genes:
                if gene not in sub.var_names:
                    continue
                v = sub.X[mask, sub.var_names.get_loc(gene)]
                detection.append(dict(stratum=name, donor=group.donor.iloc[0], tissue=group.tissue.iloc[0],
                                      cell_type=ct, gene=gene, n_cells=int(mask.sum()),
                                      detected_pct=float(100 * v.getnnz() / mask.sum()), mean_lognorm=float(v.mean())))
        print(f'Prepared {name}: {len(use)} cells, {len(eligible_types)} cell types, {n_t} T cells', flush=True)
    strata = pd.DataFrame(strata)
    strata.to_csv(OUT / 'inputs/strata_manifest.csv', index=False)
    pd.DataFrame(detection).to_csv(OUT / 'inputs/focus_gene_detection_by_sample.csv', index=False)
    audit.update(source=str(SOURCE), source_bytes=SOURCE.stat().st_size,
                 source_mtime_ns=SOURCE.stat().st_mtime_ns, layer='layers/raw',
                 n_cells=len(obs), n_genes_full=len(genes), n_genes_cpdb=len(idx),
                 n_donors=int(obs.donor.nunique()), eligible_strata=int(strata.eligible.sum()),
                 eligible_cells=int(strata.loc[strata.eligible, 'n_used'].sum()),
                 normalization='ln(1 + raw_gene_count / full_measured_library_count * 10000); zeros preserved',
                 partition='PID x sample_type_rename; original annotations; >=20 cells per cell type',
                 database_url='https://raw.githubusercontent.com/ventolab/cellphonedb-data/v5.0.0/cellphonedb.zip',
                 database_sha256=hashlib.sha256(DB.read_bytes()).hexdigest(),
                 versions={p:importlib.metadata.version(p) for p in ['cellphonedb','anndata','numpy','pandas','scipy','scanpy']})
    (OUT / 'input_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2), flush=True)


def run(only=None):
    from cellphonedb.src.core.methods import cpdb_statistical_analysis_method
    manifest = pd.read_csv(OUT / 'inputs/strata_manifest.csv')
    for row in manifest[manifest.eligible].itertuples():
        if only and row.stratum not in only:
            continue
        target = OUT / 'runs' / row.stratum
        done = target / 'completed.json'
        if done.exists():
            print(f'Already complete: {row.stratum}', flush=True)
            continue
        target.mkdir(parents=True, exist_ok=True)
        start = time.time()
        print(f'START {row.stratum}', flush=True)
        result = cpdb_statistical_analysis_method.call(
            cpdb_file_path=str(DB),
            meta_file_path=str(OUT / f'inputs/{row.stratum}_meta.tsv'),
            counts_file_path=str(OUT / f'inputs/{row.stratum}.h5ad'),
            counts_data='hgnc_symbol', output_path=str(target),
            iterations=ITERATIONS, threshold=THRESHOLD, threads=1,
            debug_seed=SEED, result_precision=6, pvalue=0.05,
            score_interactions=True, output_suffix='cpdb_v5',
        )
        assert {'pvalues', 'means', 'interaction_scores'}.issubset(result), result.keys()
        done.write_text(json.dumps(dict(stratum=row.stratum, iterations=ITERATIONS, threshold=THRESHOLD,
                                       seed=SEED, elapsed_seconds=time.time()-start,
                                       result_keys=list(result)), indent=2), encoding='utf-8')
        print(f'DONE {row.stratum} in {time.time()-start:.1f}s', flush=True)
        del result


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare','run'])
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    else:
        run(args.only)
