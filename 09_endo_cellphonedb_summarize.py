"""Summarize completed CellPhoneDB donor/tissue runs without pooling patients."""
from pathlib import Path
import json
import sys
import html
import importlib.metadata

import anndata as ad
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results/endo/cellphonedb_v5_2026-11-08'
N_PERM = 1000
FOCUS = [('CXCL12_CXCR4', 'CXCL12', 'CXCR4'), ('CD274_PDCD1', 'CD274', 'PDCD1')]
FOCUS += [(f'ProstaglandinE2_by{g}_{r}', g, r)
          for g in ['PTGES','PTGES2','PTGES3'] for r in ['PTGER2','PTGER4']]


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1,len(p)+1))[::-1])[::-1]
    result = np.empty_like(q)
    result[order] = np.minimum(q, 1)
    return result


def main():
    summary = OUT/'summary'
    summary.mkdir(exist_ok=True)
    manifest = pd.read_csv(OUT/'inputs/strata_manifest.csv')
    eligible = manifest[manifest.eligible].copy()
    completed = [s for s in eligible.stratum if (OUT/'runs'/s/'completed.json').exists()]
    assert set(completed) == set(eligible.stratum), f'Incomplete: {set(eligible.stratum)-set(completed)}'
    allrows, focusrows, detections = [], [], []
    for row in eligible.itertuples():
        folder = OUT/'runs'/row.stratum
        frames = {k:pd.read_csv(folder/f'statistical_analysis_{k}_cpdb_v5.txt',sep='\t').set_index('id_cp_interaction')
                  for k in ['pvalues','means','interaction_scores']}
        p, m, s = (frames[k] for k in ['pvalues','means','interaction_scores'])
        assert p.index.is_unique and p.index.equals(m.index) and p.index.equals(s.index)
        paircols = [c for c in p.columns if c.endswith('|T_lymphocytes') and not c.startswith('T_lymphocytes|')]
        meta = ['interacting_pair','gene_a','gene_b','directionality','classification']
        rec = []
        for col in paircols:
            d = p[meta].copy()
            d['sender'] = col.split('|')[0]
            d['cpdb_p'] = p[col]
            d['interaction_mean'] = m[col]
            d['interaction_score'] = s[col]
            rec.append(d.reset_index())
        long = pd.concat(rec,ignore_index=True)
        assert np.isfinite(long.cpdb_p).all() and long.cpdb_p.between(0,1).all()
        # Native p=0 means 0/1000 permutations; add-one adjustment avoids literal zero.
        long['permutation_p_add_one'] = (np.rint(long.cpdb_p*N_PERM)+1)/(N_PERM+1)
        long['q_bh_T_receiver_family'] = bh(long.permutation_p_add_one)
        long['nominal_p_lt_0_05'] = long.cpdb_p < .05
        long['q_lt_0_05'] = long.q_bh_T_receiver_family < .05
        long['stratum'],long['donor'],long['tissue'] = row.stratum,row.donor,row.tissue
        allrows.append(long)
        # Zero detection is unchanged by library normalization and ln(1+x).
        a = ad.read_h5ad(OUT/f'inputs/{row.stratum}.h5ad')
        gset = sorted({g for _,ga,gb in FOCUS for g in [ga,gb]})
        pct = {}
        for ct in sorted(a.obs.cell_type.unique()):
            mask = a.obs.cell_type.eq(ct).to_numpy()
            for gene in gset:
                value = float(a.X[mask,a.var_names.get_loc(gene)].getnnz()/mask.sum()) if gene in a.var_names else 0.
                pct[(ct,gene)] = value
                detections.append(dict(stratum=row.stratum,donor=row.donor,tissue=row.tissue,cell_type=ct,
                                       gene=gene,n_cells=int(mask.sum()),detected_pct=100*value))
        for sender in sorted(long.sender.unique()):
            for pair,ga,gb in FOCUS:
                hit = long[long.sender.eq(sender) & long.interacting_pair.eq(pair)]
                assert len(hit) <= 1
                record = hit.iloc[0].to_dict() if len(hit) else dict(interacting_pair=pair, sender=sender,
                    cpdb_p=np.nan,interaction_mean=np.nan,interaction_score=np.nan,
                    permutation_p_add_one=np.nan,q_bh_T_receiver_family=np.nan,
                    nominal_p_lt_0_05=False,q_lt_0_05=False,stratum=row.stratum,donor=row.donor,tissue=row.tissue)
                record['ligand_gene_or_proxy'] = ga
                record['receptor_gene'] = gb
                record['ligand_detected_pct'] = 100*pct[(sender,ga)]
                record['receptor_detected_pct'] = 100*pct[('T_lymphocytes',gb)]
                record['passes_expression_threshold'] = pct[(sender,ga)] > .1 and pct[('T_lymphocytes',gb)] > .1
                record['returned_by_cpdb'] = bool(len(hit))
                record['status'] = ('FDR-supported' if record['q_lt_0_05'] else
                                    'nominal only' if record['nominal_p_lt_0_05'] else
                                    'eligible, not enriched' if record['passes_expression_threshold'] else
                                    'below expression threshold')
                assert not record['nominal_p_lt_0_05'] or record['passes_expression_threshold'], record
                focusrows.append(record)
        print(f'Summarized {row.stratum}: {len(long)} T-receiver comparisons',flush=True)
    allresults = pd.concat(allrows,ignore_index=True)
    focus = pd.DataFrame(focusrows)
    allresults.to_csv(summary/'all_T_receiver_interactions.tsv.gz',sep='\t',index=False,compression='gzip')
    focus.to_csv(summary/'focus_interactions_by_donor_tissue.csv',index=False)
    pd.DataFrame(detections).to_csv(summary/'focus_gene_detection_by_donor_tissue.csv',index=False)
    # Keep tissue categories separate; one row per donor/tissue/sender/interaction.
    counts = focus.groupby(['tissue','sender','interacting_pair']).agg(
        n_evaluable_donors=('donor','nunique'), n_expression_eligible=('passes_expression_threshold','sum'),
        n_nominal_support=('nominal_p_lt_0_05','sum'), n_FDR_support=('q_lt_0_05','sum'),
        median_interaction_score=('interaction_score','median'),
        median_ligand_detection_pct=('ligand_detected_pct','median'),
        median_receptor_detection_pct=('receptor_detected_pct','median')).reset_index()
    counts.to_csv(summary/'focus_summary_by_tissue.csv',index=False)
    # Dataset-wide ranking: a donor contributes at most once, including repeated tissues.
    donor = allresults.groupby(['sender','interacting_pair','classification','donor'],dropna=False).agg(
        nominal_in_any_tissue=('nominal_p_lt_0_05','max'),FDR_in_any_tissue=('q_lt_0_05','max')).reset_index()
    rank = donor.groupby(['sender','interacting_pair','classification'],dropna=False).agg(
        n_donors_with_returned_interaction=('donor','nunique'),
        n_donors_nominal_in_any_tissue=('nominal_in_any_tissue','sum'),
        n_donors_FDR_in_any_tissue=('FDR_in_any_tissue','sum')).reset_index()
    rank = rank.sort_values(['n_donors_FDR_in_any_tissue','n_donors_nominal_in_any_tissue'],ascending=False)
    rank.to_csv(summary/'T_receiver_candidates_donor_recurrence.csv',index=False)
    # Restrict the overview to preselected sender groups without combining donor tissues.
    combos = [('fibroblast_1', p) for p,_,_ in FOCUS] + [('myeloid_3',p) for p,_,_ in FOCUS]
    col_order = eligible.sort_values(['tissue','donor']).stratum.tolist()
    status_codes = {'below expression threshold':0,'eligible, not enriched':1,'nominal only':2,'FDR-supported':3}
    grid = np.full((len(combos),len(col_order)),np.nan)
    for i,(sender,pair) in enumerate(combos):
        for j,st in enumerate(col_order):
            hit = focus[focus.sender.eq(sender)&focus.interacting_pair.eq(pair)&focus.stratum.eq(st)]
            if len(hit): grid[i,j] = status_codes[hit.status.iloc[0]]
    labels = []
    for sender,pair in combos:
        label = pair.replace('ProstaglandinE2_by','PGE2 proxy: ').replace('_PTGER2',' -> EP2').replace('_PTGER4',' -> EP4')
        label = label.replace('CXCL12_CXCR4','CXCL12 -> CXCR4').replace('CD274_PDCD1','PD-L1 -> PD-1')
        labels.append(sender.replace('_',' ')+' | '+label)
    palette = ['#e5e7eb','#c7e5f2','#f1b95b','#167c75']
    cmap=ListedColormap(palette);cmap.set_bad('#ffffff')
    fig,ax=plt.subplots(figsize=(16,8.4))
    ax.imshow(grid,aspect='auto',cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4))
    ax.set_yticks(range(len(labels)),labels,fontsize=9)
    ax.set_xticks(range(len(col_order)),[v.replace('__',' / ') for v in col_order],rotation=70,ha='right',fontsize=8)
    ax.set_xticks(np.arange(-.5,len(col_order),1),minor=True);ax.set_yticks(np.arange(-.5,len(labels),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',bottom=False,left=False)
    ax.axhline(7.5,color='#334155',linewidth=2)
    ax.set_title('Candidate signaling toward broad T-lymphocytes\nCellPhoneDB v5: separate donor and tissue analyses',loc='left',fontsize=15,pad=16)
    legend=[Patch(facecolor=palette[v],label=k) for k,v in status_codes.items()]+[Patch(facecolor='white',edgecolor='#94a3b8',label='sender group unavailable')]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.59,.055),ncol=3,frameon=False,fontsize=9)
    fig.text(.02,.015,'1,000 within-sample permutations; 10% expression threshold; BH q < 0.05 after add-one adjustment.\nRepeated tissues are not independent donors. PGE2 uses enzyme proxies; no functional suppression is established.',fontsize=9,color='#475569')
    fig.subplots_adjust(left=.31,right=.99,top=.89,bottom=.24)
    fig.savefig(summary/'focus_interactions.png',dpi=180)
    fig.savefig(summary/'focus_interactions.svg')
    plt.close(fig)
    # Frozen result inventory and read-only source check.
    audit=json.loads((OUT/'input_audit.json').read_text())
    source=Path(audit['source'])
    assert source.stat().st_size==audit['source_bytes'] and source.stat().st_mtime_ns==audit['source_mtime_ns']
    qc=dict(completed_strata=len(completed),eligible_donors=int(eligible.donor.nunique()),
            eligible_cells=int(eligible.n_used.sum()), all_T_receiver_rows=len(allresults),
            focus_rows=len(focus), source_unchanged=True,
            native_p_min=float(allresults.cpdb_p.min()),
            adjusted_p_min=float(allresults.permutation_p_add_one.min()),
            q_range=[float(allresults.q_bh_T_receiver_family.min()),float(allresults.q_bh_T_receiver_family.max())],
            versions={p:importlib.metadata.version(p) for p in ['cellphonedb','scikit-learn','umap-learn','numpy','pandas','scipy']})
    (summary/'quality_checks.json').write_text(json.dumps(qc,indent=2),encoding='utf-8')
    compact=counts[counts.sender.isin(['fibroblast_1','myeloid_3'])].copy()
    compact.to_csv(summary/'selected_sender_summary.csv',index=False)
    overview=focus[focus.sender.isin(['fibroblast_1','myeloid_3'])].groupby(['sender','interacting_pair']).agg(
        sample_groups=('stratum','nunique'), donors=('donor','nunique'),
        expression_eligible=('passes_expression_threshold','sum'),
        nominal_support=('nominal_p_lt_0_05','sum'), adjusted_support=('q_lt_0_05','sum')).reset_index()
    overview.to_csv(summary/'selected_sender_overview.csv',index=False)
    overview_html=overview.rename(columns={'sender':'Sender','interacting_pair':'Interaction / proxy',
        'sample_groups':'Groups','donors':'Donors','expression_eligible':'Pass expression filter',
        'nominal_support':'Native p < 0.05','adjusted_support':'Adjusted q < 0.05'}).to_html(index=False,border=0)
    cx=focus[focus.sender.eq('fibroblast_1')&focus.interacting_pair.eq('CXCL12_CXCR4')]
    pdm=focus[focus.sender.eq('myeloid_3')&focus.interacting_pair.eq('CD274_PDCD1')]
    pdf=focus[focus.sender.eq('fibroblast_1')&focus.interacting_pair.eq('CD274_PDCD1')]
    findings=f'''<h2>Main observations</h2><ul>
<li><strong>Fibroblast 1 to T cells, CXCL12–CXCR4:</strong> native p &lt; 0.05 in {int(cx.nominal_p_lt_0_05.sum())}/{len(cx)} donor–tissue groups; adjusted q &lt; 0.05 in {int(cx.q_lt_0_05.sum())} groups from {cx.loc[cx.q_lt_0_05,'donor'].nunique()} distinct donors. Support also occurs in control tissue, so this is not a disease-specific finding.</li>
<li><strong>PD-L1–PD-1:</strong> fibroblast 1 fails the joint expression threshold in {int((~pdf.passes_expression_threshold).sum())}/{len(pdf)} groups. Myeloid 3 has nominal support in {int(pdm.nominal_p_lt_0_05.sum())}/{len(pdm)} evaluable groups and adjusted support in {int(pdm.q_lt_0_05.sum())} groups from {pdm.loc[pdm.q_lt_0_05,'donor'].nunique()} donors. This does not rule out signaling by other cell types or rare cells.</li>
<li><strong>PGE2–EP2/EP4:</strong> results vary substantially across the PTGES, PTGES2, and PTGES3 enzyme proxies. For the two displayed sender groups, PTGES2/PTGES3 yield more recurrent support than PTGES. This is proxy-dependent computational evidence, not direct PGE2 measurement or demonstrated T-cell suppression.</li>
</ul>'''
    style='body{font:16px/1.55 system-ui,sans-serif;max-width:1250px;margin:40px auto;padding:0 24px;color:#163044}h1,h2{line-height:1.2}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:8px;border-bottom:1px solid #dde4eb;text-align:left}th{background:#edf4f5}img{width:100%}.note{background:#edf4f5;padding:16px;border-left:4px solid #167c75}'
    page=f'''<!doctype html><html><head><meta charset="utf-8"><title>Endometriosis CellPhoneDB results</title><style>{style}</style></head><body>
<h1>CellPhoneDB analysis of candidate T-cell communication</h1>
<p>Completed 8 November 2026. CellPhoneDB 5.0.1, database v5.0.0. {qc['eligible_cells']:,} cells in {len(completed)} donor–tissue groups from {qc['eligible_donors']} donors passed the coverage criteria.</p>
<p class="note">These are predictions from public single-cell RNA data. They do not demonstrate physical contact, PGE2 concentration, receptor activity, or functional T-cell suppression. The Mayo COMET samples are a separate cohort. No manuscript has been changed.</p>
{findings}
<h2>What this adds to the earlier custom scoring</h2><p>The earlier workflow scored selected biological candidates using project-specific formulas. This follow-up actually runs CellPhoneDB's curated database, cell-type label permutations, and interaction-ranking module. The scores and native p-values in these files are now CellPhoneDB outputs. Agreement with custom scores is computational corroboration on the same source data, not independent biological replication.</p>
<p>For the three pathways discussed: PD-L1–PD-1 concerns checkpoint signaling; CXCL12–CXCR4 concerns T-cell positioning; PGE2–EP2/EP4 concerns context-dependent regulation of T-cell responses. None of these labels makes every detected interaction suppressive.</p>
<h2>How to read the results</h2><p>Gray: one or both partners fail the 10% expression threshold. Blue: both pass, without nominal enrichment. Gold: native CellPhoneDB p &lt; 0.05 only. Green: BH q &lt; 0.05 after a conservative add-one adjustment of permutation p-values. White: the sender group did not meet the cell-count requirement. Colors summarize cell-type specificity, not signaling strength.</p>
<img src="focus_interactions.png" alt="Candidate interaction status for each donor and tissue group">
<h2>Selected sender overview</h2><p>Support counts below are donor–tissue groups, not independent patients. Controls and disease-associated tissue categories are included; this is not evidence of disease-specific enrichment. Refer to the tissue-specific table for biological interpretation.</p>{overview_html}
<h2>Analysis design</h2><p>The verified integer raw counts were normalized per cell using all measured genes before restricting to database genes. We retained original annotations and ran 1,000 cell-label permutations separately within each donor and tissue category. Each cell type required at least 20 cells. T-lymphocytes remain a broad annotation, not a CD8-only population. Results from different tissues in one donor are not independent biological replicates. No lesion-versus-control differential communication test was performed.</p>
<p>Tissue labels: Ctrl, control endometrium; EuE, eutopic endometrium; EcO, ovarian ectopic tissue; EcP, peritoneal ectopic tissue. EcPA is retained as the source category without assigning an unverified interpretation.</p>
<p>BH correction was applied within each donor–tissue group across all returned non-T sender to T-receiver comparisons, including nonsignificant and expression-filtered rows. Native permutation p-values are also preserved. A zero native p-value means zero exceedances among 1,000 permutations. The adjusted value is (k+1)/1001. Scores are relative to the cell types in each group and should not be read as comparable biological effect sizes across groups.</p>
<p>The minimum adjusted permutation p-value is 1/1001. This finite resolution can limit multiple-testing-adjusted detection when thousands of comparisons are considered. Failure to pass this criterion does not prove biological absence. Further permutations can refine precision; no threshold was relaxed to obtain positive results.</p>
<h2>PGE2 interpretation</h2><p>CellPhoneDB uses PTGES, PTGES2, and PTGES3 as separate synthesis-enzyme proxies for PGE2. They are not three independent biological confirmations. Their definition differs from the earlier custom PTGS2/PTGES/PLA2G4A composite. EP2 and EP4 correspond to PTGER2 and PTGER4. Protein staining of an enzyme or receptor cannot by itself establish PGE2 secretion or suppression.</p>
<h2>Results and source files</h2><ul>
<li><a href="focus_interactions_by_donor_tissue.csv">All selected pathway results by donor and tissue</a></li>
<li><a href="focus_summary_by_tissue.csv">Selected pathway recurrence, keeping tissue categories separate</a></li>
<li><a href="focus_gene_detection_by_donor_tissue.csv">Underlying expression-detection percentages</a></li>
<li><a href="T_receiver_candidates_donor_recurrence.csv">All T-cell-directed candidates: donor recurrence</a> (any-tissue counts favor donors with more sampled tissues; descriptive only)</li>
<li><a href="all_T_receiver_interactions.tsv.gz">Complete T-receiver interaction table</a></li>
<li><a href="../README.txt">Methods and limitations</a></li>
<li><a href="../inputs/strata_manifest.csv">Included and excluded donor–tissue groups</a></li>
</ul><p><a href="https://cellphonedb.readthedocs.io/en/stable/RESULTS-DOCUMENTATION.html">Official CellPhoneDB methods</a></p>
</body></html>'''
    (summary/'CellPhoneDB_results.html').write_text(page,encoding='utf-8')
    print(json.dumps(qc,indent=2),flush=True)
    print(compact[['tissue','sender','interacting_pair','n_evaluable_donors','n_expression_eligible','n_nominal_support','n_FDR_support']].to_string(index=False),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
