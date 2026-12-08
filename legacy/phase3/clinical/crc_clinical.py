"""Compute fixed patient-level scores and source measurements before joining pathology."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
OUT=HERE/'results';SRC=HERE/'sources'
SEED=20261122


def build_scores():
    data=np.load(OUT/'CRC_baseline_lineage_counts.npz', allow_pickle=False)
    patients=data['patients']; groups=data['groups']; counts=data['counts']; symbols=data['symbols']; cells=data['cells']
    markers=pd.read_csv(PROJECT/'phase0/clinical/results/signature_gene_coverage.csv')
    # HGNC establishes WARS as the previous name for WARS1; verified in Phase 1.
    aliases={'WARS1':'WARS'}; si={g:i for i,g in enumerate(symbols)}
    panel={};coverage=[]
    for name,sel in markers.groupby('signature',sort=False):
        tids=[]
        for gene in sel.gene:
            symbol=gene if gene in si else aliases.get(gene)
            if symbol in si:tids.append(si[symbol])
            coverage.append({'panel':name,'gene':gene,'observed':symbol if symbol in si else None})
        assert len(set(tids))==len(tids) and len(tids)>=np.ceil(0.8*len(sel))
        panel[name]=np.asarray(tids,dtype=int)
    pd.DataFrame(coverage).to_csv(OUT/'CRC_panel_coverage.csv',index=False)
    gn=[g for g in markers.query('signature=="NeutIFN15"').gene];nt=panel['NeutIFN15']; rows=[];gene_sources=[];sources=[]
    neu=list(groups).index('Neutrophil'); immune=np.isin(groups,['Neutrophil','Other_myeloid','T','B','ILC'])
    for pi,patient in enumerate(patients):
        obs=counts[pi]; whole=obs.sum(axis=0); rank=rankdata(whole,method='average')/len(whole)
        total_panel=obs[:,nt].sum(); imm_panel=obs[immune][:,nt].sum()
        row={'ID':patient,'cells':int(cells[pi].sum()),'all_UMI':int(whole.sum()),'zero_background_genes':int((whole==0).sum()),
             'captured_target_UMI':int(total_panel),'Neutrophil_cells':int(cells[pi,neu]),
             **{n:float(rank[idx].mean()) for n,idx in panel.items()}}
        for gi,group in enumerate(groups):
            obs_g=obs[gi];removed=whole-obs_g; ranks_minus=rankdata(removed,method='average')/len(whole)
            f=float(obs_g[nt].sum()/total_panel); delta=float(row['NeutIFN15']-ranks_minus[nt].mean())
            row['frac_'+group]=f;row['removal_delta_'+group]=delta
            sources.append({'ID':patient,'lineage':group,'n_cells':int(cells[pi,gi]),'in_lineage_all_UMI':int(obs_g.sum()),
                 'in_lineage_target_UMI':int(obs_g[nt].sum()),'source_fraction_full':f,
                 'source_fraction_immune':float(obs_g[nt].sum()/imm_panel) if immune[gi] else np.nan,
                 'source_fraction_equal_genes':float(np.mean(np.divide(obs_g[nt],whole[nt],where=whole[nt]>0,out=np.full(len(nt),np.nan))[whole[nt]>0])),
                 'rank_score_without_lineage':float(ranks_minus[nt].mean()),'full_minus_without_lineage':delta})
            for g,idx in zip(gn,nt,strict=True):gene_sources.append({'ID':patient,'lineage':group,'gene':g,'lineage_UMI':int(obs_g[idx]),'whole_UMI':int(whole[idx])})
        assert np.isclose(sum(row['frac_'+g] for g in groups),1.)
        row['rank_without_neutrophils']=row['NeutIFN15']-row['removal_delta_Neutrophil']
        row['frac_Neutrophil_immune']=float(obs[neu,nt].sum()/imm_panel)
        rows.append(row)
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'CRC_baseline_scores_before_join.csv',index=False)
    pd.DataFrame(sources).to_csv(OUT/'CRC_baseline_lineage_sources.csv',index=False)
    pd.DataFrame(gene_sources).to_csv(OUT/'CRC_baseline_lineage_gene_UMI.csv',index=False)
    return scores


def boot_stats(d,subset):
    # Preserve response-group sizes and pair all candidate scores in each bootstrap sample.
    pos=d[d.pCR];neg=d[~d.pCR];nr=len(pos);nn=len(neg);rng=np.random.default_rng(SEED)
    ip=rng.integers(nr,size=(10000,nr));inc=rng.integers(nn,size=(10000,nn));stats=[];auc_distributions={}
    def compare(a,b):return (a>b).astype(float)+.5*(a==b)
    metrics=['NeutIFN15','IFNalpha','IFNg6','NeuAbundance','rank_without_neutrophils','frac_Neutrophil','frac_Neutrophil_immune','removal_delta_Neutrophil',
             'frac_Epi','frac_T','frac_Other_myeloid','frac_B','frac_ILC','frac_Stromal']
    for m in metrics:
        a=pos[m].to_numpy();b=neg[m].to_numpy();cmp=compare(a[:,None],b[None,:]);au=float(cmp.mean())
        aucboot=cmp[ip[:,:,None],inc[:,None,:]].mean(axis=(1,2));auc_distributions[m]=(au,aucboot)
        db=np.median(a[ip],axis=1)-np.median(b[inc],axis=1)
        stats.append({'subset':subset,'marker':m,'pCR_n':nr,'non_pCR_n':nn,'median_pCR':np.median(a),'median_non_pCR':np.median(b),
             'median_diff':np.median(a)-np.median(b),'diff_low':np.quantile(db,.025),'diff_high':np.quantile(db,.975),
             'AUC':au,'AUC_low':np.quantile(aucboot,.025),'AUC_high':np.quantile(aucboot,.975)})
    au,boot=auc_distributions['NeutIFN15'];other,other_b=auc_distributions['rank_without_neutrophils']
    return stats,{'subset':subset,'score':'full_minus_without_neutrophils_fixed_AUC','difference':au-other,'lower':np.quantile(boot-other_b,.025),'upper':np.quantile(boot-other_b,.975)}


def main():
    sc=build_scores();clinical=pd.read_excel(SRC/'GSE236581_CancerCell_mmc2.xlsx',sheet_name=0,header=1)
    clinical=clinical.rename(columns={'Patient ID':'ID','TRG status':'pathology','Treatment Regimen':'regimen','Tumor stage':'stage','dMMR/pMMR':'MMR'})
    assert set(clinical.ID)==set(sc.ID) and set(clinical.pathology)<=set(['TRG0','TRG1','TRG2','TRG3'])
    clinical.regimen=clinical.regimen.str.strip().str.replace(r'\s*\+\s*',' + ',regex=True)
    d=sc.merge(clinical[['ID','pathology','regimen','stage','MMR','Response']],on='ID',validate='one_to_one');d['pCR']=d.pathology.eq('TRG0')
    d['capeox']=d.regimen.str.contains('CapeOx');d.to_csv(OUT/'CRC_baseline_clinical_22.csv',index=False)
    tests=[];diffs=[];desc=[];corr=[]
    for name,q in [('localized_II_III',d[d.stage.isin(['II','III'])]),('all_including_stage_IV',d)]:
        t,delta=boot_stats(q,name);tests.extend(t);diffs.append(delta)
        for g in ['Neutrophil','Epi','Other_myeloid','T','B','ILC','Stromal']:
            f=q['frac_'+g];v=q['removal_delta_'+g];desc.append({'subset':name,'lineage':g,'n':len(q),
              'n_nonzero_source':int(f.gt(0).sum()),'median_source_percent':100*f.median(),'range_min_percent':100*f.min(),'range_max_percent':100*f.max(),
              'median_full_minus_without_rank_score':v.median(),'median_absolute_score_change':v.abs().median(),
              'max_absolute_score_change':v.abs().max()})
        for m in ['IFNalpha','IFNg6','NeuAbundance','rank_without_neutrophils','frac_Neutrophil']:
            corr.append({'subset':name,'compared_to':'NeutIFN15','measure':m,'n':len(q),'rho':spearmanr(q.NeutIFN15,q[m]).statistic})
    pd.DataFrame(tests).to_csv(OUT/'CRC_pathology_comparisons.csv',index=False)
    pd.DataFrame(diffs).to_csv(OUT/'CRC_paired_AUC_change.csv',index=False)
    pd.DataFrame(desc).to_csv(OUT/'CRC_lineage_summary.csv',index=False)
    pd.DataFrame(corr).to_csv(OUT/'CRC_rank_correlations.csv',index=False)
    print(pd.DataFrame(tests).query("subset=='localized_II_III'").round(4).to_string(index=False),flush=True)
    print(pd.DataFrame(desc).query("subset=='localized_II_III'").round(4).to_string(index=False),flush=True)


if __name__=='__main__':main()
