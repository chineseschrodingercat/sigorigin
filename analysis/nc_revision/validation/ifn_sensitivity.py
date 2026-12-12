"""Assess how independent condition contrasts vary with the discovery rule. Equal analysis per patient."""
import ifn_response as source
from common import *
from scipy.stats import rankdata
def fibro():
    directory=D/'EMTAB5919'
    m=pd.read_table(directory/'small_metaData_Hagai_homo_vs_mus.txt')
    m=m[m.species.eq('Homo_sapiens')&m.treatment.isin(['IFNB','UNST'])].set_index('run_accession')
    d=pd.DataFrame(dict(group='Fibroblast',condition=m.treatment.map({'IFNB':'stim','UNST':'ctrl'}),donor=m.individual.astype(str)))
    ann=pd.read_table(ROOT/'data/original_inputs/phase4/clinical/sources/HGNC_complete.tsv',usecols=['symbol','status','ensembl_gene_id'])
    ann=ann[(ann.status=='Approved')&ann.ensembl_gene_id.notna()];ann=ann[~ann.ensembl_gene_id.duplicated(False)].set_index('ensembl_gene_id').symbol
    link=pd.read_table(O/'EMTAB5919_crosswalk.tsv')
    assert link.reciprocal.all() and len(link)==12
    a=pd.read_csv(directory/'human_IFNB_unst.txt',sep=r'\s+',index_col=0).groupby(level=0).sum()
    e=a.rename(index=ann.to_dict(),columns=dict(zip(link.original,link.nearest))).groupby(level=0).sum()
    return e[d.index],d
def main():
    t=pd.read_table(O/'pair_rules.tsv')
    t=t[t.family=='IFN']
    details=[];gene=[]
    lk=[]
    for k,fn in [('GSE96583',source.kang),('GSE34627',source.array),('EMTAB5919',fibro)]:
        e,d=fn()
        vals={'rank':e.rank(pct=True)}
        if k=='GSE34627':vals['provider']=e
        else:vals['logCPM']=np.log2(1+e.div(e.sum())*1e6)
        for group,h in d.groupby('group'):
            if group not in ('T_NK','Tonly','myeloid','Monocytes','Fibroblast'):continue
            p={'T_NK':6,'Tonly':6,'myeloid':7,'Monocytes':7,'Fibroblast':8}[group]
            rows=t[t.pair==p].set_index('method')
            cmp={'original':['within','cross'],'no_seeds':['clean_w','clean_c'],'balanced':['balanced_w','balanced_c'],'matched_fc':['match_fc','cross'],'matched_fc_det':['match_fc_det','cross']}
            for key,dd in vals.items():
                left=h[h.condition=='ctrl'].sort_values('donor');right=h[h.condition=='stim'].sort_values('donor')
                assert np.array_equal(left.donor,right.donor)
                base=dd[left.index].set_axis(left.donor,axis=1)
                pert=dd[right.index].set_axis(right.donor,axis=1)
                for c,(aa,bb) in cmp.items():
                    m={'cohort':k,'group':group,'pair':p,'measure':key,'method':c}
                    if aa not in rows.index or bb not in rows.index:continue
                    ga=dd.index.intersection(rows.loc[aa].genes.split(';'))
                    gb=dd.index.intersection(rows.loc[bb].genes.split(';'))
                    if len(ga)<5 or len(gb)<5:continue
                    m.update(n_first=len(ga),n_second=len(gb))
                    for arm,sel in [('first',ga),('second',gb)]:
                        v0=base.loc[sel].mean();v1=pert.loc[sel].mean()
                        change=v1-v0
                        for donor in change.index:
                            details.append(dict(**m,donor=donor,arm=arm,initial=v0[donor],treated=v1[donor],change=change[donor],fraction_headroom=change[donor]/(1-v0[donor]) if key=='rank' else np.nan))
                    diff=pert-base
                    for s in (ga.union(gb).to_list() if c=='original' else [None]):
                        a,b=ga.drop(s,errors='ignore'),gb.drop(s,errors='ignore')
                        delta=(diff.loc[b].mean()-diff.loc[a].mean())
                        lk.append(dict(**m,omitted=s,median_effect=delta.median(),smaller=(delta< -1e-12).sum(),larger=(delta>1e-12).sum()))
    v=pd.DataFrame(details)
    save(v,'IFN_controls_donor');save(pd.DataFrame(lk),'IFN_controls_loo')
    gg=['cohort','group','pair','measure','method','n_first','n_second']
    for ky,sub in v.groupby(gg):
        for end in ['change','fraction_headroom']:
            y=sub.pivot(index='donor',columns='arm',values=end).dropna()
            if y.empty:continue
            dy=y['second']-y['first']
            gene.append(dict(**dict(zip(gg,ky)),result=end,first=y['first'].median(),second=y['second'].median(),**stats(dy)))
    x=pd.DataFrame(gene)
    save(x,'IFN_controls_summary')
    print(x.query("measure=='rank' and result=='change' and (group=='T_NK' or group=='Fibroblast' or cohort=='GSE34627')")[['cohort','group','method','n_first','n_second','first','second','n','n_negative','median']].round(3).to_string(index=False))
if __name__=='__main__':main()
