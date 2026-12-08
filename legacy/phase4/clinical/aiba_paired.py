"""Pair Aiba PAXgene whole blood with baseline tumor and validate 6-month PFS labels in two public figures."""
import hashlib
import json
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd
from PIL import Image
from scipy.ndimage import find_objects,label
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import roc_auc_score


HERE=Path(__file__).resolve().parent;SRC=HERE/'sources';OUT=HERE/'results';PROJECT=HERE.parents[1]
PANEL=['NeutIFN15','IFNalpha','IFNg6','NeuAbundance'];SEED=20261122


def header_ids(file,prefix):
    w=openpyxl.load_workbook(SRC/file,read_only=True);head=next(w.active.values);w.close()
    return {int(g.split('_')[-1]) for g in head if isinstance(g,str) and g.startswith('Scores.'+prefix+'_')}


def clinical():
    hist={}
    for prefix,names in [('T',{34:'LUAD',42:'LUSC'}),('BP',{35:'LUAD',43:'LUSC'})]:
        for num,stype in names.items():
            for i in header_ids(f'Aiba_s{num:03d}.xlsx',prefix):
                assert i not in hist or hist[i]==stype
                hist[i]=stype
    # Transcribed directly from the red clinical-outcome annotations in S6A and S16 (tumor tissue).
    red={1,3,13,40,23,26,34}
    tumor=sorted(header_ids('Aiba_s034.xlsx','T')|header_ids('Aiba_s042.xlsx','T'))
    assert len(tumor)==28 and red<=set(tumor)
    # Cross-check the six-month category using the independently drawn yellow PFS bars in S2B.
    image=np.asarray(Image.open(SRC/'Aiba_s002.tiff').convert('RGB'));h,w,_=image.shape
    yellow=(image[:,:,0]>222)&(image[:,:,1]>145)&(image[:,:,1]<244)&(image[:,:,2]<116)
    y=np.arange(h)/h;bar=(yellow[:,int(w*.198):int(w*.24)].sum(axis=1)>5)&(y>.385)&(y<.914)
    bands=find_objects(label(bar)[0]);centers=[(a[0].start+a[0].stop-1)//2 for a in bands if a[0].stop-a[0].start>4]
    assert len(centers)==40
    # The source axis has its 6-month tick at x=400 on the 1307-pixel-wide inspection copy.
    x=round(w*400/1307);cat={40-i:bool(yellow[r-2:r+3,x-1:x+2].any()) for i,r in enumerate(centers)}
    assert {i for i in tumor if cat[i]}==red
    d=pd.DataFrame({'ID':tumor,'histology':[hist[i] for i in tumor],'PFS6':[int(i in red) for i in tumor],
                    'PFS6_S2B_crosscheck':[int(cat[i]) for i in tumor]})
    return d,hist,cat


def corrboot(a,b,idx):
    x=rankdata(a[idx],axis=1);y=rankdata(b[idx],axis=1);x-=x.mean(axis=1)[:,None];y-=y.mean(axis=1)[:,None]
    return np.sum(x*y,axis=1)/np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))


def correlation(d,name,tissue_names=('blood','tumor')):
    out=[];rng=np.random.default_rng(SEED);idx=rng.integers(len(d),size=(10000,len(d)))
    for m in PANEL:
        a=d[tissue_names[0]+'_'+m].to_numpy();b=d[tissue_names[1]+'_'+m].to_numpy();boot=corrboot(a,b,idx);low,hi=np.nanquantile(boot,[.025,.975]);s=spearmanr(a,b)
        vals=pd.DataFrame({'a':rankdata(a),'b':rankdata(b)},index=d.index);r=vals-vals.groupby(d.histology).transform('mean');center=r.corr().iloc[0,1]
        out.append({'scope':name,'panel':m,'n':len(d),'rho':s.statistic,'low':low,'high':hi,'two_sided_P':s.pvalue,
                    'rho_after_centering_global_ranks_by_histology':center})
    return out


def aucs(d,scope):
    a=d.PFS6.eq(1); pos=d[a];neg=d[~a];rng=np.random.default_rng(SEED)
    ip=rng.integers(len(pos),size=(10000,len(pos)));iz=rng.integers(len(neg),size=(10000,len(neg)));outputs=[]
    for m in PANEL:
        scores={};boots={}
        for side in ['blood','tumor']:
            col=side+'_'+m;x=pos[col].to_numpy();y=neg[col].to_numpy();pairs=(x[:,None]>y[None,:])+.5*(x[:,None]==y[None,:]);au=pairs.mean()
            assert np.isclose(roc_auc_score(d.PFS6,d[col]),au)
            b=pairs[ip[:,:,None],iz[:,None,:]].mean(axis=(1,2));scores[side]=au;boots[side]=b
            outputs.append({'scope':scope,'panel':m,'estimand':side+'_AUC','n_PFS6':len(pos),'n_no_PFS6':len(neg),'effect':au,
                'low':np.quantile(b,.025),'high':np.quantile(b,.975),'median_PFS6':np.median(x),'median_no_PFS6':np.median(y)})
        db=boots['blood']-boots['tumor'];outputs.append({'scope':scope,'panel':m,'estimand':'blood_minus_tumor_AUC','n_PFS6':len(pos),
            'n_no_PFS6':len(neg),'effect':scores['blood']-scores['tumor'],'low':np.quantile(db,.025),'high':np.quantile(db,.975)})
    return outputs


def main():
    dat=pd.read_csv(SRC/'Aiba_s045.csv',index_col='Genes',keep_default_na=False);assert dat.index.is_unique and dat.shape==(37851,106)
    assert (dat.to_numpy()>=0).all() and np.issubdtype(dat.to_numpy().dtype,np.integer)
    sig=pd.read_csv(PROJECT/'phase0/clinical/results/signature_gene_coverage.csv');gp={};coverage=[]
    for m,rows in sig.groupby('signature',sort=False):
        names=[]
        for g in rows.gene:
            ob=g if g in dat.index else ('WARS' if g=='WARS1' and 'WARS' in dat.index else None)
            if ob:names.append(ob)
            coverage.append({'signature':m,'target':g,'observed_symbol':ob})
        assert len(names)>=np.ceil(.8*len(rows));gp[m]=names
    pd.DataFrame(coverage).to_csv(OUT/'Aiba_gene_coverage.csv',index=False)
    tumors=sorted(header_ids('Aiba_s034.xlsx','T')|header_ids('Aiba_s042.xlsx','T'))
    blood=[f'BP_{i:02d}' for i in tumors];tissue=[f'T_{i:02d}' for i in tumors];selected=dat[blood+tissue]
    common=(selected[blood].gt(0).sum(axis=1)>=np.ceil(.2*len(blood)))&(selected[tissue].gt(0).sum(axis=1)>=np.ceil(.2*len(tissue)))
    backgrounds={'all_submitted':dat.index,'common_detected_20pct':dat.index[common]};all_sc=[];sens_cov={}
    for scope,genes in backgrounds.items():
        ranks=selected.loc[genes].rank(pct=True,method='average');sc=pd.DataFrame({'ID':tumors});sens_cov[scope]={}
        for m in PANEL:
            g=[k for k in gp[m] if k in genes];sens_cov[scope][m]=len(g)
            assert len(g)>=np.ceil(.8*len(sig[sig.signature==m]))
            for side,columns in [('blood',blood),('tumor',tissue)]: sc[side+'_'+m]=ranks.loc[g,columns].mean().to_numpy()
        sc['scope']=scope;all_sc.append(sc)
    preclinical=pd.concat(all_sc);preclinical.to_csv(OUT/'Aiba_scores_before_outcome_join.csv',index=False)
    clinical_labels,hist,cat=clinical(); allrows=[];au=[];trials=[];qc={}
    for scope in backgrounds:
        d=preclinical[preclinical.scope.eq(scope)].merge(clinical_labels,on='ID',validate='one_to_one');allrows.append(d);trials+=correlation(d,scope)
        if scope=='all_submitted':
            for label,sub in d.groupby('histology'):trials+=correlation(sub,label)
            # Preserve the histology blocks and all blood measurements under label exchangeability of tumor pairs.
            a=rankdata(d.blood_NeutIFN15);b=rankdata(d.tumor_NeutIFN15);take={h:np.flatnonzero(d.histology.eq(h)) for h in d.histology.unique()}
            for s in take.values():a[s]-=np.mean(a[s]);b[s]-=np.mean(b[s])
            obs=np.corrcoef(a,b)[0,1];v=np.empty((10000,len(b)))
            rng=np.random.default_rng(SEED)
            for s in take.values():v[:,s]=b[s][rng.random((10000,len(s))).argsort(axis=1)]
            dist=v@a/np.sqrt(np.sum(a*a)*np.sum(b*b));qc['histology_blocked_matching_check']={'centered_rho':obs,'permutations':10000,
                'two_sided_P':(1+np.sum(np.abs(dist)>=abs(obs)-1e-12))/10001}
        au+=aucs(d,scope)
    pd.concat(allrows).to_csv(OUT/'Aiba_case_scores_and_endpoint.csv',index=False)
    pd.DataFrame(trials).to_csv(OUT/'Aiba_blood_tumor_correlations.csv',index=False);pd.DataFrame(au).to_csv(OUT/'Aiba_PFS6_AUC.csv',index=False)
    prefix_counts={p:sum(c.startswith(p+'_') for c in dat.columns) for p in ['BP','BO','T','N']}
    qc.update({'input_sha256':hashlib.sha256((SRC/'Aiba_s045.csv').read_bytes()).hexdigest(),'matrix_genes':len(dat),'original_columns_by_prefix':prefix_counts,
        'baseline_tumor_IDs_in_author_histology_tables':len(tumors),'tumor_columns_outside_published_histology_subset':sorted(set(x for x in dat.columns if x.startswith('T_'))-set(tissue)),
        'paired_pre_treatment_samples':len(tumors),'number_response_S6A_S16_equals_S2B':int(clinical_labels.PFS6.eq(clinical_labels.PFS6_S2B_crosscheck).sum()),
        'count_per_histology_and_PFS6':clinical_labels.groupby(['histology','PFS6']).size().rename('n').reset_index().to_dict('records'),
        'common_gene_background_size':int(common.sum()),'panel_gene_coverage_by_background':sens_cov,'bootstrap_seed':SEED})
    (OUT/'Aiba_audit.json').write_text(json.dumps(qc,indent=2,default=float)+'\n',encoding='utf8')
    print(pd.DataFrame(trials).query('panel=="NeutIFN15"').round(3).to_string(index=False));print(pd.DataFrame(au).query('scope=="all_submitted"').round(3).to_string(index=False));print(qc)


if __name__=='__main__':main()
