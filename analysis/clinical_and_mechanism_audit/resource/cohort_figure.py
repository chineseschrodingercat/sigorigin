"""Display patient counts by the leading source of captured panel molecules."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, colors
from matplotlib.ticker import PercentFormatter

def main(root):
    src=root/'data/tumor_attribution'
    out=root/'data/clinical_and_mechanism_audit/resource'
    raw=pd.read_csv(src/'four_cancer_patient_sources.tsv',sep='\t')
    val=pd.read_csv(src/'renal_Vilnius_verified_patient_sources.tsv',sep='\t')
    val=val.rename(columns={'patient':'unit'}).assign(source='Vilnius ccRCC')
    d=pd.concat([raw,val],ignore_index=True)
    d['lineage']=d.lineage.replace({'Endothelium':'Endothelial','Other myeloid':'Myeloid','Myeloid cells':'Myeloid','Tumor cells':'Malignant','Lymphoid cells':'Lymphoid'})
    grp=d.groupby(['source','unit'])
    assert np.allclose(grp.share.sum(),1) and grp.ngroups==60
    winners=d[d.share.eq(grp.share.transform('max'))]
    assert len(winners)==grp.ngroups
    names={'Salcher UKIM-V':'Lung (Salcher)','Tran bladder':'Bladder (Tran)','Zhang ccRCC':'Kidney (Zhang)','Vilnius ccRCC':'Kidney (Vilnius)','Pozniak melanoma':'Melanoma (Pozniak)'}
    selected=['Myeloid','Epithelial','Malignant','Endothelial','Neutrophil','T/NK','B/plasma','Lymphoid','Stromal','Conflicting']
    assert set(winners.lineage)<=set(selected)
    counts=winners.groupby(['source','lineage']).size().unstack().reindex(index=names,columns=selected)
    available=d.groupby(['source','lineage']).size().unstack().reindex_like(counts).notna()
    counts=counts.fillna(0).where(available)
    denominators=winners.groupby('source').size().reindex(counts.index)
    assert np.allclose(counts.sum(axis=1),denominators)
    winners[['source','unit','lineage','panel_umi','share']].to_csv(out/'leading_source_by_patient.tsv',sep='\t',index=False)
    counts.assign(patients=denominators).to_csv(out/'leading_source_by_cohort.tsv',sep='\t',na_rep='NA')
    percent=counts.div(denominators,axis=0)
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.linewidth':1,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(7.0,3.05))
    ax=fig.add_subplot()
    ax.set_position([.236,.34,.735,.615])
    cmap=colors.LinearSegmentedColormap.from_list('source',['#ffffff','#accecf','#3b868a'])
    cmap.set_bad('#e7e7e7')
    im=ax.imshow(percent,aspect='auto',cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
    ax.set_xticks(range(len(selected)),selected,rotation=38,ha='right',rotation_mode='anchor')
    ax.set_yticks(range(len(names)),[f'{names[k]}  ({v})' for k,v in denominators.items()])
    ax.tick_params(length=3.5,width=.8,pad=3)
    ax.set_xticks(np.arange(-.5,len(selected)-.5),minor=True)
    ax.set_yticks(np.arange(-.5,len(names)-.5),minor=True)
    ax.grid(which='minor',color='#d6dcde',linewidth=.5)
    ax.tick_params(which='minor',length=0)
    for i,row in enumerate(counts.values):
        for j,v in enumerate(row):
            ax.text(j,i,'–' if np.isnan(v) else str(int(v)),ha='center',va='center',fontsize=9)
    bar=fig.colorbar(im,cax=fig.add_axes([.236,.10,.735,.039]),orientation='horizontal',ticks=[0,.25,.5,.75,1])
    bar.ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    bar.ax.tick_params(length=2,pad=1)
    bar.set_label('Patients with this leading source',labelpad=1)
    stem=root/'manuscript/figures/Supplementary_Figure_10'
    fig.savefig(stem.with_suffix('.png'),dpi=600)
    fig.savefig(stem.with_suffix('.svg'),dpi=600)
    qa=root/'archive/clinical_and_mechanism_audit/qa'
    if qa.exists():
        fig.savefig(qa/'source_map.pdf')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    main(p.parse_args().root)
