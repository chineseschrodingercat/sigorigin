"""Reproduce the spatial RNA and antibody panels from the deposited sample-level counts."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

from figure_style import ROOT, COLORS, label, save, style

PHASE5 = ROOT / 'phase7'
SOURCE = PHASE5 / 'source_data'
QA = PHASE5 / 'qa' / 'fig3'
XENIUM = ROOT / 'phase3/score_bridge'
HNSCC = ROOT / 'phase2/spatial/results'
REGIONAL_MS = ROOT / 'phase3/spatial/results'
FOUR = ['MX1', 'ISG15', 'IFIT3', 'IFIT2']
LINEAGES = ['Epithelial', 'Neutrophil', 'Other or unlinked']
PALETTE = [COLORS['epithelial'], COLORS['neut'], '#758396']
NO_SIGNAL = '#dce0e3'


def readfile(folder, file):
    return pd.read_csv(folder / file, sep='\t')


def example_data():
    prepared = SOURCE / 'Figure_3a_CRC_centroids.parquet'
    if prepared.is_file() and '--refresh' not in sys.argv:
        return pd.read_parquet(prepared)
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location('crc_spatial', ROOT/'phase0/spatial/analyze_spatial.py')
    spatial = module_from_spec(spec)
    spec.loader.exec_module(spatial)
    paired = readfile(XENIUM, 'crc_xenium_BD_same_patients.tsv')
    patient = min(paired.patient.unique(), key=lambda x: int(x[1:]))
    matching = spatial.CROSS.loc[spatial.CROSS.sc_patient_id.eq('MUI_Innsbruck.' + patient)]
    assert len(matching) == 1 and matching.tumor_blood_min25.iloc[0]
    sid = matching.spatial_patient_id.iloc[0]
    scan = spatial.RUNS.loc[spatial.RUNS.patient.eq(sid) & spatial.RUNS.tissue.eq('c')].sort_values('run').iloc[0]
    raw = spatial.RAW / 'CRC'
    options = [*raw.rglob('*cell_feature_matrix.h5'), *raw.rglob('matrix.mtx.gz')]
    matrix, = [path for path in options if (path.parent if path.suffix=='.h5' else path.parent.parent).name==scan.region]
    cells,features = spatial.read_small(matrix)
    assert set(FOUR) <= set(features)
    frame, = [f for s,_,_,_,f in spatial.tissue_splits(matrix,cells,'CRC') if s==scan.sample_id]
    frame = frame.loc[frame.depth.ge(5) & frame[['x_centroid','y_centroid']].notna().all(axis=1)].copy()
    author = spatial.crc_annotations().reindex(frame.index).astype('string').fillna('Unlinked')
    lin=np.select([author.isin(['Cancer cell','Epithelial cell','Tuft']).to_numpy(),author.eq('Neutrophil').to_numpy()],LINEAGES[:2],default=LINEAGES[2])
    frame['lineage'] = pd.Categorical(lin,categories=LINEAGES)
    frame['four_probe_count'] = frame[FOUR].sum(axis=1).astype('int32')
    disp = frame[['x_centroid','y_centroid','lineage','four_probe_count',*FOUR]].copy()
    disp['patient'] = patient
    disp['sample'] = scan.sample_id
    ref=paired[(paired.patient==patient)&(paired.assay=='Xenium')&(paired.label_rule=='author')].iloc[0]
    assert len(disp)==ref.cells_in_denominator and disp.four_probe_count.sum()==ref.panel_molecules
    assert disp.loc[disp.lineage.eq('Neutrophil'),'four_probe_count'].sum()==ref.neutrophil_molecules
    assert disp.loc[disp.lineage.eq('Epithelial'),'four_probe_count'].sum()==ref.epithelial_molecules
    disp.to_parquet(SOURCE/'Figure_3a_CRC_centroids.parquet',index=True)
    return disp


def base_figure():
    fig, axes = plt.subplots(2, 2, figsize=(7.12,5.66), gridspec_kw={'wspace':.40,'hspace':.58})
    fig.subplots_adjust(left=.105,right=.973,bottom=.115,top=.932)
    return fig,axes.ravel()


def finish(fig, axes, stem):
    for ax, letter in zip(axes,'abcd'):
        label(ax,letter,x=-.225,y=1.045)
    save(fig,stem)
    fig.savefig(QA/(stem+'_proof.pdf'),dpi=600)
    with Image.open(PHASE5/'figures'/(stem+'.png')) as rendered:
        preview = rendered.copy()
        preview.thumbnail((1068, 850), Image.Resampling.LANCZOS)
        preview.save(QA/(stem+'_preview.png'))
    plt.close(fig)


def title(ax, text):
    ax.set_title(text,loc='left',pad=7,fontweight='bold')


def subjects(ax,data,xvals,colors,mark_median=True):
    """Each row is one person. Group offsets are independent of the measurements."""
    for off,(_,row) in zip(np.linspace(-.075,.075,len(data)),data.iterrows()):
        y=row.to_numpy(dtype=float)
        x=np.asarray(xvals)+off
        ax.plot(x,y,color='#b7c0c6',lw=.72,zorder=1)
        ax.scatter(x,y,color=colors,edgecolors='white',linewidths=.28,s=14,zorder=2)
    if mark_median:
        med=data.median(axis=0).to_numpy(float)
        for x,y in zip(xvals,med):
            ax.plot([x-.14,x+.14],[y,y],lw=2.0,color='#121517',zorder=6,solid_capstyle='butt')


def main_figure(disp,paired,hn):
    fig,ax=base_figure()
    a,b,c,d=ax
    title(a,'Four-probe signal in a colorectal tumor')
    positive=disp.four_probe_count.gt(0)
    # Set the same y/x scale while allowing the bounding box to match the other panels.
    pos=a.get_position()
    physical_ratio=(pos.width*fig.get_figwidth())/(pos.height*fig.get_figheight())
    xl=disp.x_centroid.agg(['min','max']); yl=disp.y_centroid.agg(['min','max'])
    h=1.09*max(yl['max']-yl['min'],(xl['max']-xl['min'])/physical_ratio)
    w=h*physical_ratio
    cx=(xl['min']+xl['max'])/2;cy=(yl['min']+yl['max'])/2
    a.set(xlim=(cx-w/2,cx+w/2),ylim=(cy+h/2,cy-h/2),xticks=[],yticks=[])
    a.scatter(disp.loc[~positive,'x_centroid'],disp.loc[~positive,'y_centroid'],s=.33,c=NO_SIGNAL,lw=0,rasterized=True)
    for lineage,color in zip([LINEAGES[2],LINEAGES[0],LINEAGES[1]],[PALETTE[2],PALETTE[0],PALETTE[1]]):
        sel=positive&disp.lineage.eq(lineage)
        a.scatter(disp.loc[sel,'x_centroid'],disp.loc[sel,'y_centroid'],s=.67,c=color,lw=0,rasterized=True)
    sx=cx-w*.455;sy=cy+h*.432
    a.plot([sx,sx+500],[sy,sy],lw=1.6,c='black',solid_capstyle='butt')
    a.text(sx+250,sy-80,'500 µm',ha='center',va='bottom',fontsize=6.5)
    handles=[Line2D([],[],marker='o',ls='',mfc=col,mec='none',ms=4.5,label=lab) for lab,col in zip(['Epithelial','Neutrophil','Other or unlinked','No probe detected'],[*PALETTE,NO_SIGNAL])]
    a.legend(handles=handles,loc='upper center',bbox_to_anchor=(.50,-.027),ncol=2,frameon=False,
             borderaxespad=0,columnspacing=.85,handlelength=.7,handletextpad=.38,labelspacing=.18,fontsize=6.7)
    title(b,'Colorectal tumors, matched by patient')
    authored=paired[paired.label_rule=='author']
    authored.to_csv(SOURCE/'Figure_3b_CRC_lineage_shares.tsv',sep='\t',index=False)
    for lineage,color,offset in [('epithelium',PALETTE[0],-.065),('neutrophil',PALETTE[1],.065)]:
        vals=authored.pivot(index='patient',columns='assay',values='fraction_from_'+lineage)[['Xenium','BD_Rhapsody']]*100
        nuclear=pd.read_csv(ROOT/'phase7/results/nuclear_spatial_shares.tsv',sep='\t')
        selected=nuclear[(nuclear.compartment=='nuclear')&(nuclear.probe=='four_probes')&(nuclear.assignment==('author_epithelium' if lineage=='epithelium' else 'author_neutrophil'))].set_index('patient')
        assert len(selected)==len(vals)==10
        vals.insert(0,'Nuclear',100*selected.share)
        for jitter,(_,row) in zip(np.linspace(-.048,.048,len(vals)),vals.iterrows()):
            xs=np.array([0,1,2])+offset+jitter
            b.plot(xs,row,color=color,lw=.7,alpha=.5)
            b.scatter(xs,row,color=color,s=15,edgecolor='white',linewidth=.3,zorder=3)
        b.plot(np.array([0,1,2])+offset,vals.median(),color=color,lw=2,zorder=4)
        for x,y in zip(np.array([0,1,2])+offset, vals.median()):
            b.plot(x,y,marker='s',ms=4.5,color=color,mec='black',mew=.55,zorder=5)
    b.set(xlim=(-.25,2.25),ylim=(-3,102),yticks=[0,25,50,75,100],xticks=[0,1,2],
          xticklabels=['Xenium\nnuclear','Xenium\nall','BD\nRhapsody'],ylabel='Share of four-probe signal (%)')
    title(c,'CD66b-high barcodes in head and neck tumors')
    hn.to_csv(SOURCE/'Figure_3cd_HNSCC_shares.tsv',sep='\t',index=False)
    m=hn.set_index('sample')[['cell_share','RNA_share','target_share']]*100
    subjects(c,m,[0,1,2],COLORS['neut'])
    c.set(xlim=(-.33,2.33),ylim=(-1,32),yticks=[0,10,20,30],xticks=[0,1,2],
          xticklabels=['Barcodes','All RNA','NeutIFN-15 RNA'],ylabel='CD66b-high share (%)')
    title(d,'IFN15 density in CD66b-high barcodes')
    rat=hn.set_index('sample').density_high_vs_rest
    index=sorted(rat.index,key=lambda v:int(v.split('-')[0][2:].replace('TS','')))
    y=np.arange(len(index))[::-1]
    d.axvline(1,ls=(0,(3,2)),lw=.85,c='black',zorder=0)
    for jj,who in zip(y,index):
        v=rat.at[who]
        d.plot([1,v],[jj,jj],color='#a5b2ba',lw=1.2)
    d.scatter(rat[index],y,s=20,c=COLORS['neut'],edgecolor='white',lw=.35,zorder=2)
    d.set(xlim=(.55,1.92),ylim=(-.75,len(index)-.25),xticks=[.6,1,1.4,1.8],yticks=y,yticklabels=index,
          xlabel='IFN15 per RNA UMI, high / remainder')
    for tick in d.get_yticklabels(): tick.set_fontsize(6.5)
    finish(fig,ax,'Figure_3')


def supplementary(paired,src,br,crc):
    fig,ax=base_figure()
    a,b,c,d=ax
    title(a,'Colorectal spatial lineage agreement')
    cohort=paired[paired.assay=='Xenium']
    source=cohort[cohort.label_rule=='author'].set_index('patient')
    both=cohort[cohort.label_rule=='dual_identity'].set_index('patient')
    cols=['epithelial_cells','neutrophil_cells']
    retention=100*both[cols]/source[cols]
    retention.to_csv(SOURCE/'Supplementary_Figure_3a_identity_retention.tsv',sep='\t')
    subjects(a,retention,[0,1],PALETTE[:2])
    a.set(xlim=(-.35,1.35),ylim=(-5,105),yticks=[0,25,50,75,100],xticks=[0,1],
          xticklabels=['Epithelial','Neutrophil'],ylabel='Published labels retained (%)')
    title(b,'CD66b-high signal across barcode sets')
    labs=['all_matched_minimal','published_annotated_minimal','Bolli_Fig1D']
    nested=src[(src.panel=='IFN15')&src.eligible25&src.scope.isin(labs)].pivot(index='sample',columns='scope',values='target_share')[labs]*100
    nested.to_csv(SOURCE/'Supplementary_Figure_3b_HNSCC_denominators.tsv',sep='\t')
    subjects(b,nested,[0,1,2],COLORS['neut'])
    b.set(xlim=(-.33,2.33),ylim=(-1,22),yticks=[0,5,10,15,20],xticks=[0,1,2],xticklabels=['Paired\nbarcodes','Bill et al.\ncell table','Bolli et al.\nclassifier'],
          ylabel='Share of IFN15 UMIs (%)')
    title(c,'Protein co-variation in breast cancer regions')
    order=['CEACAM8','MPO','ELANE','MPO_ELANE']
    br.to_csv(SOURCE/'Supplementary_Figure_3c_breast_region_proteins.tsv',sep='\t',index=False)
    z=br.pivot(index='patient',columns='marker',values='rho')[order]
    c.axhline(0,c='black',lw=.7,ls=(0,(3,2)),zorder=0)
    subjects(c,z,list(range(4)),[COLORS['neut'],COLORS['gray'],COLORS['gray'],COLORS['myeloid']])
    c.set(xlim=(-.4,3.4),ylim=(-1.04,1.04),yticks=[-1,-.5,0,.5,1],xticks=range(4),
          xticklabels=['CD66b','MPO','ELANE','MPO +\nELANE'],ylabel='Within-patient Spearman ρ')
    title(d,'Protein co-variation in colorectal carcinoma')
    data=crc[(crc.slide==1)&(crc.pathology=='carcinoma')&(crc.score=='IFN15')&crc.identity.isin(['MPO','ELANE','MPO_ELANE'])]
    data.to_csv(SOURCE/'Supplementary_Figure_3d_CRC_region_proteins.tsv',sep='\t',index=False)
    zz=data.pivot(index='patient',columns='identity',values='rho')[['MPO','ELANE','MPO_ELANE']]
    d.axhline(0,c='black',lw=.7,ls=(0,(3,2)),zorder=0)
    for (patient,row),marker,color in zip(zz.iterrows(),['o','s','^'],[COLORS['gray'],COLORS['myeloid'],COLORS['neut']]):
        d.plot(range(3),row,color=color,marker=marker,lw=1,ms=4.2,mec='white',mew=.3,label=patient)
    d.legend(loc='lower right',ncol=3,handlelength=1,handletextpad=.28,columnspacing=.7)
    d.set(xlim=(-.30,2.30),ylim=(-1.04,1.04),yticks=[-1,-.5,0,.5,1],xticks=range(3),
          xticklabels=['MPO','ELANE','MPO +\nELANE'],ylabel='Within-patient Spearman ρ')
    finish(fig,ax,'Supplementary_Figure_3')


if __name__=='__main__':
    style(); SOURCE.mkdir(exist_ok=True);QA.mkdir(exist_ok=True,parents=True)
    matplotlib.rcParams['svg.hashsalt']='CRC_HNSCC_figure_3'
    coord=SOURCE/'Figure_3a_CRC_centroids.parquet'
    disp=pd.read_parquet(coord) if coord.exists() else example_data()
    paired = readfile(XENIUM,'crc_xenium_BD_same_patients.tsv')
    src = readfile(HNSCC,'source_fraction_patient.tsv')
    hn=src[(src.scope=='all_matched_minimal')&(src.panel=='IFN15')&src.eligible25].copy()
    assert len(hn)==10
    main_figure(disp,paired,hn)
    br=readfile(REGIONAL_MS,'breast_ms_all_anchors_identical_regions.tsv')
    crc=readfile(REGIONAL_MS,'crc_ms_within_patient.tsv')
    supplementary(paired,src,br,crc)
