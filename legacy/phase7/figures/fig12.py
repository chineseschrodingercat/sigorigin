"""Generate the paired-source and exact score-decomposition figures from patient-level records."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from figure_style import COLORS,ROOT,label,save,style

HERE=Path(__file__).resolve().parent
QA=HERE.parent/'qa'/'paired'
SOURCE=HERE.parent/'source_data'
QA.mkdir(exist_ok=True,parents=True)
SOURCE.mkdir(exist_ok=True,parents=True)

def load(path):
    return pd.read_csv(ROOT/path,sep=',' if str(path).endswith('.csv') else '\t')

paired=load('phase1/paired/paired_patients.tsv')
counts=['blood_neut_cells','blood_mmd_cells','tumor_neut_cells','tumor_mmd_cells']
paired=paired[paired[counts].notna().all(axis=1)&(paired[counts].min(axis=1)>=25)]
assert paired.groupby('cohort').size().to_dict()=={'CRC':11,'NSCLC':5}
adj=load('phase2/attribution/crc_adjacent_by_tissue.tsv')
adj=adj[adj.patient.isin(paired.loc[paired.cohort.eq('CRC'),'patient'])]
bladder=load('phase4/bridge/bladder_source_pairs.tsv').query('qc=="tagged" and rule=="primary" and eligible_blood and eligible_tissue')
assert len(bladder)==15
bridge=load('phase3/score_bridge/patient_lineage_score_decomposition.tsv')
neut=bridge.query('lineage=="Neutrophil"')
core=neut.query('panel=="NeutIFN15" and universe=="common_assay_genes"')
assert len(core)==43
state=load('phase1/external_blood_tumor/Wu_patient_IFN15_differences.csv').query('protocol=="main_CD66b" and min_side>=20')
assert len(state)==17
colors=[COLORS['blood'],COLORS['tumor'],'#7A7797']
style()

def grid(shape,figsize,bottom=.13,wspace=.58,hspace=.74,left=.10):
    fig,axs=plt.subplots(*shape,figsize=figsize,squeeze=False)
    fig.subplots_adjust(left=left,right=.985,bottom=bottom,top=.91,wspace=wspace,hspace=hspace)
    for letter,ax in zip('abcdefghijkl',axs.flat):
        label(ax,letter)
    return fig,axs

def series(ax,wide,labels,title,ylabel='',ymax=100):
    x=np.arange(len(labels))
    for row in wide.to_numpy()*100:
        ax.plot(x,row,color='#A7B4B8',lw=.75,alpha=.85,zorder=1)
    for i,m in enumerate(wide.columns):
        ax.scatter(np.full(len(wide),i),wide[m]*100,s=13,color=colors[i],edgecolors='white',linewidths=.36,zorder=2)
        med=wide[m].median()*100
        ax.plot([i-.10,i+.10],[med,med],color='black',lw=1.6,zorder=3)
    ax.set(xticks=x,xticklabels=labels,xlim=(-.25,len(labels)-.75),ylim=(-2,ymax),ylabel=ylabel,title=title)
    ax.set_yticks(np.arange(0,ymax+1,25))

def lineagescatter(ax,frame,x,y,name,limits,units='Panel score',tone=None):
    ax.plot(limits,limits,ls=(0,(2,2)),color='#9DA6AB',lw=.75)
    ax.scatter(frame[x],frame[y],s=23,color=tone or COLORS['neut'],edgecolor='black',linewidth=.4,zorder=3)
    rho=spearmanr(frame[x],frame[y]).statistic
    ax.text(.055,.93,f'ρ = {rho:.2f}',ha='left',va='top',transform=ax.transAxes,fontsize=7)
    ax.set(xlim=limits,ylim=limits,title=name,xlabel=f'Blood {units.lower()}',ylabel=f'Tumor {units.lower()}')

def groupcompare(ax,frame,order,labels,title,ylabel='',upper=100,patient='patient'):
    """Each category shows a small paired blood–tumor estimate for each person."""
    for i,name in enumerate(order):
        z=frame[frame['comparison']==name].pivot(index=patient,columns='tissue',values='value')[['blood','tumor']]
        assert not z.isna().any().any()
        for row in z.to_numpy()*100:
            ax.plot([i-.12,i+.12],row,lw=.55,color='#B8C2C6',zorder=1)
        for j,col in enumerate(['blood','tumor']):
            x=i+(-.12 if j==0 else .12);v=100*z[col]
            ax.scatter(np.full(len(v),x),v,s=8,color=colors[j],edgecolor='white',linewidth=.22)
            ax.plot([x-.075,x+.075],[v.median()]*2,color='black',lw=1.4)
    ax.set(xlim=(-.40,len(order)-.60),xticks=np.arange(len(order)),xticklabels=labels,title=title,ylabel=ylabel,ylim=(-2,upper))
    ax.set_yticks(np.arange(0,upper+1,25))

def guide(ax,labels,cs,loc='upper right'):
    h=[Line2D([],[],marker='o',color='none',markerfacecolor=c,markeredgecolor='black',mew=.35,ms=4,label=l) for c,l in zip(cs,labels)]
    ax.legend(handles=h,loc=loc,frameon=False,fontsize=6,handlelength=.8,handletextpad=.35,borderaxespad=.25,labelspacing=.23)

def export(fig,name,tables):
    save(fig,name)
    fig.savefig(QA/(name+'_proof.pdf'))
    fig.savefig(QA/(name+'_preview.png'),dpi=150)
    with pd.ExcelWriter(SOURCE/(name+'.xlsx'),engine='openpyxl') as writer:
        for sheet,frame in tables.items():
            frame.to_excel(writer,sheet_name=sheet,index=False)
            w=writer.sheets[sheet]; w.freeze_panes='B2'; w.auto_filter.ref=w.dimensions
            for cells in w.columns:
                w.column_dimensions[cells[0].column_letter].width=min(55,max(11,max(len(str(c.value)) if c.value is not None else 0 for c in cells)+2))
    plt.close(fig)

def fig1():
    fig=plt.figure(figsize=(7.2,6.12))
    design=fig.add_gridspec(3,3,height_ratios=[.53,1,1],left=.11,right=.981,top=.952,bottom=.105,wspace=.56,hspace=.83)
    schematic=fig.add_subplot(design[0,:])
    schematic.set_axis_off();schematic.set_xlim(0,1);schematic.set_ylim(0,1)
    label(schematic,'a',x=-.042,y=1.04)
    schematic.text(.02,.97,'Matched specimens',weight='bold',va='top',fontsize=8)
    schematic.text(.37,.97,'Cell-resolved counts',weight='bold',va='top',fontsize=8)
    schematic.text(.74,.97,'Two measurements',weight='bold',va='top',fontsize=8)
    for y,txt,color in [(.58,'Blood',colors[0]),(.19,'Tumor',colors[1])]:
        schematic.scatter([.035],[y],s=56,color=color,edgecolors='black',linewidths=.5)
        schematic.text(.065,y,txt,va='center',fontsize=7.5)
        schematic.annotate('',(.35,.405),(.21,y),arrowprops={'arrowstyle':'->','color':'.35','lw':1})
        schematic.annotate('',(.719,y),(.645,.405),arrowprops={'arrowstyle':'->','color':'.35','lw':1})
        schematic.text(.74,y,'Share of transcripts' if y>.3 else 'Contribution to score',va='center',fontsize=7)
    schematic.text(.375,.40,'15 genes across\nseven lineages',va='center',fontsize=7.3)
    axes=[fig.add_subplot(design[i,j]) for i in [1,2] for j in range(3)]
    for letter,axis in zip('bcdefg',axes):label(axis,letter)
    a,b,c,d,e,f=axes
    crc=adj.pivot(index='patient',columns='tissue',values='fraction')[['blood','tumor','normal']]
    series(a,crc,['Blood','Tumor','Adjacent\ncolon'],'Colorectal cancer (n = 11)','Neutrophil IFN15 share (%)')
    lu=paired[paired.cohort.eq('NSCLC')].set_index('patient')[['blood_IFN15_share','tumor_IFN15_share']]
    series(b,lu,['Blood','Tumor'],'Lung cancer (n = 5)')
    bl=bladder.set_index('accession')[['panel_neut_share_blood','panel_neut_share_tissue']]
    series(c,bl,['Blood','Adjacent\nbladder'],'Bladder cancer (n = 15)')
    effects=json.loads((ROOT/'phase1/paired/summary.json').read_text())
    labs={'panel_share_difference':'Observed','panel_share_difference_equal_RNA_fraction':'RNA matched'}
    effect_rows=[]
    for j,co in enumerate(['CRC','NSCLC']):
        for k,(field,kind) in enumerate(labs.items()):
            z=effects[co]['25'][field]; l,h=np.array(z['median_95_bootstrap'])*100;m=z['median']*100
            dx=j+(-.14 if k==0 else .14); col=COLORS['neut'] if k==0 else '#D5C5AF'
            d.errorbar(dx,m,yerr=[[m-l],[h-m]],fmt='o',color='black',mfc=col,mec='black',mew=.6,ms=4.7,lw=1.05,capsize=2.6)
            effect_rows.append(dict(cohort=co,quantity=kind,patients=z['n'],median_difference_pp=m,lower_95_percentile_pp=l,upper_95_percentile_pp=h))
    d.axhline(0,color='#909BA0',ls=(0,(2,2)),lw=.7)
    d.set(xlim=(-.4,1.4),ylim=(-33,91),xticks=[0,1],xticklabels=['CRC','NSCLC'],yticks=[-25,0,25,50,75],title='Contribution of RNA composition',ylabel='Blood minus tumor (pp)')
    guide(d,['Observed','RNA matched'],[COLORS['neut'],'#D5C5AF'])
    for ax,co,title in [(e,'CRC','CRC neutrophils (n = 11)'),(f,'NSCLC','Lung neutrophils (n = 5)')]:
        lineagescatter(ax,paired[paired.cohort.eq(co)],'blood_IFN15_neut_score','tumor_IFN15_neut_score',title,(2.1,9.3))
    export(fig,'Figure_1',{'b CRC source':crc.reset_index(),'c NSCLC source':lu.reset_index(),'d bladder source':bl.reset_index(),
                             'e median and intervals':pd.DataFrame(effect_rows),'e individual and fg':paired.copy()})

def figure2():
    fig,g=grid((3,3),(7.2,7.15),left=.126,bottom=.105,wspace=.71,hspace=1.04)
    a,b,c,d,e,f,g_crc,g_lung,g_drop=g.flat
    tables={}
    for ax,co,labs in [(a,'CRC',['Blood','Tumor','Adjacent\ncolon']),(b,'NSCLC',['Blood','Tumor'])]:
        v=core[core.cohort.eq(co)].pivot(index='patient',columns='tissue',values='lineage_share_of_score_above_zero')
        v=v[['blood','tumor','normal'] if co=='CRC' else ['blood','tumor']]
        series(ax,v,labs,('Colorectal cancer (n = 11)' if co=='CRC' else 'Lung cancer (n = 5)'), 'Neutrophil share of\nscore increment (%)' if co=='CRC' else '',ymax=75)
        tables[co+' rank contributions']=v.reset_index()
    doub=core[core.tissue.isin(['blood','tumor'])][['cohort','patient','tissue','score_change_when_lineage_target_doubles']].rename(columns={'score_change_when_lineage_target_doubles':'v'})
    for i,co in enumerate(['CRC','NSCLC']):
        g2=doub[doub.cohort.eq(co)].pivot(index='patient',columns='tissue',values='v')[['blood','tumor']]*100
        for vals in g2.to_numpy():c.plot([i-.15,i+.15],vals,color='#ACB8BC',lw=.7)
        for shift,site,col in [(-.15,'blood',colors[0]),(.15,'tumor',colors[1])]:
            xx=i+shift;vals=g2[site]; c.scatter(np.full(len(vals),xx),vals,s=10,c=col,edgecolors='white',linewidths=.3)
            c.plot([xx-.075,xx+.075],[vals.median()]*2,color='black',lw=1.5)
    c.set(xlim=(-.42,1.42),xticks=[0,1],xticklabels=['CRC','NSCLC'],ylabel='Score increase (pp)',title='Neutrophil IFN15 ×2')
    c.set_ylim(bottom=-.2); guide(c,['Blood','Tumor'],colors[:2])
    tables['c one-lineage doubling']=doub
    components=bridge.query('panel=="NeutIFN15" and universe=="common_assay_genes" and tissue in ["blood","tumor"]')
    denominator=components[['cohort','patient','tissue']].drop_duplicates()
    lineages=['Neutrophil','myeloid','epithelial','T_NK','B','stroma','other']
    full=denominator.merge(pd.DataFrame({'lineage':lineages}),how='cross').merge(components[['cohort','patient','tissue','lineage','lineage_share_of_score_above_zero']],on=['cohort','patient','tissue','lineage'],how='left')
    full['share']=full.lineage_share_of_score_above_zero.fillna(0)
    assert full.groupby(['cohort','patient','tissue']).share.sum().sub(1).abs().max()<1e-10
    heat=full.groupby(['lineage','cohort','tissue']).share.median().unstack(['cohort','tissue'])
    heat=heat.loc[lineages,[('CRC','blood'),('CRC','tumor'),('NSCLC','blood'),('NSCLC','tumor')]]*100
    cmap=LinearSegmentedColormap.from_list('teal','#FFFFFF #8ACBC7 #26928C'.split())
    im=d.imshow(heat,aspect='auto',vmin=0,vmax=60,cmap=cmap,interpolation='nearest')
    for row in range(heat.shape[0]):
        for col in range(heat.shape[1]):
            d.text(col,row,f'{heat.iloc[row,col]:.0f}',ha='center',va='center',fontsize=6.5)
    d.set(xticks=range(4),xticklabels=['CRC\nblood','CRC\ntumor','Lung\nblood','Lung\ntumor'],yticks=range(7),
          yticklabels=['Neutrophil','Other myeloid','Epithelial','T/NK','B','Stromal','Other'],title='Source by lineage')
    d.tick_params(axis='both',length=0,pad=3)
    bar=d.inset_axes([0,-.41,1,.06])
    cb=fig.colorbar(im,cax=bar,orientation='horizontal',ticks=[0,20,40,60]);cb.ax.tick_params(length=2,labelsize=6,pad=1);cb.set_label('Median share of increment (%)',size=7,labelpad=2)
    tables['d lineage shares']=full[['cohort','patient','tissue','lineage','share']]
    real=load('phase3/score_bridge/real_tissue_rank_associations.tsv').query('panel=="NeutIFN15" and universe=="assay" and common_patients')
    for ax,ds,rule,gates,names,title in [(e,'GSE111907','all_technical_repeats_averaged',['epithelial','immune','fibroblast','endothelial'],['EpCAM+','CD45+','Fibroblast','Endothelial'],'Intact lung tumor (n = 26)'),
                                        (f,'GSE184398','five_gates',['epithelial','myeloid','Tconv','Treg'],['Tumor gate','Myeloid','Tconv','Treg'],'Viable tumor digest (n = 92)')]:
        rr=real[real.dataset.eq(ds)&real.sample_rule.eq(rule)].set_index('gate').loc[gates]
        assert len(rr)==4
        for j,(_,v) in enumerate(rr.iterrows()):
            ax.errorbar(v.rho,3-j,xerr=[[v.rho-v.rho_bootstrap_025],[v.rho_bootstrap_975-v.rho]],fmt='o',ms=4.7,mfc=COLORS['myeloid'],mec='black',mew=.52,ecolor='black',elinewidth=.85,capsize=2)
        ax.axvline(0,color='#96A1A6',lw=.7,ls=(0,(2,2)));ax.set(xlim=(-.23,1.0),ylim=(-.5,3.5),xticks=[0,.5,1],yticks=[3,2,1,0],yticklabels=names,title=title,xlabel='Bulk–sorted Spearman ρ')
        tables[ds+' correlates']=rr.reset_index()
    recovery=load('phase7/results/reference_recovery_summary.tsv')
    for ax,co in [(g_crc,'CRC'),(g_lung,'NSCLC')]:
        part=recovery[recovery.cohort.eq(co)]
        for rule,color,mark,name in [('other_cancer',COLORS['myeloid'],'s','Other cancer'),('same_cancer_other_patients',COLORS['tumor'],'o','Same cancer')]:
            q=part[part.reference.eq(rule)].set_index('tissue').loc[['blood','tumor']]
            ax.plot([0,1],q.estimated_rho,marker=mark,ms=3,color=color,lw=1,label=name)
        ax.set(xlim=(-.25,1.25),ylim=(-.48,1.08),xticks=[0,1],xticklabels=['Blood','Tumor'],yticks=[-.4,0,.4,.8],title=co+' expression recovery',ylabel='Inferred vs observed (ρ)' if co=='CRC' else '')
    g_crc.legend(fontsize=5.8,loc='lower left',handlelength=1)
    z=load('phase6/results/paired_GSVA_lineage_removal.tsv').query("removed=='Neutrophil'")
    for j,(co,color) in enumerate([('CRC',colors[0]),('NSCLC',colors[1])]):
        v=z[z.cohort.eq(co)].pivot(index='patient',columns='tissue',values='score_loss')[['blood','tumor']]
        xx=np.array([0,1])+(.07*j-.035);g_drop.plot(xx,v.T,color=color,alpha=.3,lw=.55);g_drop.plot(xx,v.median(),color=color,marker='o',ms=3,lw=1.2,label=co)
    g_drop.set(xticks=[0,1],xticklabels=['Blood','Tumor'],xlim=(-.18,1.18),ylabel='Reduction in GSVA score',title='Remove neutrophil RNA')
    g_drop.legend(fontsize=5.8,loc='upper right',handlelength=1)
    tables['g h expression recovery']=recovery
    tables['i GSVA ablation']=z
    export(fig,'Figure_2',tables)

def supplementary1():
    fig,g=grid((2,2),(6.3,4.75),wspace=.48,hspace=.70,left=.13,bottom=.13);a,b,c,d=g.flat
    comp=load('phase1/paired/comparator_panel_sources.tsv').query('denominator=="shared_immune"').rename(columns={'panel':'comparison','neut_fraction':'value'})
    panels=['NeutIFN15','IFNalpha_without_15','IFNgamma6']
    for ax,co in [(a,'CRC'),(b,'NSCLC')]:
        v=comp[comp.cohort.eq(co)]
        groupcompare(ax,v,panels,['NeutIFN-15','IFNα','IFNγ'],'CRC immune cells (n = 11)' if co=='CRC' else 'Lung immune cells (n = 5)','Neutrophil share of\npanel UMIs (%)' if co=='CRC' else '')
        guide(ax,['Blood','Tumor'],colors[:2])
    lineagescatter(c,state,'IFN15_blood','IFN15_tumor','CD66b-enriched cells (n = 17)',(min(state.IFN15_blood.min(),state.IFN15_tumor.min())-.6,max(state.IFN15_blood.max(),state.IFN15_tumor.max())+.7))
    budgets=load('phase1/paired/wu_equal_budget_summary.csv')
    for j,n in enumerate([20,50]):
        for k,mode in enumerate(['equal_cells','equal_cells_and_UMI']):
            r=budgets[budgets.cells_each.eq(n)&budgets['mode'].eq(mode)].iloc[0]; xp=j+(-.13 if k==0 else .13);cc=[COLORS['neut'],'#D5C5AF'][k]
            d.errorbar(xp,r.rho_median,yerr=[[r.rho_median-r.rho_q025],[r.rho_q975-r.rho_median]],fmt='o',ms=5,mfc=cc,mec='black',mew=.5,ecolor='black',capsize=2.5,elinewidth=1)
    d.set(xlim=(-.43,1.43),ylim=(.2,1),yticks=[.2,.4,.6,.8,1],xticks=[0,1],xticklabels=['20 cells\n(n = 17)','50 cells\n(n = 12)'],ylabel='Blood–tumor Spearman ρ',title='Equal sampling budgets')
    guide(d,['Cells','Cells and UMIs'],[COLORS['neut'],'#D5C5AF'],loc='lower left')
    export(fig,'Supplementary_Figure_1',{'ab common immune denominator':comp,'c sorted patient scores':state,'d repeated sampling':budgets})

def supplementary2():
    fig,g=grid((2,2),(6.3,4.75),wspace=.48,hspace=.70,left=.14,bottom=.15);a,b,c,d=g.flat
    parts=[]
    for (ax,ax_control,co) in [(a,c,'CRC'),(b,d,'NSCLC')]:
        v=neut[neut.cohort.eq(co)&neut.tissue.isin(['blood','tumor'])].copy()
        f=v[v.panel.eq('NeutIFN15')]; rows=[]
        for universe,key,field in [('common_assay_genes','Full','lineage_share_of_score_above_zero'),('background_detected_in_every_sample','Detected','lineage_share_of_score_above_zero'),('common_assay_genes','Pooled','neut_share_when_other_lineages_pooled')]:
            z=f[f.universe.eq(universe)][['patient','tissue',field]].rename(columns={field:'value'});z['comparison']=key;rows.append(z)
        zz=pd.concat(rows);zz['cohort']=co
        groupcompare(ax,zz,['Full','Detected','Pooled'],['Common\ngenes','Detected\ngenes','Two\ngroups'],'CRC (n = 11)' if co=='CRC' else 'Lung cancer (n = 5)','Neutrophil share of\nscore increment (%)' if co=='CRC' else '')
        guide(ax,['Blood','Tumor'],colors[:2]);parts.append(zz)
        cc=v[(v.universe=='common_assay_genes')&(v.panel!='NeutIFN15')][['cohort','patient','tissue','panel','lineage_share_of_score_above_zero']].rename(columns={'panel':'comparison','lineage_share_of_score_above_zero':'value'})
        groupcompare(ax_control,cc,['IFNalpha_without_15','IFNgamma6'],['IFNα (85 genes)','IFNγ (6 genes)'],'CRC comparator programs' if co=='CRC' else 'Lung comparator programs','Neutrophil share of\nscore increment (%)' if co=='CRC' else '')
        guide(ax_control,['Blood','Tumor'],colors[:2]);parts.append(cc)
    export(fig,'Supplementary_Figure_2',{'patient contributions':pd.concat(parts,ignore_index=True)})

if __name__=='__main__':
    fig1();figure2();supplementary1();supplementary2()
