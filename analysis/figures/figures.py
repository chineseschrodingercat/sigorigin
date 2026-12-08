"""Render Figures 1 and 5 from the patient-level source tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

root = Path(__file__).resolve().parents[2]
source = root / 'data/figure_source'
out = root / 'manuscript/figures'
blood, tumor, epithelial, myeloid = '#007C76','#BD5940','#BD5940','#426A96'
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,'axes.titleweight':'bold','axes.linewidth':1,'svg.fonttype':'none','xtick.direction':'out','ytick.direction':'out','legend.frameon':False,'figure.facecolor':'white'})

def save(fig,name):
    out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg'):
        fig.savefig(out / f'{name}.{ext}',dpi=600)
    plt.close(fig)

def tag(ax,letter,x=-.19,y=1.09):
    ax.text(x,y,letter,ha='left',va='center',transform=ax.transAxes,fontsize=12,fontweight='bold')

def fig1():
    data=pd.read_excel(source/'Figure_1.xlsx',sheet_name=None)
    df=pd.read_excel(source/'Figure_2.xlsx',sheet_name='d lineage shares')
    df=df.loc[df.groupby(['cohort','patient','tissue']).share.idxmax()]
    df.to_csv(source/'Figure_1a_leading_lineage.tsv',sep='\t',index=False)
    fig=plt.figure(figsize=(7.2,6.0))
    layout=fig.add_gridspec(3,3,height_ratios=[.94,1,1],left=.115,right=.975,top=.94,bottom=.10,wspace=.55,hspace=.86)
    key=fig.add_subplot(layout[0,:]);key.set(xlim=(0,29),ylim=(0,3.2));key.axis('off')
    key.text(-1.24,3.12,'a',fontweight='bold',fontsize=12)
    key.text(0,3.04,'Which cells contribute most to the NeutIFN-15 score?',fontsize=10,fontweight='bold')
    fills={'Neutrophil':blood,'Epithelial':epithelial,'Other myeloid':myeloid}
    for cohort,x0,title in [('CRC',3.5,'Colorectal cancer'),('NSCLC',16.5,'Lung cancer')]:
        g=df[df.cohort.eq(cohort)].pivot(index='patient',columns='tissue',values='lineage').sort_index()
        key.text(x0,2.40,title,fontweight='bold',fontsize=8)
        for row,(site,yy) in enumerate([('blood',1.76),('tumor',1.08)]):
            for j,cell in enumerate(g[site]):
                color=fills[{'epithelial':'Epithelial','myeloid':'Other myeloid'}.get(cell,cell)]
                key.add_patch(Rectangle((x0+j*.86,yy-.23),.68,.46,facecolor=color,edgecolor='white',lw=.45))
    for y,name in [(1.76,'Blood'),(1.08,'Tumor')]:
        key.text(0,y,name,va='center',fontsize=8)
    for j,(name,c) in enumerate(fills.items()):
        x=[3.5,9.8,15.8][j]
        key.scatter(x+.13,.32,s=27,marker='s',color=c)
        key.text(x+.65,.32,name,va='center',fontsize=7.5)
    axes=[fig.add_subplot(layout[r,c]) for r in (1,2) for c in range(3)]
    for ax,l in zip(axes,'bcdefg'):
        tag(ax,l,y=1.18)
    for ax,keyname,names,title in zip(axes[:3],list(data)[:3],[['Blood','Tumor','Adjacent\ncolon'],['Blood','Tumor'],['Blood','Adjacent\nbladder']],['Colorectal cancer (n = 11)','Lung cancer (n = 5)','Bladder cancer (n = 15)']):
        vals=100*data[keyname].iloc[:,1:].to_numpy(); x=np.arange(vals.shape[1])
        ax.plot(x,vals.T,lw=.7,c='#A7B4B8',zorder=1)
        for j,col in enumerate([blood,tumor,'#7A7797'][:len(x)]):
            ax.scatter(np.full(len(vals),j),vals[:,j],s=16,c=col,edgecolors='white',linewidths=.35,zorder=2)
            ax.plot([j-.1,j+.1],[np.median(vals[:,j])]*2,color='black',lw=1.5,zorder=3)
        ax.set(xlim=(-.3,len(x)-.7),ylim=(-2,101),xticks=x,xticklabels=names,yticks=[0,25,50,75,100],title=title)
    axes[0].set_ylabel('Neutrophil share of\npanel transcripts (%)')
    ax=axes[3]
    for j,(group,shape,color) in enumerate([('Observed','o',blood),('RNA matched','s','#E1BF92')]):
        z=data['e median and intervals'].query('quantity==@group').set_index('cohort').loc[['CRC','NSCLC']]
        med=z.median_difference_pp
        ax.errorbar(np.arange(2)+[-.09,.09][j],med,yerr=[med-z.lower_95_percentile_pp,z.upper_95_percentile_pp-med],fmt=shape,color='black',mfc=color,ms=5,lw=1,capsize=2,label=group)
    ax.axhline(0,color='.55',ls=':',lw=.8);ax.set(xlim=(-.38,1.38),ylim=(-33,91),xticks=[0,1],xticklabels=['CRC','NSCLC'],title='RNA composition',ylabel='Blood minus tumor\n(percentage points)')
    ax.legend(loc='upper center',fontsize=6,handlelength=.9,ncol=2,columnspacing=.7)
    patients=data['e individual and fg']
    for ax,cohort in zip(axes[4:],['CRC','NSCLC']):
        z=patients.query('cohort==@cohort')
        x,y=z.blood_IFN15_neut_score,z.tumor_IFN15_neut_score
        ax.plot([2,9.5],[2,9.5],ls=':',c='.55');ax.scatter(x,y,c=blood,edgecolors='black',linewidth=.4)
        ax.text(.05,.86,f'ρ = {spearmanr(x,y).statistic:.2f}',transform=ax.transAxes)
        ax.set(xlim=(2,9.5),ylim=(2,9.5),title=cohort+' neutrophils',xlabel='Blood expression score')
    axes[4].set_ylabel('Tumor expression score')
    save(fig,'Figure_3')

def fig5():
    d=pd.read_csv(source/'IMvigor_348_observed_GSVA.tsv',sep='\t')
    d=d.loc[d.source_response.isin(['CR','PR','SD','PD'])].copy()
    assert d.patient.is_unique and len(d)==298
    yes=d.source_response.isin(['CR','PR']).to_numpy()
    assert yes.sum()==68
    vals=d[['Neut_IFN15','IFNg_6']].to_numpy()
    rng=np.random.default_rng(20261129)
    pos,neg=np.flatnonzero(yes),np.flatnonzero(~yes)
    # With two classes the AUC is the average pairwise win indicator, counting ties as half.
    mult_p=rng.multinomial(len(pos), np.full(len(pos),1/len(pos)),size=5000)
    mult_n=rng.multinomial(len(neg), np.full(len(neg),1/len(neg)),size=5000)
    fig=plt.figure(figsize=(7.05,7.75))
    gs=fig.add_gridspec(3,2,height_ratios=[.89,.99,1.16],left=.14,right=.966,top=.945,bottom=.095,hspace=.83,wspace=.80)
    a,b,c=[fig.add_subplot(g) for g in [gs[0,:],gs[1,0],gs[1,1]]]
    estimates=[]
    for j,(name,reported,color) in enumerate([('NeutIFN-15',.9681,blood),('IFN-γ-6',.5011,myeloid)]):
        delta=vals[pos,j][:,None]-vals[neg,j][None,:]
        wins=(delta>0)+.5*(delta==0)
        boots=np.sum((mult_p@wins)*mult_n,axis=1)/(len(pos)*len(neg))
        auc=roc_auc_score(yes,vals[:,j]);lo,hi=np.quantile(boots,[.025,.975])
        assert abs(auc-wins.mean())<1e-12
        estimates.append([name,reported,auc,lo,hi,len(pos),len(neg)])
        y=1-j
        a.scatter(reported,y+.105,marker='D',s=32,facecolor='white',edgecolor='black',zorder=3)
        a.errorbar(auc,y-.105,xerr=[[auc-lo],[hi-auc]],fmt='o',color=color,capsize=3)
        a.text(reported if j==0 else .523,y+.30,f'{reported:.4f}',ha='center',fontsize=7)
        a.text(auc,y-.40,f'{auc:.3f}',ha='center',fontsize=7)
        fpr,tpr,_=roc_curve(yes,vals[:,j]);b.step(fpr,tpr,where='post',color=color,lw=1.4,label=name)
    pd.DataFrame(estimates,columns=['panel','published_S10','measured_AUC','bootstrap_low','bootstrap_high','responders','nonresponders']).to_csv(source/'Figure_5ab_clinical.tsv',sep='\t',index=False)
    a.set(xlim=(.38,1.04),ylim=(-.60,1.72),yticks=[0,1],yticklabels=['IFN-γ-6','NeutIFN-15'],xlabel='Area under the ROC curve',title='Published estimates and measured whole-tumor scores in IMvigor210')
    a.axvline(.5,color='.5',lw=.9,ls=':');tag(a,'a',-.09)
    a.legend(handles=[Line2D([],[],marker='D',lw=0,mfc='white',mec='black',label='Published (Fig. S10)'),Line2D([],[],marker='o',lw=0,color=blood,label='Measured (95% CI)')],ncol=2,loc='upper center',fontsize=7)
    b.plot([0,1],[0,1],ls=':',color='.5');b.set(xlim=(0,1),ylim=(0,1),title='Measured tumors',xlabel='False-positive rate',ylabel='True-positive rate')
    b.legend(loc='lower right',fontsize=7);tag(b,'b',-.24)
    cmp=pd.read_csv(source/'IMvigor_correlations.tsv',sep='\t').set_index('comparator')
    for y,k in enumerate(['NeuAbundance','ISG_RS_disjoint','ISG_RS']):
        v=cmp.loc[k];x=v.rho_or_difference
        c.errorbar(x,y,xerr=[[x-v.low],[v.high-x]],fmt='o',color=myeloid,capsize=2)
    c.set(xlim=(0,1),ylim=(-.55,2.55),yticks=[0,1,2],yticklabels=['Neutrophil\nabundance','ISG.RS\n(disjoint)','ISG.RS'],title='Tumor score correlations',xlabel='Spearman ρ')
    tag(c,'c',-.35)
    ax=fig.add_subplot(gs[2,:])
    comparison=pd.read_csv(root/'data/clinical_reanalysis/published_vs_measured.tsv',sep='\t')
    pre=comparison[comparison.timepoint.eq('PRE')].reset_index(drop=True)
    assert len(pre)==11
    for j,row in pre.iterrows():
        ax.scatter(j-.12,row.published_Neut_IFN15,s=18,marker='D',facecolor='white',edgecolor='black',zorder=3)
        if pd.notna(row.measured_Neut_IFN15):
            value=row.measured_Neut_IFN15
            ax.errorbar(j+.12,value,yerr=[[value-row.ci_low_Neut_IFN15],[row.ci_high_Neut_IFN15-value]],fmt='o',color=blood,ms=3.5,capsize=2,lw=.9,zorder=3)
    names=pre.study.replace({'Mariathasan':'IMvigor210','Van Allen':'Van Allen'}).tolist()
    ax.set(xlim=(-.55,len(pre)-.45),ylim=(-.035,1.065),yticks=[0,.25,.5,.75,1],xticks=np.arange(len(pre)),xticklabels=names,ylabel='NeutIFN-15 AUC',title='Pretreatment cohorts in the original biomarker study')
    plt.setp(ax.get_xticklabels(),rotation=30,ha='right',fontsize=6.8)
    ax.axhline(.5,ls=':',lw=.8,color='.5')
    tag(ax,'d',-.09)
    save(fig,'Earlier_clinical_layout')

if __name__=='__main__':
    fig1()
    fig5()
