"""Clinical measurement figure and trial sensitivity figure. Run from any directory."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

from figure_style import style, label, save, COLORS, ROOT


BUILD=ROOT/'phase7'; SOURCE=BUILD/'source_data'; QA=BUILD/'qa'/'fig5'
P4=ROOT/'phase4'/'clinical'/'results'; P3=ROOT/'phase3'/'clinical'/'results'
P2=ROOT/'phase2'/'clinical'/'results'; P1=ROOT/'phase1'/'clinical'/'results'; P0=ROOT/'phase0'/'clinical'/'results'
PANEL_NAMES={'NeutIFN15':'NeutIFN-15','IFNalpha':'IFN-α response','IFNg6':'IFN-γ-6','NeuAbundance':'Neutrophil markers'}
MODS=list(PANEL_NAMES)
SIG_COLOR=COLORS['accent']; DARK=COLORS['ink']; PALE=COLORS['gray']


def write_source(data,stem):
    SOURCE.mkdir(exist_ok=True);data.to_csv(SOURCE/(stem+'.tsv'),sep='\t',index=False,float_format='%.15g')


def interval(ax,y,x,lo,hi,color,marker='o',size=3.8,filled=True):
    ax.errorbar([x],[y],xerr=[[x-lo],[hi-x]],fmt=marker,linestyle='none',
                color=color,ecolor=color,linewidth=.85,capsize=1.7,capthick=.7,
                markerfacecolor=color if filled else 'white',markeredgecolor=color,markeredgewidth=.8,
                markersize=size,zorder=3)


def marker_handle(color,shape,name,filled=True):
    return Line2D([],[],label=name,color=color,marker=shape,linestyle='none',
                  markerfacecolor=color if filled else 'white',markeredgewidth=.8,markersize=4)


def key(ax,entries):
    ax.legend(handles=[marker_handle(*e) for e in entries],loc='upper left',ncol=2,fontsize=6.2,
              handlelength=.85,handletextpad=.32,columnspacing=.9,borderpad=0,borderaxespad=.45)


def header(ax,title,number):
    ax.set_title(title,loc='left',pad=5)
    label(ax,number,x=-.17,y=1.035)


def audit_save(fig,axes,name):
    QA.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    save(fig,name)
    # The disposable PDF uses the exact print layout for the text/collision audit.
    fig.savefig(QA/(name+'_proof.pdf'),dpi=600)
    plt.close(fig)


def plot_main():
    fig,axs=plt.subplots(3,2,figsize=(7.13,7.4))
    fig.subplots_adjust(left=.168,right=.975,top=.95,bottom=.085,wspace=.81,hspace=.81)
    a,b,c,d,e,f=axs.flat
    crc=pd.read_csv(P3/'CRC_baseline_clinical_22.csv').query('stage in ["II","III"]').copy()
    li=pd.read_csv(P3/'CRC_baseline_lineage_sources.csv');li=li[li.ID.isin(crc.ID)].copy();li['source_percent']=li.source_fraction_full*100
    categories=[('T','T cells','T'),('Epi','Epithelium','epithelial'),('B','B cells','B'),('Other_myeloid','Other myeloid','myeloid'),('Stromal','Stroma','stromal'),('ILC','ILCs','gray'),('Neutrophil','Neutrophils','neut')]
    li['median_source_percent']=li.groupby('lineage').source_percent.transform('median');li=li.merge(crc[['ID','pCR','MMR']],on='ID',validate='many_to_one')
    patient_ids=sorted(crc.ID);offsets=np.linspace(-.19,.19,len(patient_ids))[(7*np.arange(len(patient_ids)))%len(patient_ids)]
    li['display_offset']=li.ID.map(dict(zip(patient_ids,offsets)))
    write_source(li,'Figure_5a')
    for i,(name,title,color_key) in enumerate(categories):
        g=li[li.lineage.eq(name)].sort_values('ID');y=len(categories)-1-i
        # Fixed patient offsets clarify ties and carry no biological information.
        a.scatter(g.source_percent,y+g.display_offset,s=8,marker='o',color=COLORS[color_key],alpha=.70,linewidth=0,zorder=2)
        a.plot([g.source_percent.median()]*2,[y-.28,y+.28],color=DARK,linewidth=1.25,zorder=3)
    a.set(ylim=(-.58,len(categories)-.43),xlim=(-2.5,83),yticks=list(reversed(range(len(categories)))),
          yticklabels=[k[1] for k in categories],xticks=[0,20,40,60,80],xlabel='Share of captured panel RNA (%)')
    header(a,'Colorectal tumors (n = 19)','a')


    new=ROOT/'phase7/results'
    base=ROOT/'phase6/results'
    pat=pd.read_csv(base/'CRC_GSVA_removal.tsv',sep='\t')
    x=pat['all'].rank();y=pat.removed.rank();b.plot([1,19],[1,19],ls=':',color='.55',lw=.8)
    for val,name,col in [(True,'pCR',COLORS['blood']),(False,'Residual disease',COLORS['tumor'])]:
        ok=pat.pCR.eq(val);b.scatter(x[ok],y[ok],s=15,c=col,label=name,edgecolors='white',linewidths=.3)
    b.set(xlim=(0,20),ylim=(0,20),xticks=[1,5,10,15,19],yticks=[1,5,10,15,19],xlabel='All-cell GSVA rank',ylabel='Rank after removal')
    b.legend(fontsize=6,loc='upper left',handlelength=1);header(b,'CRC · remove captured neutrophils','b')
    auc=json.loads((base/'IMvigor210_auc.json').read_text())
    for j,(k,n) in enumerate([('Neut_IFN15','NeutIFN-15'),('IFNg_6','IFN-γ-6'),('ISG_RS','ISG.RS'),('IFNG_GS','IFNG.GS')]):
        v=auc['auc'][k];lo,hi=auc['95ci'][k];interval(c,3-j,v,lo,hi,SIG_COLOR if j==0 else COLORS['myeloid'])
    c.axvline(.5,color='.55',lw=.8,ls=':');c.set(yticks=[3,2,1,0],yticklabels=['NeutIFN-15','IFN-γ-6','ISG.RS','IFNG.GS'],xlim=(.415,.725),ylim=(-.55,3.55),xticks=[.45,.5,.55,.6,.65,.7],xlabel='Objective response AUC')
    header(c,'IMvigor210 · measured tumors','c')
    cp=pd.read_csv(new/'IMvigor_correlations.tsv',sep='\t').set_index('comparator')
    for j,k in enumerate(['ISG_RS','ISG_RS_disjoint','NeuAbundance']):
        row=cp.loc[k];interval(d,2-j,row.rho_or_difference,row.low,row.high,COLORS['myeloid'] if j<2 else COLORS['neut'])
    d.set(yticks=[2,1,0],yticklabels=['ISG.RS','ISG.RS, disjoint','Neutrophil markers'],xlim=(-.04,1.03),ylim=(-.55,2.55),xticks=[0,.25,.5,.75,1],xlabel='Correlation with NeutIFN-15 (ρ)')
    header(d,'IMvigor210 · signature agreement','d')
    cond=pd.read_csv(new/'IMvigor_partition_tests.tsv',sep='\t')
    modes=['GSVA','disjoint_refs','CRC_partition']
    for off,(k,n,col,m) in enumerate([('unique_epithelial','Epithelial-leaning',COLORS['epithelial'],'o'),('unique_myeloid','Myeloid-leaning',COLORS['myeloid'],'s')]):
        v=cond[cond.comparison.eq(k)].set_index('method').loc[modes,'LR']
        e.scatter(v,[2+.14-.28*off,1+.14-.28*off,.14-.28*off],s=19,marker=m,c=col,label=n)
    e.set(yticks=[2,1,0],yticklabels=['Benci GSVA','Disjoint controls','CRC partition'],xlabel='Conditional likelihood-ratio χ²',xlim=(-.3,max(8,cond.query("comparison=='unique_epithelial' and method!='metagene'").LR.max()+1)),ylim=(-.6,3.2))
    e.legend(loc='upper center',fontsize=5.7,ncol=2,handlelength=.7,columnspacing=.7);header(e,'IMvigor210 · residual association','e')
    cf=pd.read_csv(base/'JAVELIN_GSVA_interactions.tsv',sep='\t')
    for j,row in cf.iterrows():interval(f,3-j,row.HR,row.lower,row.upper,SIG_COLOR if j==0 else COLORS['myeloid'])
    f.axvline(1,color='.55',lw=.8,ls=':');f.set(xscale='log',xlim=(.34,2.05),ylim=(-.55,3.55),yticks=[3,2,1,0],yticklabels=['Alone','Three references','Benci GSVA','Benci metagenes'],xlabel='Ratio of PFS hazard ratios')
    f.xaxis.set_major_locator(FixedLocator([.4,.6,1,1.5,2]));f.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'));f.xaxis.set_minor_locator(NullLocator());header(f,'JAVELIN · treatment interaction','f')
    audit_save(fig,axs,'Figure_5')

def plot_two_auc(ax,data,orders,styles,legend_names,lower=0):
    ax.axvline(.5,ymax=.83,color=COLORS['line'],linestyle=(0,(3,3)),linewidth=.75,zorder=1)
    for j,group in enumerate(orders):
        for k,(colour,marker,filled) in enumerate(styles):
            rows=data[(data.group==group)&data.series.eq(legend_names[k])]
            assert len(rows)==1,(group,legend_names[k]);r=rows.iloc[0]
            off=(len(styles)-1-2*k)*.118
            interval(ax,len(orders)-1-j+off,r.effect,r.low,r.high,colour,marker=marker,size=3.35,filled=filled)
    ax.set(xlim=(lower-.015,1.025),ylim=(-.56,len(orders)+.18),yticks=list(reversed(range(len(orders)))),yticklabels=orders,
           xticks=[0,.25,.5,.75,1],xlabel='Area under the ROC curve')
    key(ax,[(colour,marker,legend,filled) for (colour,marker,filled),legend in zip(styles,legend_names)])


def auc_frame(data,group_col,series_col,est,low,hi):
    data=data.copy();data['group']=data[group_col];data['series']=data[series_col];data['effect']=data[est];data['low']=data[low];data['high']=data[hi]
    return data


def draw_supplementary():
    fig,axs=plt.subplots(3,2,figsize=(180/25.4,180/25.4));fig.subplots_adjust(left=.170,right=.975,top=.945,bottom=.080,wspace=.54,hspace=.60)
    a,b,c,d,e,f=axs.flat; names=list(PANEL_NAMES.values()); blue=SIG_COLOR; rust=COLORS['tumor']; grey=PALE
    ns=pd.read_csv(P4/'Aiba_case_scores_and_endpoint.csv').query('scope=="all_submitted"').copy()
    ns['whole_blood_rank']=ns.blood_NeutIFN15.rank();ns['tumor_rank']=ns.tumor_NeutIFN15.rank()
    write_source(ns[['ID','histology','blood_NeutIFN15','tumor_NeutIFN15','whole_blood_rank','tumor_rank','PFS6']],'Supplementary_Figure_5a')
    for hist,code,shape in [('LUAD',SIG_COLOR,'o'),('LUSC',COLORS['tumor'],'^')]:
        sub=ns[ns.histology.eq(hist)];a.scatter(sub.whole_blood_rank,sub.tumor_rank,color=code,marker=shape,s=16,linewidth=.35,edgecolor='white',zorder=3)
    a.plot([1,28],[1,28],linestyle=(0,(3,3)),color=COLORS['line'],linewidth=.75,zorder=1)
    a.set(xlim=(-.4,29.5),ylim=(-.4,29.5),xticks=[1,10,20,28],yticks=[1,10,20,28],
          xlabel='Whole-blood NeutIFN-15 rank',ylabel='Tumor NeutIFN-15 rank')
    a.legend(handles=[marker_handle(SIG_COLOR,'o','Adenocarcinoma'),marker_handle(COLORS['tumor'],'^','Squamous')],
             loc='upper left',ncol=1,fontsize=6.2,handlelength=.85,handletextpad=.35,labelspacing=.3,borderpad=0,borderaxespad=.48)
    a.text(.965,.045,'ρ = 0.498',transform=a.transAxes,ha='right',va='bottom',fontsize=7)
    header(a,'NSCLC · paired samples (n = 28)','a')

    corr=pd.read_csv(P4/'PRIMERO_scores_vs_measured_neutrophils.csv').query('subset=="all_available_ANC"').set_index('marker').loc[MODS].reset_index()
    write_source(corr,'Supplementary_Figure_5b')
    b.axvline(0,color=COLORS['line'],linestyle=(0,(3,3)),linewidth=.75,zorder=0)
    for j,row in corr.iterrows():
        colour=SIG_COLOR if row.marker=='NeutIFN15' else COLORS['neut'] if row.marker=='NeuAbundance' else PALE
        interval(b,3-j,row.rho,row.low,row.high,colour,size=4.1)
    b.set(xlim=(-.50,.85),ylim=(-.58,3.55),yticks=[3,2,1,0],yticklabels=list(PANEL_NAMES.values()),
          xticks=[-.4,0,.4,.8],xlabel='Correlation with measured ANC (ρ)')
    header(b,'PRIMERO · whole blood (n = 45)','b')

    z=pd.read_csv(ROOT/'phase7/results/CRC_donor_restoration.tsv',sep='\t')
    z=z[z.restored_RNA_fraction<=.1].copy();x=100*z.restored_RNA_fraction
    c.fill_between(x,z.AUC_q025,z.AUC_q975,color='#CADDE1',linewidth=0)
    c.plot(x,z.AUC_median,'o-',color=COLORS['blood'],ms=3,lw=1)
    c.axhline(z.baseline_AUC.iloc[0],color='.40',ls=':',lw=.8)
    c.set(xlim=(-.4,10.4),ylim=(.55,.95),xlabel='Added neutrophil RNA (%)',ylabel='Pathological response AUC')
    header(c,'CRC · restore donor RNA','c')

    u=json.loads((ROOT/'lanes/capture/imvigor210_results.json').read_text('utf8'))['objective_response_CR_PR']
    records=[{'group':'IMvigor210\nAtezolizumab','series':show,'n':298,'responders':68,'effect':u['auc'][m],'low':u['95ci'][m][0],'high':u['95ci'][m][1]}
             for m,show in [('Neut_IFN15','NeutIFN-15'),('IFNg_6','IFN-γ-6')]]
    arms={'sunitinib':'IMmotion150\nSunitinib','atezo':'IMmotion150\nAtezolizumab','atezo_bev':'IMmotion150\nAtezo + bev'}
    r=pd.read_csv(P0/'ORR_AUC_by_arm.csv').query('score in ["NeutIFN15","IFNg6"]')
    for _,v in r.iterrows():records.append({'group':arms[v.arm],'series':PANEL_NAMES[v.score],'n':v.n,'responders':v.responders,'effect':v.AUC,'low':v.AUC_low,'high':v.AUC_high})
    rows=pd.DataFrame(records);write_source(rows,'Supplementary_Figure_5d')
    plot_two_auc(d,rows,['IMvigor210\nAtezolizumab',*arms.values()],[(blue,'o',True),(grey,'s',False)],['NeutIFN-15','IFN-γ-6']); header(d,'Urothelial and renal cancer · response','d')

    records=[];imp=pd.read_csv(P0/'PFS_effects.csv').query('score=="NeutIFN15" and contrast=="ratio_of_slopes_to_sunitinib"')
    for _,v in imp.iterrows():
        records.append({'group':{'atezo':'IMmotion150\nAtezolizumab','atezo_bev':'IMmotion150\nAtezo + bev'}[v.arm],
             'series':'Single score' if v.model=='standalone' else 'With reference scores','n':263,'events':164,'effect':v.HR,'low':v.HR_low,'high':v.HR_high})
    jav=pd.read_csv(P1/'PFS_effects.csv').query('marker=="NeutIFN15" and estimate_for=="combination_vs_sunitinib" and model in ["standalone","adjusted_for_reference_slopes"]')
    for _,v in jav.iterrows(): records.append({'group':'JAVELIN Renal 101\nAvel + axi','series':'Single score' if v.model=='standalone' else 'With reference scores','n':v.n,'events':v.events,'effect':v.HR,'low':v.low,'high':v.high})
    rows=pd.DataFrame(records);write_source(rows,'Supplementary_Figure_5e');groups=list(dict.fromkeys(rows.group));e.axvline(1,ymax=.83,ls='--',color=COLORS['line'],lw=.75,zorder=0)
    for i,g in enumerate(groups):
        for j,(mod,clr,marker,filled) in enumerate([('Single score',blue,'o',True),('With reference scores',grey,'s',False)]):
            rr=rows[(rows.group==g)&(rows.series==mod)].iloc[0]; interval(e,2-i+(.12 if j==0 else -.12),rr.effect,rr.low,rr.high,clr,marker,size=3.4,filled=filled)
    e.set(xscale='log',xlim=(.26,3.5),ylim=(-.6,3.30),yticks=[2,1,0],yticklabels=groups,xlabel='Ratio of PFS hazard ratios')
    e.xaxis.set_major_locator(FixedLocator([.3,.5,1,2,3]));e.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'));e.xaxis.set_minor_locator(NullLocator())
    key(e,[(blue,'o','Single score',True),(grey,'s','With references',False)]);header(e,'Renal cancer · regimen interaction','e')

    breast=pd.read_csv(P2/'pCR_effects.csv'); mapping={'one_marker_NeutIFN15':'Full cohort','same_platform_GPL20078':'Same platform','same_platform_and_linear_batch':'Same platform\nand correction','joint_6_of_6_IFNg':'With IFN and\nabundance'}
    records=[]
    for scope,g in mapping.items():
        rr=breast[(breast.scope==scope)&(breast.estimate=='OR_ratio_pembro_vs_chemotherapy')].iloc[0]
        records.append({'group':g,'n':int(rr.n),'effect':rr.OR,'low':rr.low,'high':rr.high})
    rr=pd.read_csv(P2/'ACRIN_exclusion_result.csv').iloc[0];records.insert(3,{'group':'Exclude known\nhistorical controls','n':int(rr.n),'effect':rr.OR_ratio,'low':rr.low,'high':rr.high})
    rows=pd.DataFrame(records);write_source(rows,'Supplementary_Figure_5f');f.axvline(1,ls='--',color=COLORS['line'],lw=.75,zorder=0)
    for j,v in rows.iterrows():interval(f,len(rows)-1-j,v.effect,v.low,v.high,blue if j==0 else grey,size=3.6)
    f.set(xscale='log',xlim=(.065,13),ylim=(-.65,4.60),yticks=list(reversed(range(len(rows)))),yticklabels=rows.group.tolist(),xlabel='Ratio of pCR odds ratios')
    f.xaxis.set_major_locator(FixedLocator([.1,.3,1,3,10]));f.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'));f.xaxis.set_minor_locator(NullLocator());header(f,'I-SPY2 · pembrolizumab interaction','f')
    audit_save(fig,axs,'Supplementary_Figure_5')


if __name__=='__main__':
    style();plot_main();draw_supplementary()
