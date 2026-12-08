from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from figure_style import style,save,label,COLORS,ROOT
style()
out=ROOT/'phase7/results'
d=pd.read_csv(out/'lineage_resource_patients.tsv',sep='\t').query("tissue=='tumor'")
summary=pd.read_csv(out/'lineage_resource_summary.tsv',sep='\t')
s=pd.read_csv(out/'IFN_source_gene_summary.tsv',sep='\t')
genes=pd.read_csv(out/'NeutIFN15_partition.tsv',sep='\t')
names=['NeutIFN-15','Neutrophil abundance']+[f'Monocyte/macrophage S{j:02}' for j in range(1,10)]+[f'Fibroblast S{j:02}' for j in range(1,9)]
disp=['NeutIFN-15','Neutrophil abundance']+[f'Mono./mac. S{j:02}' for j in range(1,10)]+[f'Fibroblast S{j:02}' for j in range(1,9)]
lineages=['Neutrophil','myeloid','epithelial','T_NK','B','stroma','other']
mapping=['Neut.','Myeloid','Epith.','T/NK','B','Stroma','Other']
fig=plt.figure(figsize=(7.08,7.55));grid=fig.add_gridspec(2,2,height_ratios=[1.62,1],left=.197,right=.968,top=.948,bottom=.115,hspace=.61,wspace=.47)
a,b,c,e=[fig.add_subplot(grid[i,j]) for i in range(2) for j in range(2)]
cm=LinearSegmentedColormap.from_list('contribution',['#faf9f4','#bcdbd4','#5da49f','#12585b'])
for k,(ax,co) in enumerate([(a,'CRC'),(b,'NSCLC')]):
 frame=d[d.cohort.eq(co)].groupby(['signature','lineage']).score_share.median().unstack().reindex(index=names,columns=lineages)
 im=ax.imshow(100*frame.to_numpy(),aspect='auto',vmin=0,vmax=75,cmap=cm,interpolation='nearest',origin='upper')
 ax.set(xticks=np.arange(7),yticks=np.arange(len(names)),yticklabels=disp if k==0 else [],title=('CRC (11 tumors)' if k==0 else 'NSCLC (5 tumors)'))
 ax.set_xticklabels(mapping,rotation=42,ha='right',rotation_mode='anchor');ax.tick_params(axis='both',length=0,labelsize=6.2)
 for y in [1.5,10.5]:ax.axhline(y,color='white',lw=1.25)
 for j,n in enumerate(names):
  parent=summary.loc[summary.signature==n,'annotated_parent'].iloc[0]
  ax.scatter(lineages.index(parent),j,marker='s',facecolor='none',edgecolor='#151515',linewidth=.65,s=22)
bar=fig.add_axes([.706,.465,.248,.010]);cb=fig.colorbar(im,cax=bar,orientation='horizontal',ticks=[0,25,50,75]);cb.set_label('Median score contribution (%)',fontsize=6.4,labelpad=1);cb.ax.tick_params(labelsize=5.8,length=2,pad=1)
v=s.pivot(index='gene',columns='cohort',values='Neutrophil')*100;v=v.dropna()
candidate=s[(s.cohort=='CRC')&s.pass_rule].gene.tolist()
c.scatter(v.CRC,v.NSCLC,s=7,color='#b7c8c8',edgecolors='none')
c.scatter(v.loc[candidate].CRC,v.loc[candidate].NSCLC,s=17,color=COLORS['tumor'],label='CRC candidates',linewidths=.35,edgecolors='black')
c.axhline(50,ls=':',c='.45',lw=.7);c.axvline(50,ls=':',c='.45',lw=.7)
c.set(xlim=(-4,104),ylim=(-4,104),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100],xlabel='CRC neutrophil share (%)',ylabel='NSCLC neutrophil share (%)',title='Individual interferon genes');c.legend(fontsize=6,loc='upper right',handlelength=.8)
qs=s[s.gene.isin(candidate)].pivot(index='gene',columns='cohort',values='Neutrophil').sort_values('CRC')*100
for j,(g,row) in enumerate(qs.iterrows()):
 e.plot([row.NSCLC,row.CRC],[j,j],color='.75',lw=.7);e.scatter(row.CRC,j,color=COLORS['tumor'],s=13,marker='o');e.scatter(row.NSCLC,j,color=COLORS['myeloid'],s=13,marker='s')
e.scatter([],[],color=COLORS['tumor'],s=13,label='CRC');e.scatter([],[],color=COLORS['myeloid'],s=13,marker='s',label='NSCLC')
e.set(yticks=range(len(qs)),yticklabels=qs.index,xlim=(-4,104),ylim=(-.55,len(qs)+.8),xlabel='Median neutrophil share (%)',title='CRC-selected genes');e.axvline(50,ls=':',c='.4',lw=.7);e.legend(fontsize=6,loc='upper left',ncol=2,handlelength=.6,columnspacing=1)
for ax,k in zip([a,b,c,e],'abcd'):label(ax,k,x=-.10,y=1.045)
save(fig,'Figure_6');plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(7.15,6.5));fig.subplots_adjust(left=.155,right=.972,top=.944,bottom=.11,hspace=.72,wspace=.66)
aa,bb,cc,dd=axes.ravel()
nb=pd.read_csv(out/'group_NB_control.tsv',sep='\t')
for ax,k,name,col in [(aa,'observed_bulk_AUC','Measured patient scores',COLORS['myeloid']),(bb,'simulated_bulk_AUC','Group-generated bulk scores',COLORS['tumor'])]:
 null=nb[nb.label_draw>0][k]
 ax.hist(null,bins=np.linspace(.1,.9,25),color=col,alpha=.78,edgecolor='white',linewidth=.35)
 ax.axvline(nb[k][0],color='black',lw=1,ls='--',label='Observed labels');ax.set(xlabel='Response-oriented AUC',ylabel='Permutations',xlim=(.1,.9),title=name);ax.legend(fontsize=6,loc='upper left',handlelength=1)
gg=genes.sort_values('balanced_difference').reset_index(drop=True)
for i,row in gg.iterrows():
 cc.plot([100*row.NSCLC_difference,100*row.CRC_difference],[i,i],color='.72',lw=.6);cc.scatter(row.CRC_difference*100,i,s=10,c=COLORS['tumor']);cc.scatter(row.NSCLC_difference*100,i,s=10,c=COLORS['myeloid'],marker='s')
cc.set(yticks=np.arange(len(gg)),yticklabels=gg.gene,xticks=[-100,-50,0,50,100],xlim=(-105,105),ylim=(-.6,len(gg)-.4),xlabel='Epithelial minus myeloid share (pp)',title='Source contrasts across cancers');cc.tick_params(axis='y',labelsize=5.7,length=2);cc.axvline(0,c='.45',ls=':',lw=.7)
for lab,col,m in [('CRC',COLORS['tumor'],'o'),('NSCLC',COLORS['myeloid'],'s')]:cc.scatter([],[],s=10,c=col,marker=m,label=lab)
cc.legend(loc='lower right',fontsize=5.6,ncol=2,handlelength=.6,borderaxespad=0)
cf=pd.read_csv(out/'JAVELIN_partition_models.tsv',sep='\t').query("marker=='Neut_IFN15'").set_index('comparator')
sel=['both_GSVA','ISGRS_z_only','IFNGGS_z_only','both_z'];y=np.arange(4)[::-1]
for j,k in enumerate(sel):
 r=cf.loc[k];dd.errorbar(r.ratio,y[j],xerr=[[r.ratio-r.lower],[r.upper-r.ratio]],fmt='o',color=COLORS['myeloid'],ms=4,capsize=2)
dd.axvline(1,ls=':',c='.5',lw=.7);dd.set(xscale='log',xlim=(.32,1.8),yticks=y,yticklabels=['Both GSVA','ISG.RS mean','IFNG.GS mean','Both means'],xticks=[.4,.6,1,1.5],xlabel='Ratio of PFS hazard ratios',title='JAVELIN · comparator scale');dd.set_xticklabels(['0.4','0.6','1','1.5']);dd.xaxis.set_minor_locator(mpl.ticker.NullLocator())
for ax,k in zip(axes.ravel(),'abcd'):label(ax,k,x=-.13,y=1.06)
save(fig,'Supplementary_Figure_6');plt.close(fig)
