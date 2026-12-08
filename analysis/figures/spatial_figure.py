"""Add the two independent whole-panel spatial comparisons to the spatial figure (Fig. 5 of the article)."""
from io import BytesIO
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from copy import deepcopy
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[2]
source=root/'data/spatial_validation/results'
old=root/'legacy/phase7/figures'
if not old.is_dir():old=root/'phase6/figures'
if not old.is_dir():old=root/'data/figure_source/original_artwork'
out=root/'manuscript/figures'
plt.rcParams.update({'font.family':'Arial','font.size':7,'svg.fonttype':'none','axes.linewidth':1,'axes.titleweight':'bold','axes.titlesize':8})
s=pd.read_csv(source/'visium_section_summary.tsv',sep='\t').query('category=="epithelial singlet"').set_index('patient')
g=pd.read_csv(source/'geomx_patient_summary.tsv',sep='\t').pivot(index='patient',columns='mask',values='genes_detected_in_at_least_one_region')
fig,axes=plt.subplots(1,2,figsize=(7.12,1.85))
fig.subplots_adjust(left=.105,right=.973,top=.78,bottom=.28,wspace=.40)
a,b=axes
for j,patient in enumerate(s.index):
    v=100*s.loc[patient,['share_xenium4','share_other11','share_panel15']].astype(float)
    a.plot(np.arange(3),v,marker=['s','o','^'][j],ms=3.3,lw=1,color=['#426A96','#00837B','#BD5940'][j],label=patient.replace('CRC',''))
a.set(xticks=[0,1,2],xticklabels=['Xenium 4','Other 11','All 15'],xlim=(-.3,2.3),ylim=(0,73),ylabel='Panel counts in\nepithelial bins (%)',title='Visium HD · colorectal tumors')
a.legend(ncol=3,loc='lower center',frameon=False,fontsize=6,handlelength=1,handletextpad=.3,columnspacing=.6)
xx=np.arange(len(g))
for offset,mask,color,marker in [(-.12,'PanCK+','#BD5940','o'),(.12,'PanCK−','#426A96','s')]:
    col=mask if mask in g else 'PanCK-'
    b.scatter(xx+offset,g[col],color=color,marker=marker,s=11,label=mask,zorder=3)
b.set(ylim=(12.8,15.65),xticks=xx,xticklabels=[str(i+1) for i in xx],yticks=[13,14,15],xlabel='Patient',ylabel='Genes above LOQ\nin ≥1 segment',title='GeoMx · colorectal tumors')
b.legend(loc='lower center',ncol=2,frameon=False,fontsize=6)
for ax,l in zip(axes,'ef'):
    ax.text(-.225,1.10,l,transform=ax.transAxes,fontsize=10,fontweight='bold')
svg, png=BytesIO(),BytesIO()
fig.savefig(svg,format='svg',dpi=600,metadata={'Date':None})
fig.savefig(png,format='png',dpi=600)
plt.close(fig)
# Prefix identifiers in the added artwork, so its clipPaths and font markers remain local.
append=svg.getvalue().decode()
for identifier in re.findall(r'\bid="([^"]+)"',append):
    append=append.replace('id="'+identifier+'"','id="append_'+identifier+'"').replace('#'+identifier+'"','#append_'+identifier+'"').replace('#'+identifier+')','#append_'+identifier+')')
from lxml import etree
base=etree.parse(str(old/'Figure_3.svg')).getroot()
block=etree.fromstring(append.encode())
width,height=map(float,base.get('viewBox').split()[2:])
bw,bh=map(float,block.get('viewBox').split()[2:])
extra=bh*width/bw
group=etree.SubElement(base,'{http://www.w3.org/2000/svg}g',transform=f'translate(0,{height}) scale({width/bw})')
for child in block:group.append(deepcopy(child))
base.set('height',f'{height+extra:.4f}pt');base.set('viewBox',f'0 0 {width} {height+extra:.4f}')
etree.ElementTree(base).write(str(out/'Figure_5.svg'),encoding='utf-8',xml_declaration=True)
top=Image.open(old/'Figure_3.png').convert('RGB')
bottom=Image.open(png).convert('RGB')
if bottom.width!=top.width:bottom=bottom.resize((top.width,round(bottom.height*top.width/bottom.width)),Image.Resampling.LANCZOS)
final=Image.new('RGB',(top.width,top.height+bottom.height),'white')
final.paste(top,(0,0));final.paste(bottom,(0,top.height));final.save(out/'Figure_5.png',dpi=(600,600))

