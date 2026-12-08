"""Within-field, perinuclear measurements from the public, display-rendered Figure 7."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image
from scipy.ndimage import gaussian_filter, shift as move, distance_transform_edt
from scipy.stats import spearmanr
from skimage.filters import threshold_otsu
from skimage.feature import peak_local_max
from skimage.registration import phase_cross_correlation
from skimage.transform import resize

B=Path(__file__).resolve().parent
S,O=B/'sources',B/'results'
fig=pymupdf.open(S/'larc_paper.pdf')
native=fig.extract_image(fig[12].get_images()[0][0])
f=S/('larc_Fig7_native.'+native['ext'])
f.write_bytes(native['image'])
im=np.asarray(Image.open(f).convert('RGB'),dtype=float)
assert im.shape==(2469,2011,3)
fields={
    'a_pre_RT':[(31,317,345,576),(350,317,664,576)],
    'b_post_RT':[(1018,320,1327,576),(1332,320,1647,576)],
    'c_npCR':[(31,919,345,1187),(348,919,662,1187)],
    'd_pCR':[(1021,922,1334,1187),(1340,922,1654,1187)]
}
pd.DataFrame([dict(field=k,CD66b_box=' '.join(map(str,bs[0])),ISG15_box=' '.join(map(str,bs[1]))) for k,bs in fields.items()]).to_csv(O/'larc_image_crops.tsv',sep='\t',index=False)
out=[]; measurements=[]
for name,(box1,box2) in fields.items():
    def crop(box):
        x,y,r,b=box
        return im[y:b,x:r]
    cd=crop(box1)
    isg=resize(crop(box2),cd.shape,preserve_range=True,anti_aliasing=True)
    # The shared blue DAPI image, independent of the amber and green target readouts.
    shift,_,_=phase_cross_correlation(gaussian_filter(cd[:,:,2],1),gaussian_filter(isg[:,:,2],1),upsample_factor=10,normalization=None)
    isg=move(isg,(*shift,0),order=1,mode='nearest')
    dapi=gaussian_filter(cd[:,:,2],3)
    check=spearmanr(cd[16:-16,16:-16,2].ravel(),isg[16:-16,16:-16,2].ravel()).statistic
    centers=peak_local_max(dapi,min_distance=9,threshold_abs=threshold_otsu(dapi),exclude_border=17)
    nuclei=np.zeros(cd.shape[:2],int)
    for i,(y,x) in enumerate(centers,1):
        nuclei[y,x]=i
    distances, index=distance_transform_edt(nuclei==0, return_indices=True)
    closest=nuclei[index[0],index[1]]
    # Chromatic readouts limit contributions of the shared blue nuclear counterstain.
    amber=np.maximum(cd[:,:,0]-cd[:,:,2],0)
    green=np.maximum(isg[:,:,1]-isg[:,:,0],0)
    for radius in (7,11,15):
        for idx,(y,x) in enumerate(centers,1):
            mask=(closest==idx) & (distances<=radius)
            measurements.append(dict(field=name,radius_px=radius,nucleus=idx,x=int(x),y=int(y),
                                    area_px=int(mask.sum()),CD66b_display=amber[mask].mean(),ISG15_display=green[mask].mean()))
        tab=pd.DataFrame(measurements)
        sub=tab[(tab.field==name)&(tab.radius_px==radius)].sort_values('CD66b_display')
        q=max(1,len(sub)//4)
        high=sub.iloc[-q:].ISG15_display.median()
        low=sub.iloc[:q].ISG15_display.median()
        rho=spearmanr(sub.CD66b_display,sub.ISG15_display).statistic
        out.append(dict(field=name,radius_px=radius,n_nuclei=len(sub),n_each_quartile=q,dapi_rho=check,
                       shift_y_px=shift[0],shift_x_px=shift[1],rho=rho,ISG15_high_CD66b=high,ISG15_low_CD66b=low,
                       ISG15_difference=high-low,ISG15_field_median=sub.ISG15_display.median()))
pd.DataFrame(measurements).to_csv(O/'larc_perinuclear_display_readouts.tsv',sep='\t',index=False)
summary=pd.DataFrame(out)
summary.to_csv(O/'larc_fields.tsv',sep='\t',index=False)
print(summary[summary.radius_px==11].to_string(index=False))
