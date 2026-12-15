# Run from the repo root: python blog/scripts/make_gallery.py <path to coco_indoor_trainval/images>
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.family':'Helvetica','font.size':9})
import sys
I = sys.argv[1].rstrip('/') + '/'  # path to coco_indoor_trainval/images
d=pd.read_csv('3d_reconstruction/recon3d/results/r3d_A_test_scores.csv')
GL={'sd21':'SD 2.1','sdxl':'SDXL','sd3':'SD 3','dalle3':'DALL·E 3','midjourney':'Midjourney','real':'Real'}
fake=d[d.source!='real']; real=d[d.source=='real']
top_f=fake.sort_values('score').groupby('source').tail(1).sort_values('score',ascending=False)
rows=[('Most confident: generated',top_f),('Most confident: real',real.nsmallest(5,'score')),('Missed: generated, scored as real',fake.nsmallest(5,'score')),('False alarms: real, scored as generated',real.nlargest(5,'score'))]
fig,ax=plt.subplots(4,5,figsize=(9,8.4))
for i,(t,df) in enumerate(rows):
    for j,(_,r) in enumerate(df.iterrows()):
        a=ax[i,j]; a.imshow(Image.open(f"{I}{r.source}/{r.caption_group}_{int(r.instance)}.jpg")); a.set_xticks([]); a.set_yticks([])
        [s.set_visible(False) for s in a.spines.values()]
        a.set_xlabel(f"{GL[r.source]} · {r.score:+.1f}",fontsize=9)
    ax[i,0].set_title(t,loc='left',fontsize=10.5,fontweight='bold',x=0)
plt.tight_layout(h_pad=1.6); plt.savefig('blog/figures/gallery.png',dpi=130,facecolor='white')
for t,df in rows: print(t, list(zip(df.caption_group,df.source,df.score.round(1))))
