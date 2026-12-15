import numpy as np, sys
sys.path.insert(0,'.')
from render_pc import rot  # render_pc.py sits next to this file
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def render(npz, yaw, pitch, size=420, sp=3):
    d=np.load(npz); P=d['points'].reshape(-1,3); m=d['mask'].reshape(-1).astype(bool); C=d['rgb'].reshape(-1,3)
    P,C=P[m],C[m]; keep=P[:,2]<np.percentile(P[:,2],98); P,C=P[keep],C[keep]
    Q=(P-np.median(P,0))@rot(yaw,pitch).T; ext=np.percentile(np.abs(Q[:,:2]),99.5)*1.1
    u=((Q[:,0]/ext)*.5+.5)*(size-1); v=((Q[:,1]/ext)*.5+.5)*(size-1)
    img=np.full((size,size,3),255,np.uint8); o=np.argsort(-Q[:,2])
    for du in range(sp):
        for dv in range(sp):
            img[np.clip(v[o].astype(int)+dv,0,size-1),np.clip(u[o].astype(int)+du,0,size-1)]=C[o]
    return img
rows=[(a,b) for a,b in zip(sys.argv[2::2],sys.argv[3::2])]
fig,ax=plt.subplots(len(rows),3,figsize=(9,3.1*len(rows)))
for i,(npz,lab) in enumerate(rows):
    d=np.load(npz)
    for j,(im,t) in enumerate([(d['rgb'],'Image'),(render(npz,50,-25),'Point cloud, turned 50°'),(render(npz,0,75),'Point cloud, seen from above')]):
        ax[i,j].imshow(im); ax[i,j].set_xticks([]); ax[i,j].set_yticks([])
        for s in ax[i,j].spines.values(): s.set_visible(False)
        if i==0: ax[i,j].set_title(t,fontsize=11)
    ax[i,0].set_ylabel(lab,fontsize=11)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=130,facecolor='white')
