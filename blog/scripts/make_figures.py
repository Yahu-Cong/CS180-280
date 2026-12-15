# Run from the repo root: python blog/scripts/make_figures.py
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score, roc_curve
OUT='blog/figures/'; R='3d_reconstruction/recon3d/results/'
plt.rcParams.update({'font.family':'Helvetica','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
G=['sd21','sdxl','sd3','dalle3','midjourney']; GL=['SD 2.1','SDXL','SD 3','DALL·E 3','Midjourney']
files={'Six depth statistics':R+'r3d_S_test_scores.csv','Random weights':R+'r3d_R_test_scores.csv','Sonata':R+'r3d_B_test_scores.csv','Concerto-3D':R+'r3d_A_test_scores.csv','Concerto-3D (DAv2)':'colab/results/phase2/dav2_test_scores.csv','Concerto-3D + RGB':R+'r3d_A_rgb_test_scores.csv','AEROBLADE':'baselines/results/aeroblade_test_scores.csv','NPR':'baselines/results/npr_test_scores.csv','DINOv2 (RGB)':R+'r3d_D_test_scores.csv','UnivFD':'baselines/results/univfd_test_scores.csv'}
def per_gen(f):
    d=pd.read_csv(f); r=d[d.source=='real'].score.values
    return [roc_auc_score(np.r_[np.zeros(len(r)),np.ones((d.source==g).sum())],np.r_[r,d[d.source==g].score.values]) for g in G]
rules={'Collinearity':[0.452,0.533,0.507,0.522,0.507],'Object height':[0.511,0.450,0.478,0.426,0.373],'Two-plane line':[0.503,0.476,0.436,0.547,0.492],'Three-plane vertex':[0.421,0.372,0.444,0.367,0.467],'Depth–normal':[0.483,0.473,0.393,0.675,0.581],'Texture (pilot)':[0.510,0.667,0.542,0.707,0.563]}
rows=list(rules.items())+[(k,per_gen(f)) for k,f in files.items()]
M=np.array([v for _,v in rows]); names=[k for k,_ in rows]
cmap=LinearSegmentedColormap.from_list('d',['#D97706','#EEF0F2','#0D9488'])
fig,ax=plt.subplots(figsize=(7.2,6.4))
ax.imshow(M,cmap=cmap,vmin=0,vmax=1,aspect='auto')
for i in range(M.shape[0]):
    for j in range(5):
        v=M[i,j]; ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(v-0.5)>0.33 else '#111')
ax.set_xticks(range(5),GL); ax.xaxis.tick_top(); ax.set_yticks(range(len(names)),names)
for y in (5.5,11.5): ax.axhline(y,color='white',lw=4)
for i,(lab,y) in enumerate([('Hand-written rules',2.5),('3D readout and controls',8.5),('Pixel-based',14.5)]):
    ax.text(5.65,y,lab,rotation=270,va='center',ha='center',fontsize=9,color='#555')
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_xlim(-.5,5.9)
plt.tight_layout(); plt.savefig(OUT+'heatmap_auroc.png',dpi=150,facecolor='white'); plt.close()

# ROC
fig,ax=plt.subplots(figsize=(5.4,4.6))
sty=[('Concerto-3D','#0D9488',2.6,'-'),('Sonata','#0D9488',1.4,'--'),('Random weights','#D97706',1.6,'-'),('Six depth statistics','#C0392B',1.6,'-'),('DINOv2 (RGB)','#2E75B6',1.6,'-')]
for k,c,lw,ls in sty:
    d=pd.read_csv(files[k]); y=(d.source!='real').astype(int); fpr,tpr,_=roc_curve(y,d.score)
    ax.plot(fpr,tpr,color=c,lw=lw,ls=ls,label=k)
dn=pd.read_csv('depth_normal/results/scores_all.csv'); dn=dn[dn.split=='test']; fpr,tpr,_=roc_curve(dn.label,dn['mean']); ax.plot(fpr,tpr,color='#8A929B',lw=1.4,label='Depth–normal rule')
ax.plot([0,1],[0,1],color='#BBB',lw=1,ls=':')
ax.set_xlabel('False-positive rate (real photos flagged)'); ax.set_ylabel('True-positive rate (fakes caught)')
ax.legend(frameon=False,fontsize=9,loc='lower right'); ax.set_xlim(0,1); ax.set_ylim(0,1.01)
plt.tight_layout(); plt.savefig(OUT+'roc.png',dpi=150,facecolor='white'); plt.close()

# score distributions
d=pd.read_csv(files['Concerto-3D'])
fig,axs=plt.subplots(5,1,figsize=(6.2,5.6),sharex=True)
bins=np.linspace(-8,10,55); r=d[d.source=='real'].score
for ax,g,gl in zip(axs,G,GL):
    ax.hist(r,bins=bins,density=True,color='#2E75B6',alpha=.55,label='Real')
    ax.hist(d[d.source==g].score,bins=bins,density=True,color='#C0392B',alpha=.55,label='Generated')
    ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.text(-7.8,ax.get_ylim()[1]*.75,gl,fontsize=10)
    ax.axvline(0,color='#999',lw=.8,ls=':')
axs[0].legend(frameon=False,fontsize=9,loc='upper right'); axs[-1].set_xlabel('Concerto-3D score (higher = more likely generated)')
plt.tight_layout(); plt.savefig(OUT+'score_hist.png',dpi=150,facecolor='white'); plt.close()
print('ok')
