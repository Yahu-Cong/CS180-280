import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Patch
R="/Users/yahucong/Desktop/UCB/COMPSCI 280/Final Project /CS180-280/3d_reconstruction/recon3d/results/"
rows=[("S","Six depth statistics\n(scene size only)",0.5118,"#9a9a9a"),
      ("R","Same network,\nrandom weights",0.6847,"#9a9a9a"),
      ("B","Sonata\n(3D-only pretraining)",0.748,"#0072B2"),
      ("A","Concerto-3D\n(geometry only)",0.7738,"#0072B2"),
      ("DA2","Depth Anything V2\n+ Concerto",0.796,"#0072B2"),
      ("D","DINOv2 on RGB\n(2D reference)",0.9593,"#D55E00")]
fig,ax=plt.subplots(figsize=(3.45,2.5)); h=.6
for i,(k,l,f,c) in enumerate(rows):
    if k=="DA2":
        class D: auroc,lo,hi=0.8844,0.8578,0.9087
        d=D
    else:
        d=pd.read_csv(R+f"r3d_{k}_test.csv"); d=d[d.generator=="pooled"].iloc[0]
    y=len(rows)-1-i
    ax.barh(y,d.auroc,h,color=c,xerr=[[d.auroc-d.lo],[d.hi-d.auroc]],error_kw=dict(lw=.8,capsize=1.5))
    ax.text(d.hi+.012,y,f"{d.auroc:.3f}",va="center",fontsize=6.5)
ax.axvline(.5,ls="--",c="k",lw=.8); ax.text(.51,-.55,"chance",ha="left",fontsize=6)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows][::-1],fontsize=7)
ax.set_xlim(0,1.12); ax.set_ylim(-.6,len(rows)-.3); ax.set_xlabel("AUROC (test: 95% CI over caption groups)",fontsize=7); ax.tick_params(axis="x",labelsize=7)
for s in("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("figs/controls.pdf")
