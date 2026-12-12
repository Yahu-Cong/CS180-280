import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
D="/Users/yahucong/Desktop/UCB/COMPSCI 280/Final Project /dataset/cocoai_indoor_train_val_test/test/c0005/"
W,H=3.45,3.15
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off")
NAVY="#1c3f5b"; GREY="#eef1f4"; BLUE="#dbe8f5"; GREEN="#d5ebe3"; ORANGE="#fbe3d3"
def box(x,y,w,h,t,fc=GREY,fs=6.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.06",fc=fc,ec="#555",lw=.7))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,linespacing=1.15)
def arr(a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=7,lw=.8,color="#444",shrinkA=0,shrinkB=0))
for i,(n,lab,x) in enumerate([("real_0","Real photograph",0.55),("sdxl_0","Generated image",1.95)]):
    im=Image.open(D+n+".jpg"); y=2.08
    ax.imshow(im,extent=(x,x+0.9,y,y+0.9),aspect="auto",zorder=2)
    ax.add_patch(plt.Rectangle((x,y),0.9,0.9,fill=False,ec="#555",lw=.7,zorder=3))
    ax.text(x+0.45,y+0.99,lab,ha="center",va="center",fontsize=6.6)
ax.set_xlim(0,W); ax.set_ylim(0,H)
arr((1.725,2.2),(1.725,2.0)) if False else None
ax.plot([0.9,2.55],[1.98,1.98],color="#444",lw=.8) if False else None
# path 1
ax.text(0.05,1.90,"Path 1: hand-written rules",fontsize=7.2,fontweight="bold",color=NAVY,va="center")
box(0.05,1.42,3.35,0.38,"Five geometric rules (edges, heights, corners, normals, texture)",fs=6.2)
ax.text(1.725,1.24,"AUROC 0.45 to 0.52 (0.38 to 0.51 on hold-out set)",ha="center",va="center",fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.25",fc=ORANGE,ec="#555",lw=.7))
# path 2
ax.text(0.05,0.97,"Path 2: learned 3D classifier",fontsize=7.2,fontweight="bold",color=NAVY,va="center")
xs=[0.05,0.92,1.79,2.66]; w=0.72
labs=["2D\nimage","3D point\ncloud","Point\nembeddings","Linear\nclassifier"]
for x,l,f in zip(xs,labs,[GREY,GREY,BLUE,GREEN]): box(x,0.42,w,0.42,l,fc=f)
for a,b in zip(xs[:-1],xs[1:]): arr((a+w+0.01,0.63),(b-0.01,0.63))
ax.text(1.725,0.16,"AUROC 0.888 (0.774 on hold-out set)",ha="center",va="center",fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.25",fc=ORANGE,ec="#555",lw=.7))
fig.savefig("figs/overview.pdf")
