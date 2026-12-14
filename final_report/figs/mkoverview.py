import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from pathlib import Path
FIGURES = Path(__file__).resolve().parent
SAMPLE = FIGURES.parents[2] / "dataset" / "test" / "c0005"
W,H=3.45,4.38
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off")
NAVY="#1c3f5b"; GREY="#eef1f4"; BLUE="#dbe8f5"; GREEN="#d5ebe3"; ORANGE="#fbe3d3"
def box(x,y,w,h,t,fc=GREY,fs=6.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.06",fc=fc,ec="#555",lw=.7))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,linespacing=1.15)
def arr(a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=7,lw=.8,color="#444",shrinkA=0,shrinkB=0))
examples = [
    ("real", "Real photograph"), ("sd21", "SD 2.1"), ("sdxl", "SDXL"),
    ("sd3", "SD 3"), ("dalle3", "DALL\N{MIDDLE DOT}E 3"), ("midjourney", "Midjourney v6"),
]
tile_size = 0.96
for index, (source, label) in enumerate(examples):
    row, column = divmod(index, 3)
    center_x = (column + 0.5) * W / 3
    x = center_x - tile_size / 2
    y = 2.08 + (1 - row) * 1.16
    with Image.open(SAMPLE / f"{source}_0.jpg") as photo:
        ax.imshow(photo, extent=(x, x + tile_size, y, y + tile_size), zorder=2)
    ax.add_patch(plt.Rectangle((x, y), tile_size, tile_size, fill=False, ec="#555", lw=.7, zorder=3))
    ax.text(center_x, y + tile_size + 0.09, label, ha="center", va="center", fontsize=6.6)
ax.set_xlim(0,W); ax.set_ylim(0,H)
# path 1
ax.text(0.05,1.90,"Path 1: hand-written rules",fontsize=7.2,fontweight="bold",color=NAVY,va="center")
box(0.05,1.35,3.35,0.47,"Five rule families give six scores\nEdge continuation, object height, normals, texture\nTwo-plane line and three-plane vertex reprojection")
ax.text(1.725,1.14,"Test AUROC 0.414 to 0.521 (FLUX 0.381 to 0.503)",ha="center",va="center",fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.25",fc=ORANGE,ec="#555",lw=.7))
# path 2
ax.text(0.05,0.97,"Path 2: learned 3D classifier",fontsize=7.2,fontweight="bold",color=NAVY,va="center")
xs=[0.05,0.92,1.79,2.66]; w=0.72
labs=["2D\nimage","3D point\ncloud","Point\nembeddings","Linear\nclassifier"]
for x,l,f in zip(xs,labs,[GREY,GREY,BLUE,GREEN]): box(x,0.42,w,0.42,l,fc=f)
for a,b in zip(xs[:-1],xs[1:]): arr((a+w+0.01,0.63),(b-0.01,0.63))
ax.text(1.725,0.16,"AUROC 0.888 (0.774 on hold-out set)",ha="center",va="center",fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.25",fc=ORANGE,ec="#555",lw=.7))
fig.savefig(FIGURES / "overview.pdf")
