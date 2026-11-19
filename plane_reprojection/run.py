"""Score annotated images and save inspectable RGB/depth overlays."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .geometry import Settings, score_edge, settings_dict
from .dataset import digest


def sharpness(image):
    gray=np.asarray(image.convert("L"),dtype=float)/255
    lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
    return float(np.log1p(1000*np.mean(lap**2)))


def draw_line(draw,line,size,fill):
    a,b,c=line;w,h=size
    if abs(b)>abs(a): endpoints=[(0,-c/b),(w-1,-(a*(w-1)+c)/b)]
    else: endpoints=[(-c/a,0),(-(b*(h-1)+c)/a,h-1)]
    draw.line(endpoints,fill=fill,width=2)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sample",type=Path,required=True)
    p.add_argument("--annotations",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--focal-scale",type=float,default=1.,help="Sensitivity analysis only; holds depth fixed")
    p.add_argument("--gap",type=float,default=5.)
    args=p.parse_args()
    settings=replace(Settings(),edge_gap_pixels=args.gap)
    rows=[json.loads(l) for l in (args.sample/"manifest.jsonl").read_text().splitlines()]
    annotations={a["id"]:a for a in json.loads(args.annotations.read_text())}
    if set(annotations)!={r["id"] for r in rows}: raise ValueError("annotation_ids_do_not_match_sample")
    if any(a["status"] not in ["eligible","ineligible"] for a in annotations.values()):
        raise ValueError("annotation_incomplete")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"overlays").mkdir(exist_ok=True)
    results=[]
    for row in rows:
        annotation=annotations[row["id"]]
        image=Image.open(args.sample/row["image"]).convert("RGB")
        if digest(args.sample/row["image"])!=row["image_sha256"]:
            raise ValueError(f'image_changed_since_preparation: {row["id"]}')
        result={**row,"annotation_status":annotation["status"],"reason":annotation.get("reason",""),
                "image_sharpness":sharpness(image),"status":"insufficient_structure","score":None,"edges":[]}
        if annotation["status"]=="eligible":
            if not annotation["edges"]: raise ValueError("eligible_image_has_no_edges")
            with np.load(args.sample/"depth"/f'{row["id"]}.npz') as cache:
                depth,K=cache["depth"],cache["K"].copy()
                if str(cache["image_sha256"])!=row["image_sha256"]:
                    raise ValueError(f'stale_depth_cache: {row["id"]}')
            if depth.shape!=(image.height,image.width):
                raise ValueError("depth_image_size_mismatch")
            K[0,0]*=args.focal_scale;K[1,1]*=args.focal_scale
            result["K"]=K.tolist()
            result["depth_range"]=[float(np.nanmin(depth)),float(np.nanmax(depth))]
            result["status"]="quality_rejected"
            canvas=image.copy();draw=ImageDraw.Draw(canvas)
            for ann in annotation["edges"]:
                for poly in ann["regions"]: draw.polygon([tuple(p) for p in poly],outline="cyan",width=2)
                draw.line([tuple(x) for x in ann["edge"]],fill="lime",width=3)
                try:
                    scored={"status":"ok",**score_edge(depth,K,ann,settings)}
                    draw_line(draw,scored["predicted_line"],image.size,"red")
                except ValueError as exc:
                    scored={"status":"rejected","reason":str(exc)}
                result["edges"].append(scored)
            scores=[e["score"] for e in result["edges"] if e["status"]=="ok"]
            if scores: result.update(status="ok",score=float(np.median(scores)))
            valid=depth[np.isfinite(depth)&(depth>0)]
            lo,hi=np.percentile(valid,[2,98])
            depth_image=Image.fromarray(np.uint8(np.clip((depth-lo)/max(hi-lo,1e-6),0,1)*255)).convert("RGB")
            panel=Image.new("RGB",(image.width*2,image.height+24),"white")
            panel.paste(canvas,(0,0));panel.paste(depth_image,(image.width,0))
            ImageDraw.Draw(panel).text((5,image.height+5),f'{row["id"]} | {result["status"]} | score={result["score"]}',fill="black")
            panel.save(args.output/"overlays"/f'{row["id"]}.jpg',quality=95)
        results.append(result)
    (args.output/"scores.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in results))
    (args.output/"settings.json").write_text(json.dumps({**settings_dict(settings),"focal_scale":args.focal_scale,
        "annotations_sha256":digest(args.annotations),"manifest_sha256":digest(args.sample/"manifest.jsonl"),
        "aggregate":"median of valid edges", "higher_score":"more likely generated"},indent=2)+"\n")
    print(f'Scored {sum(r["status"]=="ok" for r in results)}/{len(results)} images.')


if __name__=="__main__": main()
