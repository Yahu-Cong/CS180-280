"""Download verification, metadata audit, and reproducible caption-group sampling."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageOps

REPOSITORY = "Rajarshi-Roy-research/Defactify_Image_Dataset"
REVISION = "1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0"
SOURCES = ["real", "sd21", "sdxl", "sd3", "dalle3", "midjourney6"]
INDOOR = re.compile(r"\b(kitchen|bathroom|bedroom|living room|dining room|office|hallway)\b", re.I)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, download=False):
    tree_path = root/"remote_tree.json"
    if not tree_path.exists():
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl","-L","--fail","--retry","3", "-o",str(tree_path),
                        f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}?recursive=true&expand=false"],check=True)
    tree = json.loads(tree_path.read_text())
    records = []
    for item in tree:
        if not item["path"].endswith(".parquet"): continue
        path = root/item["path"]
        partial = Path(str(path)+".part")
        if not path.exists() and partial.exists() and partial.stat().st_size == item["size"]:
            partial.rename(path)
        if download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl","-L","--fail","--retry","3","-C","-","-o",str(partial),
                            f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{item['path']}?download=true"],check=True)
            partial.rename(path)
        exists = path.exists()
        actual_hash = digest(path) if exists and path.stat().st_size == item["size"] else None
        ok = actual_hash == item["lfs"]["oid"]
        records.append({"file":item["path"], "expected_bytes":item["size"],
                        "actual_bytes":path.stat().st_size if exists else 0,
                        "sha256":actual_hash,"expected_sha256":item["lfs"]["oid"],"verified":ok})
        print(item["path"], "verified" if ok else "MISSING/INVALID", flush=True)
    result={"repository":REPOSITORY,"revision":REVISION,"complete":all(r["verified"] for r in records),
            "files":records,"total_bytes":sum(r["actual_bytes"] for r in records)}
    (root/"download_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def metadata(root):
    import pyarrow.parquet as pq
    rows=[]
    for path in sorted((root/"data").glob("*.parquet")):
        split=path.name.split("-")[0]
        table=pq.read_table(path,columns=["Caption","Label_A","Label_B"])
        for index,r in enumerate(table.to_pylist()):
            caption=" ".join(r["Caption"].split())
            rows.append({"shard":path.name,"row":index,"split":split,"caption":caption,
                         "caption_id":hashlib.sha256(caption.encode()).hexdigest()[:16],
                         "label":r["Label_A"],"source":SOURCES[r["Label_B"]]})
    return rows


def audit(root, output):
    import pyarrow.parquet as pq
    rows=metadata(root)
    counts=Counter((r["split"],r["source"]) for r in rows)
    captions={split:{r["caption_id"] for r in rows if r["split"]==split} for split in ["train","validation","test"]}
    result={"records":len(rows),"by_split_source":{f"{s}/{m}":n for (s,m),n in sorted(counts.items())},
            "unique_captions":{s:len(c) for s,c in captions.items()},
            "caption_overlap":{f"{a}/{b}":len(captions[a]&captions[b]) for a,b in [("train","validation"),("train","test"),("validation","test")]},
            "indoor_records_train_validation":sum(r["split"]!="test" and bool(INDOOR.search(r["caption"])) for r in rows),
            "indoor_regex":INDOOR.pattern}
    dimensions=defaultdict(Counter)
    for path in sorted((root/"data").glob("*.parquet")):
        batch=next(pq.ParquetFile(path).iter_batches(batch_size=24,columns=["Image","Label_B"]))
        for r in batch.to_pylist():
            image=Image.open(io.BytesIO(r["Image"]["bytes"]))
            dimensions[SOURCES[r["Label_B"]]][f"{image.width}x{image.height}"]+=1
    result["native_dimensions_first24_per_shard"]={s:dict(c) for s,c in dimensions.items()}
    result["label_inconsistencies"]=sum(r["label"]!=int(r["source"]!="real") for r in rows)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def prepare(root, output, groups=8, seed=180, size=256):
    import pyarrow.parquet as pq
    required=[f"train-{i:05d}-of-00007.parquet" for i in range(7)]+[f"validation-{i:05d}-of-00002.parquet" for i in range(2)]
    if any(not (root/"data"/name).exists() for name in required):
        raise ValueError("download_all_train_validation_shards_before_sampling")
    rows=metadata(root)
    candidates=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r["split"]!="test" and INDOOR.search(r["caption"]):
            candidates[r["caption_id"]][r["source"]].append(r)
    eligible=sorted(c for c,g in candidates.items() if len(g)==6)
    if len(eligible)<groups: raise ValueError("not_enough_complete_caption_groups")
    rng=np.random.default_rng(seed)
    chosen=rng.choice(eligible,groups,replace=False)
    selected=[]
    for caption_id in chosen:
        for source in SOURCES:
            r=dict(sorted(candidates[caption_id][source],key=lambda x:(x["split"],x["shard"],x["row"]))[0])
            r["id"]=hashlib.sha256(f'{r["shard"]}:{r["row"]}:{seed}'.encode()).hexdigest()[:12]
            selected.append(r)
    selected.sort(key=lambda r:r["id"])
    output.mkdir(parents=True,exist_ok=True)
    (output/"images").mkdir(exist_ok=True)
    by_shard=defaultdict(list)
    for r in selected: by_shard[r["shard"]].append(r)
    for shard,items in by_shard.items():
        wanted={r["row"]:r for r in items}
        row_offset=0
        for batch in pq.ParquetFile(root/"data"/shard).iter_batches(batch_size=128,columns=["Image"]):
            for j,item in enumerate(batch.column(0).to_pylist()):
                if row_offset+j not in wanted: continue
                r=wanted[row_offset+j]
                image=Image.open(io.BytesIO(item["bytes"])).convert("RGB")
                r["original_size"]=list(image.size)
                image=ImageOps.fit(image,(size,size),method=Image.Resampling.LANCZOS)
                r["image"]=f'images/{r["id"]}.jpg'
                image.save(output/r["image"],quality=95)
                r["image_sha256"]=digest(output/r["image"])
            row_offset+=len(batch)
    (output/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))
    # Keep source labels out of the annotation template and contact sheets.
    template=[{"id":r["id"],"status":"pending","reason":"","edges":[]} for r in selected]
    (output/"annotation_template.json").write_text(json.dumps(template,indent=2)+"\n")
    for start in range(0,len(selected),12):
        sheet=Image.new("RGB",(size*4,(size+24)*3),"white")
        draw=ImageDraw.Draw(sheet)
        for k,r in enumerate(selected[start:start+12]):
            x,y=(k%4)*size,(k//4)*(size+24)
            sheet.paste(Image.open(output/r["image"]),(x,y))
            draw.text((x+5,y+size+5),r["id"],fill="black")
        sheet.save(output/f"blind_contact_{start//12+1}.jpg",quality=95)
    (output/"sampling.json").write_text(json.dumps({"seed":seed,"groups":groups,"size":size,
        "eligible_caption_groups":len(eligible),"indoor_regex":INDOOR.pattern,"splits":["train","validation"],
        "revision":REVISION,"selection":"uniform caption sampling; one stable row per source; no image-based filtering"},indent=2)+"\n")
    print(f"Prepared {len(selected)} blinded images from {groups} caption groups.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["download","verify","audit","prepare"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--groups",type=int,default=8)
    p.add_argument("--seed",type=int,default=180)
    args=p.parse_args()
    if args.action in ["download","verify"]:
        result=verify(args.root,args.action=="download")
        if not result["complete"]: raise SystemExit(1)
    elif args.action=="audit": audit(args.root,args.output)
    else: prepare(args.root,args.output,args.groups,args.seed)


if __name__=="__main__": main()
