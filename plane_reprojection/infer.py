"""Cache frozen metric depth and camera intrinsics; no source labels enter inference."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sample",type=Path,required=True)
    p.add_argument("--depth-model",type=Path,required=True)
    p.add_argument("--geocalib-weights",type=Path)
    p.add_argument("--intrinsics",type=Path,help="Optional JSON mapping image ID to 3x3 K")
    p.add_argument("--nominal-focal",type=float,help="Explicit fallback: focal/max(width,height); not calibration")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if sum(x is not None for x in [args.geocalib_weights,args.intrinsics,args.nominal_focal])!=1:
        p.error("Choose exactly one calibration source")
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    torch.set_num_threads(args.threads)
    torch.manual_seed(180)
    processor=AutoImageProcessor.from_pretrained(args.depth_model,local_files_only=True,use_fast=False)
    model=AutoModelForDepthEstimation.from_pretrained(args.depth_model,local_files_only=True).eval()
    calibrator=None
    supplied=json.loads(args.intrinsics.read_text()) if args.intrinsics else {}
    if args.geocalib_weights:
        from geocalib import GeoCalib
        calibrator=GeoCalib(weights=str(args.geocalib_weights)).eval()
    rows=[json.loads(l) for l in (args.sample/"manifest.jsonl").read_text().splitlines()]
    cache=args.sample/"depth"
    cache.mkdir(exist_ok=True)
    provenance={"depth_model":str(args.depth_model.resolve()),
                "depth_weights_sha256":file_hash(args.depth_model/"model.safetensors"),
                "model_config":json.loads((args.depth_model/"config.json").read_text()),
                "calibration":"geocalib-pinhole" if calibrator else ("provided" if supplied else "nominal"),
                "calibration_sha256":file_hash(args.geocalib_weights or args.intrinsics) if args.geocalib_weights or args.intrinsics else None,
                "nominal_focal":args.nominal_focal,"torch":torch.__version__,
                "depth_convention":"optical-axis z; metric indoor model", "device":"cpu","threads":args.threads,
                "torch_seed_per_image":180}
    fingerprint=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    for i,row in enumerate(rows):
        if file_hash(args.sample/row["image"]) != row["image_sha256"]:
            raise ValueError(f'image_changed_since_preparation: {row["id"]}')
        target=cache/f'{row["id"]}.npz'
        if target.exists():
            with np.load(target) as old:
                if str(old["fingerprint"])==fingerprint and str(old["image_sha256"])==row["image_sha256"]: continue
        started=time.monotonic()
        torch.manual_seed(180)  # Keep resumed runs identical even if calibration uses random initialization.
        image=Image.open(args.sample/row["image"]).convert("RGB")
        w,h=image.size
        with torch.inference_mode():
            output=model(**processor(images=image,return_tensors="pt"))
            depth=torch.nn.functional.interpolate(output.predicted_depth[:,None],size=(h,w),mode="bicubic",align_corners=False)[0,0].numpy()
        if calibrator:
            tensor=torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()/255
            result=calibrator.calibrate(tensor)
            camera=result["camera"]
            focal=camera.f[0].detach().cpu().numpy()
            center=camera.c[0].detach().cpu().numpy()
            K=np.array([[focal[0],0,center[0]],[0,focal[1],center[1]],[0,0,1.]])
        elif supplied:
            K=np.asarray(supplied[row["id"]],dtype=float)
        else:
            f=args.nominal_focal*max(w,h)
            K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
        if not np.isfinite(depth).all() or not (depth>0).all():
            raise ValueError(f'invalid_depth_prediction: {row["id"]}')
        if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0:
            raise ValueError(f'invalid_camera_prediction: {row["id"]}')
        np.savez_compressed(target,depth=depth.astype("float32"),K=K,
                            fingerprint=fingerprint,image_sha256=row["image_sha256"])
        print(f'{i+1}/{len(rows)} {row["id"]}: {time.monotonic()-started:.1f}s',flush=True)
    (args.sample/"inference.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__": main()
