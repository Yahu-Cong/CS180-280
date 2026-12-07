"""Generate dataset images from the COCOAI test captions using Flux [schnell] via Replicate.

Usage:
  python3 generate_flux.py CAPTIONS_CSV RAW_OUT_DIR LOG_CSV [--limit N] [--start-row N]

Reads REPLICATE_API_TOKEN from the environment. Uses only default model
settings besides the prompt, per the project's unseen_generators instructions:
no cherry-picking, no rewritten prompts, no upscaling, default resolution.
"""
import csv
import os
import sys
import time
import urllib.request
import urllib.error
import json

MODEL = "black-forest-labs/flux-schnell"
API_URL = f"https://api.replicate.com/v1/models/{MODEL}/predictions"


def api_request(token, payload, prefer_wait=60):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(API_URL, data=data, method="POST")
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")
    req.add_header("Prefer", f"wait={prefer_wait}")
    req.add_header("User-Agent", "cs180-unseen-generators/1.0")
    with urllib.request.urlopen(req, timeout=prefer_wait + 10) as resp:
        return json.loads(resp.read())


def poll_prediction(token, get_url, timeout=120):
    req = urllib.request.Request(get_url)
    req.add_header("Authorization", f"Bearer {token}")
    start = time.time()
    while time.time() - start < timeout:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read())
        if body["status"] in ("succeeded", "failed", "canceled"):
            return body
        time.sleep(1.5)
    raise TimeoutError("prediction did not finish in time")


def extract_seed(logs):
    if not logs:
        return None
    for line in logs.splitlines():
        if "Using seed:" in line:
            try:
                return int(line.strip().split("Using seed:")[-1].strip())
            except ValueError:
                return None
    return None


def download(url, dest_path):
    urllib.request.urlretrieve(url, dest_path)


def main():
    captions_csv, raw_out, log_csv = sys.argv[1:4]
    limit = None
    start_row = 0
    args = sys.argv[4:]
    i = 0
    while i < len(args):
        if args[i] == "--limit":
            limit = int(args[i + 1]); i += 2
        elif args[i] == "--start-row":
            start_row = int(args[i + 1]); i += 2
        else:
            i += 1

    token = os.environ.get("REPLICATE_API_TOKEN")
    if not token:
        print("REPLICATE_API_TOKEN not set", file=sys.stderr)
        sys.exit(1)

    os.makedirs(raw_out, exist_ok=True)

    with open(captions_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    rows = rows[start_row:]
    if limit is not None:
        rows = rows[:limit]

    log_exists = os.path.exists(log_csv)
    log_f = open(log_csv, "a", newline="")
    log_w = csv.writer(log_f)
    if not log_exists:
        log_w.writerow(["image_base", "caption_group", "instance", "caption",
                         "status", "seed", "output_format", "width", "height",
                         "predict_time_s", "prediction_id", "error"])

    done = 0
    for row_idx, row in enumerate(rows, start=start_row):
        image_base = row["image_base"]
        group = row["caption_group"]
        inst = row["instance"]
        caption = row["caption"]

        dest_ext = "webp"
        # Explicit seed (recorded, deterministic per row) and explicit
        # output_format (webp, the model's own literal default) so the
        # format/seed are known without depending on parsing logs or URLs.
        img_seed = 100000 + row_idx  # deterministic, stable across reruns
        status, seed, fmt, w, h, predict_time, pred_id, err = (
            "error", img_seed, dest_ext, None, None, None, None, "")
        try:
            resp = api_request(token, {"input": {
                "prompt": caption,
                "seed": img_seed,
                "output_format": dest_ext,
            }})
            pred_id = resp.get("id")
            if resp.get("status") not in ("succeeded", "failed", "canceled"):
                resp = poll_prediction(token, resp["urls"]["get"])

            status = resp["status"]
            if status != "succeeded":
                err = json.dumps(resp.get("error"))
            else:
                output = resp["output"]
                out_url = output[0] if isinstance(output, list) else output
                dest_path = os.path.join(raw_out, f"{group}_{inst}.{dest_ext}")
                download(out_url, dest_path)
                predict_time = resp.get("metrics", {}).get("predict_time")
                try:
                    from PIL import Image
                    with Image.open(dest_path) as im:
                        w, h = im.size
                except Exception:
                    pass
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:300]}"
        except Exception as e:
            err = str(e)

        log_w.writerow([image_base, group, inst, caption, status, seed, fmt,
                         w, h, predict_time, pred_id, err])
        log_f.flush()
        done += 1
        print(f"[{done}/{len(rows)}] {image_base}: {status}" + (f" ({err})" if err else ""))

    log_f.close()


if __name__ == "__main__":
    main()
