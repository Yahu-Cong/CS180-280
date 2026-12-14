"""Turn raw generator outputs into dataset-format images.

Same processing as every existing image in the dataset (copied from select_and_prepare.py):
convert to RGB, centre-crop to a square, resize to 256 x 256 (Lanczos), save as JPEG quality 95.

Usage:  python process_image.py RAW_DIR OUT_DIR GEN_NAME
  RAW_DIR holds raw images named <caption_group>_<instance>.<ext>  (e.g. c0005_0.png)
  OUT_DIR gets test/<caption_group>/<GEN_NAME>_<instance>.jpg and a native_sizes.csv
"""
import csv, os, sys
from PIL import Image

SIZE, QUALITY = 256, 95


def process(im):
    im = im.convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((l, t, l + s, t + s)).resize((SIZE, SIZE), Image.LANCZOS)


if __name__ == "__main__":
    raw, out, gen = sys.argv[1:4]
    rows = []
    for f in sorted(os.listdir(raw)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        group, inst = stem.rsplit("_", 1)
        im = Image.open(os.path.join(raw, f))
        rows.append((f"{group}_{gen}_{inst}", im.width, im.height))
        d = os.path.join(out, "test", group)
        os.makedirs(d, exist_ok=True)
        process(im).save(os.path.join(d, f"{gen}_{inst}.jpg"), "JPEG", quality=QUALITY)
    with open(os.path.join(out, "native_sizes.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id", "native_width", "native_height"]); w.writerows(rows)
    print(len(rows), "images processed")
