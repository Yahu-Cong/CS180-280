# Generating extra test images from unseen generators

## Goal
Test whether our detectors still work on a **generator they have never seen**, while keeping the **same image distribution** (the COCOAI indoor captions). You generate new images from the COCOAI **test captions** with one or more new generators. We then score them with the already-trained detectors, with no retraining, against the existing real test photographs. (Alex's separate benchmark changes both the distribution and the generators; this version changes only the generator.)

## What you need
- `test_captions.csv` (in this folder): 221 rows, columns `image_base` (e.g. `c0005_0`), `caption_group`, `instance`, `caption`. One image to generate per row.
- `process_image.py` (in this folder): turns raw outputs into dataset-format images.
- Google Drive folder `cocoai_indoor_train_val_test` (images are not in the repo). You only need it to look at the existing images and file layout: `test/<caption_group>/<source>_<instance>.jpg`, for example `test/c0005/sd3_0.jpg`.

## 1. Pick the generators
- Use generators that are **not** in the dataset. The dataset already has SD 2.1, SDXL, SD3, DALL·E 3 and Midjourney v6, so do not use these or fine-tunes of them.
- Examples: Flux, SD 1.5, Adobe Firefly, Imagen. One generator is enough; two or three is better. Prefer ones with different architectures.
- Write down for each: exact model and version, how you accessed it (API or local weights), and the date.

## 2. Generate
- Generate **one image for every row** of `test_captions.csv`, so **221 images per generator**.
- Use the caption **exactly as written**. Do not rewrite it or add style words or a negative prompt.
- Use the generator's default settings and its native output size. Do not upscale. Fix one seed (or record each seed), and record steps, guidance and resolution.
- No cherry-picking: take the first output. Regenerate only if the call fails or the generator refuses.
- Save raw outputs, unmodified, as `<caption_group>_<instance>.png` (or `.jpg`), for example `c0005_0.png`, in one folder per generator.

## 3. Convert to dataset format
```
python process_image.py RAW_DIR OUT_DIR GEN_NAME
```
For example `python process_image.py raw/flux out flux`. This applies the same steps used for every existing image (RGB, centre-crop to square, resize to 256 × 256 with Lanczos, JPEG quality 95) and writes `OUT_DIR/test/<caption_group>/<GEN_NAME>_<instance>.jpg` plus `native_sizes.csv` (native width and height per image). Use a short lowercase `GEN_NAME` with no underscores (`flux`, `sd15`, `firefly`). Keep the raw images too.

## 4. Check
- Exactly 221 files per generator, all 256 × 256, no file missing for any row of `test_captions.csv`.
- Look at about 20 random images per generator: they should be indoor scenes matching the caption. Do not remove poor ones; just note how many look wrong.
- Note the native resolution of each generator. Our dataset has a known confound from the resize ratio ([DATASET_CONFOUNDS.md](../DATASET_CONFOUNDS.md)), so we need it to interpret the results.

## 5. Hand off
Put one folder per generator on the team Google Drive: the 256 × 256 images, `native_sizes.csv`, and a short `generators.md` with the model, version, access, date, seed and settings. Do not add images to the git repo. Then message Yahu with the generator names and counts.
