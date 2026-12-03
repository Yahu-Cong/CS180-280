# Can tile grids help detect AI-generated images?

We tested whether a tile pattern looks less regular after we correct for perspective using an estimated floor or wall angle. On the same 450 test images, the two published image detectors ranked real and generated images more accurately than any of our lattice variants.

## Results

**Real accuracy** is the percentage of real photos correctly called real. **Fake accuracy** is the percentage of generated images correctly called fake. Both use a generated-image score **above 0.50** to call an image fake. **AUROC** measures how well the scores rank generated images above real photos across thresholds. Chance ranking gives an AUROC of 0.50.

| Model | View or features | Test images | Scored | AUROC | Real accuracy | Fake accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GAPL (CVPR 2026) | Published detector | 450 | 450 | **0.953** | **100.0%** | **53.3%** |
| PROBE-ResNet50 (ICML 2026) | Published detector | 450 | 450 | 0.850 | 94.7% | 43.7% |
| Autocorrelation | Raw | 450 | 200 | 0.491 | 68.0% | 23.5% |
| Autocorrelation | Rectified | 450 | 194 | 0.579 | 74.7% | 23.2% |
| Autocorrelation | Rectified + change | 450 | 185 | 0.586 | 73.3% | 28.0% |
| Line lattice | Raw | 450 | 138 | 0.589 | 90.7% | 17.3% |
| Line lattice | Rectified | 450 | 128 | 0.588 | 90.7% | 17.1% |
| Line lattice | Rectified + change | 450 | 122 | 0.532 | 88.0% | 15.7% |
| Vision-language scorer | Raw | 450 | 186 | 0.471 | 57.3% | 32.0% |
| Vision-language scorer | Rectified | 450 | 186 | 0.467 | 57.3% | 31.5% |
| Vision-language scorer | Rectified + change | 450 | 186 | 0.468 | 57.3% | 31.5% |
| GAPL (CVPR 2026) | Published detector | 7,800 | 7,800 | 0.969 | 99.5% | 66.5% |
| PROBE-ResNet50 (ICML 2026) | Published detector | 7,800 | 7,800 | 0.833 | 93.9% | 50.0% |

**Scored** counts images with enough visible texture for that lattice method. When a lattice variant abstained, we assigned a score of 0.50. This ties abstentions in the AUROC ranking and counts them as real for the fixed-threshold accuracy. Every row includes all images in its stated cohort.

The shared set has 75 real photos and 375 generated images across 15 distinct captions. The 7,800-image rows are the published detectors on the archive's full test split. That split contains transformed copies, so these results are exploratory and use a different holdout from the [Stage 4 pilot](../texture_rectification/REPORT.md). We ran the published checkpoints as released. GAPL's training data includes COCO photos, and exact overlap with this archive is unknown. [GAPL paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Qin_Scaling_Up_AI-Generated_Image_Detection_with_Generator-Aware_Prototypes_CVPR_2026_paper.pdf) · [PROBE paper](https://proceedings.mlr.press/v306/cao26s.html) · [GAPL training dataset](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small)

GAPL scored a 224 × 224 center crop with its released binary classifier. PROBE scored 224 × 224 patches and averaged their scores before applying the sigmoid. Each published detector used its continuous score for AUROC and the 0.50 cutoff for real and fake accuracy.

## Raw, rectified, and rectified + change

Think of a tiled floor photographed at an angle. Tiles close to the camera look bigger than tiles farther away. UniDepth V2 estimates depth from the image. We fit a flat plane to a candidate surface and warp the patch so we see it as if we were looking straight at it. Gray pixels in the examples are outside the estimated surface.

| Variant | What the classifier gets |
| --- | --- |
| **Raw** | Measurements made on the patch at its original camera angle. |
| **Rectified** | Measurements made on the same patch after the head-on warp. |
| **Rectified + change** | The rectified measurements **and** the change in each measurement, calculated as **rectified score − raw score**. Only images scorable in both views can supply a change. |

For example, if the repeat score rises from **0.39** in the raw view to **0.74** in the rectified view, the raw classifier gets **0.39**. The rectified classifier gets **0.74**. The rectified + change classifier gets **0.74 and +0.35**. It can use both how regular the pattern looks head-on and how much it changed.

## Three ways to measure the grid

Each method measures a different kind of evidence. We trained a separate **logistic regression** for each method and view variant. It learns how much weight to give each measurement from labeled training images and combines them into one score from 0 to 1.

### 1. Autocorrelation

Imagine sliding a transparent copy of the tile patch over itself. If the pattern repeats, the tiles line up again at certain shifts. We look for good matches in two different directions. The arrows below show those shifts. The second repeat score on this photo increased from **0.39 to 0.74** after rectification.

![Raw and rectified tile patch with maps of which shifts make the pattern line up](figures/autocorrelation.png)

### 2. Line lattice

Find short straight lines that could be tile seams. Group them by direction, then check whether they point the same way within a group, sit at regular intervals, and meet where expected. Green dots mark crossings supported by detected seams. Pink crosses mark expected crossings with too little seam evidence. In this photo, the method found support for **6 of 24** crossings in the raw view and **11 of 20** in the rectified view.

![The same photo with detected seams and supported or unsupported crossings marked in each view](figures/line-lattice.png)

### 3. Vision-language scorer

Show GPT-5 mini the two views and ask it to rate how uneven the spacing looks, how much the lines drift, and whether seams look broken or misaligned. It rates each issue from **0 to 4** or abstains if it cannot see a repeating surface. In this generated example, each rating changed from **0 to 1**. The logistic regression uses these ratings to make the real-or-generated prediction.

![Raw and rectified views of an SD 2.1 tile image with GPT-5 mini's three ratings for each view](figures/vision-language.png)

## What we learned

On the shared set, rectification improved autocorrelation AUROC from **0.491 to 0.579**, and adding the change brought it to **0.586**. The line-lattice and vision-language variants gained little from rectification. Many images lacked a usable repeating surface, which limited coverage and fake accuracy at the fixed threshold. The figures illustrate what each scorer measures on individual images.
