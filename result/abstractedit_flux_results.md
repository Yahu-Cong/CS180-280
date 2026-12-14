# AbstractEdit and FLUX.1 [schnell] evaluation

Each table is sorted by AUROC, highest first. Real accuracy is the share of scored real images classified as real. Fake accuracy is the share of scored edited or generated images classified as fake. Scores equal to the cutoff are classified as real. The CSV records each cutoff and its selection rule, along with matched-pair accuracy.

[Results CSV](abstractedit_flux_results.csv)

Brackets show 95% percentile bootstrap confidence intervals based on 1,000 resamples per dataset. AbstractEdit resamples source photographs and keeps all their edits together. Flux resamples caption groups and keeps their real and generated images together. Each resample uses the original evaluation rules and fixed COCO validation cutoffs. A boundary interval such as [100%, 100%] reflects the available resamples.

On AbstractEdit across both prompt types, DINOv3 7B had 0.7512 AUROC and GAPL LoRA had 0.7473. The paired difference was +0.0039 with a 95% confidence interval of [−0.0170, +0.0262].

## AbstractEdit

This evaluation combines abstract and explicit prompts. Fake accuracy and AUROC give equal weight to each prompt-type and editor combination. Coverage varies because some methods abstain on images they cannot score.

| Method | Real accuracy [95% CI] | Fake accuracy [95% CI] | AUROC [95% CI] | Pair accuracy [95% CI] | Real scored | Fake scored |
|---|---:|---:|---:|---:|---:|---:|
| DINOv3 7B LoRA + MLP | 22.4% [16.0%, 29.5%] | 90.9% [88.4%, 93.1%] | 0.7512 [0.7312, 0.7694] | 78.3% [75.9%, 80.5%] | 469 | 11,040 |
| GAPL, COCO-only LoRA reconstruction | 18.1% [12.4%, 24.5%] | 91.7% [89.8%, 93.3%] | 0.7473 [0.7242, 0.7683] | 78.5% [76.0%, 80.8%] | 469 | 11,040 |
| GAPL, COCO-only frozen-backbone reconstruction | 75.3% [68.6%, 80.8%] | 62.3% [58.5%, 65.7%] | 0.7383 [0.7167, 0.7599] | 79.2% [76.7%, 81.6%] | 469 | 11,040 |
| UnivFD | 62.5% [55.7%, 69.5%] | 69.3% [65.8%, 72.6%] | 0.7267 [0.7046, 0.7492] | 77.5% [74.9%, 80.0%] | 469 | 11,040 |
| CNNSpot, ImageNet initialization | 34.5% [27.9%, 41.6%] | 72.8% [69.0%, 76.2%] | 0.5869 [0.5667, 0.6085] | 60.5% [57.4%, 63.7%] | 469 | 11,040 |
| NPR | 78.9% [72.4%, 84.9%] | 33.1% [29.8%, 36.2%] | 0.5832 [0.5555, 0.6108] | 59.9% [56.4%, 63.2%] | 469 | 11,040 |
| PROBE, COCO-only adversarial-training adaptation | 77.6% [71.4%, 83.9%] | 28.7% [24.7%, 32.3%] | 0.5660 [0.5450, 0.5896] | 59.3% [56.2%, 62.7%] | 469 | 11,040 |
| Depth–normal CNN, both normal fields | 71.4% [64.7%, 78.0%] | 33.4% [28.6%, 38.0%] | 0.5590 [0.5390, 0.5814] | 58.2% [54.7%, 61.4%] | 469 | 11,040 |
| AEROBLADE, three autoencoders | 93.8% [90.0%, 97.0%] | 10.7% [8.6%, 13.1%] | 0.5480 [0.5268, 0.5680] | 55.9% [52.5%, 59.1%] | 469 | 11,040 |
| Depth–normal CNN, difference vector | 70.1% [63.3%, 76.9%] | 35.3% [31.0%, 39.7%] | 0.5385 [0.5192, 0.5617] | 55.4% [52.0%, 59.0%] | 469 | 11,040 |
| Depth–normal CNN, disagreement map | 81.4% [75.5%, 87.5%] | 21.8% [18.3%, 25.1%] | 0.5382 [0.5140, 0.5629] | 54.9% [51.2%, 58.5%] | 469 | 11,040 |
| Collinearity, raw line count | 66.3% [59.7%, 72.9%] | 39.3% [35.1%, 44.1%] | 0.5342 [0.5123, 0.5569] | 58.9% [55.6%, 62.1%] | 469 | 11,040 |
| Collinearity across occluders | 84.9% [80.0%, 89.7%] | 21.4% [19.5%, 23.3%] | 0.5274 [0.4935, 0.5607] | 53.1% [49.1%, 56.9%] | 469 | 11,031 |
| Texture autocorrelation, rectified classifier | 95.5% [92.5%, 97.9%] | 6.4% [4.6%, 8.4%] | 0.5263 [0.5022, 0.5535] | 52.0% [50.0%, 54.1%] | 469 | 11,040 |
| Texture, COCO-trained raw lattice classifier | 94.5% [90.6%, 97.7%] | 5.3% [3.3%, 7.8%] | 0.5119 [0.4872, 0.5379] | 52.9% [48.9%, 57.0%] | 469 | 11,040 |
| Texture, COCO-trained raw and rectified classifier | 95.9% [92.6%, 98.5%] | 4.0% [2.8%, 5.5%] | 0.5069 [0.4803, 0.5330] | 52.0% [47.9%, 56.3%] | 469 | 11,040 |
| Texture, COCO-trained line-lattice classifier | 96.2% [92.6%, 98.8%] | 3.0% [2.0%, 4.2%] | 0.5057 [0.4738, 0.5351] | 51.2% [47.7%, 54.8%] | 469 | 11,040 |
| CNNSpot, random initialization | 82.9% [76.8%, 88.5%] | 17.8% [14.6%, 20.8%] | 0.5035 [0.4785, 0.5303] | 52.1% [48.8%, 55.5%] | 469 | 11,040 |
| Depth–normal, upper-half mean | 66.5% [59.3%, 73.1%] | 31.0% [26.8%, 35.5%] | 0.4916 [0.4718, 0.5107] | 50.7% [47.4%, 53.9%] | 469 | 11,040 |
| Depth–normal, mean disagreement | 69.5% [62.7%, 76.1%] | 28.6% [24.3%, 33.2%] | 0.4914 [0.4723, 0.5104] | 51.1% [47.9%, 54.3%] | 469 | 11,040 |
| Texture autocorrelation, COCO-trained reconstruction | 91.9% [87.4%, 95.4%] | 6.2% [4.4%, 8.4%] | 0.4904 [0.4644, 0.5176] | 48.9% [46.8%, 50.9%] | 469 | 11,040 |
| Texture, rectified line-lattice residual | 54.0% [35.3%, 70.6%] | 43.0% [33.5%, 53.1%] | 0.4874 [0.4058, 0.5617] | 46.8% [36.3%, 56.6%] | 87 | 2,177 |
| Texture autocorrelation, raw classifier | 91.3% [86.4%, 95.7%] | 6.3% [4.4%, 8.5%] | 0.4784 [0.4593, 0.4975] | 48.4% [46.6%, 49.8%] | 469 | 11,040 |
| Wall-corner reprojection | 83.2% [76.4%, 89.6%] | 10.8% [9.3%, 12.4%] | 0.4784 [0.4352, 0.5214] | 49.5% [44.7%, 54.1%] | 440 | 10,510 |
| Texture, signed change after rectification | 73.6% [56.4%, 88.4%] | 18.9% [15.3%, 23.5%] | 0.4780 [0.3845, 0.5723] | 51.9% [39.4%, 63.0%] | 87 | 2,177 |
| Bright low-saturation blob count | 82.1% [76.4%, 87.7%] | 17.2% [14.7%, 19.9%] | 0.4466 [0.4267, 0.4680] | 44.8% [42.0%, 47.5%] | 469 | 11,040 |
| Bright low-saturation blob area | 86.4% [80.8%, 91.6%] | 12.4% [9.8%, 15.2%] | 0.4457 [0.4255, 0.4655] | 40.5% [37.6%, 43.5%] | 469 | 11,040 |
| Object-height consistency | 100.0% [100.0%, 100.0%] | 1.3% [0.5%, 2.5%] | 0.4403 [0.3765, 0.5013] | 42.5% [35.5%, 49.5%] | 89 | 2,251 |

## FLUX.1 [schnell]

This evaluation uses 220 generated images paired with COCO Indoor test photographs. The supplied archive omitted caption instance `c1409_0`, so its pair was excluded. The class-accuracy cutoffs were set on COCO Indoor validation real images. UnivFD’s logistic head was refit on the original COCO Indoor training split with the previously selected regularization.

| Method | Real accuracy [95% CI] | Fake accuracy [95% CI] | AUROC [95% CI] | Pair accuracy [95% CI] | Real scored | Fake scored |
|---|---:|---:|---:|---:|---:|---:|
| GAPL, COCO-only LoRA reconstruction | 96.4% [93.7%, 98.6%] | 100.0% [100.0%, 100.0%] | 0.9998 [0.9994, 1.0000] | 100.0% [100.0%, 100.0%] | 220 | 220 |
| UnivFD | 95.0% [91.8%, 97.7%] | 98.2% [96.3%, 99.6%] | 0.9938 [0.9889, 0.9977] | 99.5% [98.6%, 100.0%] | 220 | 220 |
| GAPL, COCO-only frozen-backbone reconstruction | 95.9% [92.8%, 98.2%] | 96.8% [94.5%, 98.7%] | 0.9921 [0.9841, 0.9978] | 99.5% [98.6%, 100.0%] | 220 | 220 |
| DINOv3 7B LoRA + MLP | 95.0% [92.2%, 97.7%] | 95.9% [93.1%, 98.2%] | 0.9900 [0.9809, 0.9970] | 99.1% [97.7%, 100.0%] | 220 | 220 |
| NPR | 96.4% [93.7%, 98.6%] | 85.5% [80.4%, 90.1%] | 0.9774 [0.9665, 0.9878] | 98.6% [97.2%, 100.0%] | 220 | 220 |
| CNNSpot, ImageNet initialization | 92.3% [88.3%, 95.9%] | 90.9% [86.8%, 94.9%] | 0.9633 [0.9468, 0.9785] | 98.2% [96.3%, 99.6%] | 220 | 220 |
| Recon3D DINOv2 RGB control | 97.7% [95.5%, 99.5%] | 67.7% [61.3%, 73.8%] | 0.9593 [0.9425, 0.9754] | 96.4% [93.6%, 98.6%] | 220 | 220 |
| PROBE, COCO-only adversarial-training adaptation | 89.1% [84.9%, 92.8%] | 89.5% [85.5%, 93.6%] | 0.9496 [0.9300, 0.9665] | 95.5% [92.7%, 97.8%] | 220 | 220 |
| AEROBLADE, three autoencoders | 94.5% [91.4%, 97.3%] | 66.4% [60.1%, 72.5%] | 0.9104 [0.8824, 0.9342] | 94.5% [91.4%, 97.3%] | 220 | 220 |
| CNNSpot, random initialization | 93.6% [90.0%, 96.8%] | 59.1% [52.7%, 65.4%] | 0.8939 [0.8631, 0.9221] | 91.4% [87.2%, 95.0%] | 220 | 220 |
| Recon3D Concerto (geometry + RGB) | 92.3% [88.6%, 95.4%] | 49.5% [42.7%, 56.2%] | 0.8529 [0.8172, 0.8833] | 86.8% [82.1%, 90.9%] | 220 | 220 |
| Depth–normal CNN, both normal fields | 94.1% [90.5%, 96.8%] | 37.7% [31.1%, 44.1%] | 0.8059 [0.7657, 0.8438] | 82.7% [77.4%, 87.7%] | 220 | 220 |
| Depth–normal CNN, difference vector | 94.5% [91.3%, 97.3%] | 37.7% [31.7%, 44.0%] | 0.7964 [0.7550, 0.8311] | 81.8% [76.7%, 86.7%] | 220 | 220 |
| Recon3D Concerto (geometry) | 95.9% [92.9%, 98.2%] | 22.3% [17.0%, 27.7%] | 0.7738 [0.7304, 0.8142] | 76.4% [70.8%, 82.1%] | 220 | 220 |
| Recon3D Sonata | 92.7% [89.1%, 95.9%] | 32.3% [26.5%, 38.5%] | 0.7477 [0.7035, 0.7893] | 78.2% [72.5%, 83.2%] | 220 | 220 |
| Depth–normal CNN, disagreement map | 95.5% [92.6%, 97.8%] | 24.5% [18.7%, 30.4%] | 0.7076 [0.6589, 0.7515] | 72.7% [66.4%, 78.5%] | 220 | 220 |
| Bright low-saturation blob area | 90.5% [86.3%, 94.1%] | 24.1% [18.7%, 30.3%] | 0.7033 [0.6536, 0.7505] | 67.3% [61.0%, 73.2%] | 220 | 220 |
| Recon3D random encoder | 95.5% [92.6%, 98.2%] | 18.2% [13.2%, 23.5%] | 0.6847 [0.6360, 0.7314] | 70.9% [64.5%, 76.8%] | 220 | 220 |
| Bright low-saturation blob count | 93.6% [90.0%, 96.8%] | 7.3% [4.1%, 10.9%] | 0.6257 [0.5795, 0.6711] | 64.3% [58.0%, 70.4%] | 220 | 220 |
| Texture, COCO-trained raw and rectified classifier | 93.2% [89.4%, 96.3%] | 9.1% [5.5%, 12.9%] | 0.5451 [0.5035, 0.5864] | 60.5% [53.6%, 66.5%] | 220 | 220 |
| Texture autocorrelation, raw classifier | 93.6% [90.4%, 96.4%] | 7.3% [4.1%, 11.0%] | 0.5404 [0.5123, 0.5712] | 54.3% [51.4%, 57.6%] | 220 | 220 |
| Texture autocorrelation, COCO-trained reconstruction | 93.6% [90.4%, 96.8%] | 7.3% [4.1%, 11.1%] | 0.5360 [0.5063, 0.5663] | 53.9% [50.7%, 57.1%] | 220 | 220 |
| Texture, COCO-trained raw lattice classifier | 91.4% [87.4%, 95.0%] | 7.3% [4.1%, 10.8%] | 0.5323 [0.4916, 0.5741] | 55.9% [49.8%, 62.1%] | 220 | 220 |
| Collinearity, raw line count | 93.2% [89.6%, 96.3%] | 11.8% [7.8%, 16.4%] | 0.5222 [0.4863, 0.5595] | 57.5% [51.1%, 64.3%] | 220 | 220 |
| Texture, COCO-trained line-lattice classifier | 95.0% [91.7%, 97.7%] | 3.6% [1.4%, 6.3%] | 0.5213 [0.4781, 0.5613] | 58.2% [52.7%, 63.5%] | 220 | 220 |
| Texture autocorrelation, rectified classifier | 91.4% [87.7%, 95.0%] | 7.3% [4.1%, 10.9%] | 0.5187 [0.4896, 0.5471] | 52.0% [49.1%, 55.0%] | 220 | 220 |
| Recon3D depth statistics | 92.3% [88.6%, 95.9%] | 4.5% [1.8%, 7.4%] | 0.5115 [0.4704, 0.5525] | 54.1% [47.9%, 60.5%] | 220 | 220 |
| Wall-corner reprojection | 91.4% [87.3%, 94.7%] | 8.7% [5.1%, 12.6%] | 0.5057 [0.4532, 0.5546] | 47.2% [40.6%, 53.7%] | 220 | 218 |
| Texture, signed change after rectification | 95.5% [90.0%, 100.0%] | 7.0% [0.0%, 14.9%] | 0.4947 [0.3803, 0.6058] | 66.7% [42.1%, 88.2%] | 66 | 43 |
| Texture, rectified line-lattice residual | 90.9% [83.9%, 97.1%] | 11.6% [2.6%, 21.4%] | 0.4461 [0.3361, 0.5565] | 44.4% [20.8%, 66.7%] | 66 | 43 |
| Object-height consistency | 87.5% [72.2%, 100.0%] | 7.4% [0.0%, 17.9%] | 0.4444 [0.2970, 0.5978] | 40.0% [0.0%, 100.0%] | 24 | 27 |
| Collinearity across occluders | 93.2% [89.4%, 96.4%] | 5.9% [2.8%, 9.0%] | 0.4283 [0.3803, 0.4734] | 42.0% [34.8%, 48.8%] | 219 | 220 |
| Depth–normal, upper-half mean | 93.2% [89.9%, 96.3%] | 3.2% [0.9%, 5.9%] | 0.3888 [0.3478, 0.4255] | 40.0% [33.6%, 46.4%] | 220 | 220 |
| Depth–normal, mean disagreement | 95.0% [91.9%, 97.7%] | 2.3% [0.5%, 4.5%] | 0.3809 [0.3410, 0.4162] | 37.3% [31.1%, 43.6%] | 220 | 220 |

## AbstractEdit, abstract prompts

| Method | Real accuracy [95% CI] | Fake accuracy [95% CI] | AUROC [95% CI] | Pair accuracy [95% CI] | Real scored | Fake scored |
|---|---:|---:|---:|---:|---:|---:|
| DINOv3 7B LoRA + MLP | 22.4% [16.0%, 29.5%] | 89.2% [86.3%, 91.7%] | 0.7264 [0.7060, 0.7463] | 74.8% [72.0%, 77.2%] | 469 | 5,599 |
| GAPL, COCO-only LoRA reconstruction | 18.1% [12.4%, 24.5%] | 90.0% [87.9%, 91.9%] | 0.7202 [0.6971, 0.7415] | 75.3% [72.6%, 77.7%] | 469 | 5,599 |
| GAPL, COCO-only frozen-backbone reconstruction | 75.3% [68.6%, 80.8%] | 58.6% [54.5%, 62.4%] | 0.7143 [0.6916, 0.7370] | 76.9% [74.1%, 79.6%] | 469 | 5,599 |
| UnivFD | 62.5% [55.7%, 69.5%] | 66.1% [62.2%, 69.7%] | 0.7009 [0.6780, 0.7225] | 74.9% [72.2%, 77.5%] | 469 | 5,599 |
| CNNSpot, ImageNet initialization | 34.5% [27.9%, 41.6%] | 72.5% [68.6%, 76.2%] | 0.5821 [0.5623, 0.6027] | 59.2% [55.9%, 62.3%] | 469 | 5,599 |
| NPR | 78.9% [72.4%, 84.9%] | 31.1% [27.6%, 34.5%] | 0.5739 [0.5466, 0.6015] | 58.3% [54.6%, 61.9%] | 469 | 5,599 |
| PROBE, COCO-only adversarial-training adaptation | 77.6% [71.4%, 83.9%] | 28.4% [24.3%, 32.1%] | 0.5639 [0.5424, 0.5874] | 58.6% [55.6%, 61.8%] | 469 | 5,599 |
| Depth–normal CNN, both normal fields | 71.4% [64.7%, 78.0%] | 32.6% [27.8%, 37.1%] | 0.5530 [0.5321, 0.5758] | 57.5% [54.2%, 60.8%] | 469 | 5,599 |
| Collinearity, raw line count | 66.3% [59.7%, 72.9%] | 41.0% [36.4%, 45.8%] | 0.5459 [0.5248, 0.5693] | 59.0% [55.7%, 62.4%] | 469 | 5,599 |
| Depth–normal CNN, difference vector | 70.1% [63.3%, 76.9%] | 35.1% [30.7%, 39.4%] | 0.5411 [0.5216, 0.5644] | 56.2% [52.8%, 59.8%] | 469 | 5,599 |
| Depth–normal CNN, disagreement map | 81.4% [75.5%, 87.5%] | 21.8% [18.2%, 25.3%] | 0.5361 [0.5124, 0.5600] | 55.4% [51.6%, 59.3%] | 469 | 5,599 |
| Collinearity across occluders | 84.9% [80.0%, 89.7%] | 21.2% [18.8%, 23.5%] | 0.5272 [0.4942, 0.5587] | 53.3% [49.2%, 57.1%] | 469 | 5,593 |
| Texture autocorrelation, rectified classifier | 95.5% [92.5%, 97.9%] | 6.1% [4.3%, 8.0%] | 0.5253 [0.4998, 0.5516] | 51.7% [49.8%, 53.8%] | 469 | 5,599 |
| Texture, COCO-trained raw lattice classifier | 94.5% [90.6%, 97.7%] | 5.4% [3.4%, 8.0%] | 0.5163 [0.4919, 0.5415] | 53.3% [49.3%, 57.4%] | 469 | 5,599 |
| AEROBLADE, three autoencoders | 93.8% [90.0%, 97.0%] | 8.6% [6.5%, 11.0%] | 0.5138 [0.4930, 0.5334] | 50.5% [47.4%, 53.5%] | 469 | 5,599 |
| Depth–normal, upper-half mean | 66.5% [59.3%, 73.1%] | 33.5% [28.9%, 38.1%] | 0.5112 [0.4920, 0.5294] | 52.9% [49.6%, 56.4%] | 469 | 5,599 |
| Texture, COCO-trained raw and rectified classifier | 95.9% [92.6%, 98.5%] | 4.0% [2.9%, 5.4%] | 0.5104 [0.4835, 0.5359] | 52.6% [48.3%, 57.0%] | 469 | 5,599 |
| Depth–normal, mean disagreement | 69.5% [62.7%, 76.1%] | 30.5% [26.0%, 35.2%] | 0.5102 [0.4928, 0.5281] | 53.1% [49.9%, 56.6%] | 469 | 5,599 |
| Texture, COCO-trained line-lattice classifier | 96.2% [92.6%, 98.8%] | 2.8% [1.9%, 3.9%] | 0.5094 [0.4788, 0.5377] | 51.6% [48.2%, 55.0%] | 469 | 5,599 |
| CNNSpot, random initialization | 82.9% [76.8%, 88.5%] | 18.5% [15.2%, 21.7%] | 0.5093 [0.4864, 0.5332] | 52.0% [48.8%, 55.5%] | 469 | 5,599 |
| Texture, rectified line-lattice residual | 54.0% [35.3%, 70.6%] | 43.9% [34.6%, 54.5%] | 0.4952 [0.4163, 0.5674] | 46.5% [35.9%, 56.5%] | 87 | 1,093 |
| Texture autocorrelation, COCO-trained reconstruction | 91.9% [87.4%, 95.4%] | 5.9% [4.0%, 8.0%] | 0.4903 [0.4658, 0.5154] | 49.1% [47.2%, 50.9%] | 469 | 5,599 |
| Wall-corner reprojection | 83.2% [76.4%, 89.6%] | 10.7% [9.0%, 12.5%] | 0.4830 [0.4397, 0.5259] | 49.9% [44.9%, 54.6%] | 440 | 5,310 |
| Texture, signed change after rectification | 73.6% [56.4%, 88.4%] | 19.2% [15.4%, 23.8%] | 0.4805 [0.3886, 0.5761] | 52.9% [40.1%, 65.1%] | 87 | 1,093 |
| Texture autocorrelation, raw classifier | 91.3% [86.4%, 95.7%] | 6.1% [4.1%, 8.5%] | 0.4793 [0.4619, 0.4970] | 48.6% [46.9%, 49.9%] | 469 | 5,599 |
| Bright low-saturation blob count | 82.1% [76.4%, 87.7%] | 18.4% [15.5%, 21.5%] | 0.4607 [0.4410, 0.4804] | 46.7% [44.0%, 49.5%] | 469 | 5,599 |
| Bright low-saturation blob area | 86.4% [80.8%, 91.6%] | 12.9% [9.9%, 16.0%] | 0.4575 [0.4382, 0.4753] | 39.6% [36.7%, 42.5%] | 469 | 5,599 |
| Object-height consistency | 100.0% [100.0%, 100.0%] | 1.2% [0.5%, 2.1%] | 0.4446 [0.3777, 0.5100] | 43.2% [36.0%, 50.3%] | 89 | 1,287 |

## AbstractEdit, explicit prompts

| Method | Real accuracy [95% CI] | Fake accuracy [95% CI] | AUROC [95% CI] | Pair accuracy [95% CI] | Real scored | Fake scored |
|---|---:|---:|---:|---:|---:|---:|
| DINOv3 7B LoRA + MLP | 22.4% [16.0%, 29.5%] | 92.6% [90.4%, 94.6%] | 0.7759 [0.7566, 0.7942] | 81.8% [79.5%, 84.0%] | 469 | 5,441 |
| GAPL, COCO-only LoRA reconstruction | 18.1% [12.4%, 24.5%] | 93.4% [91.5%, 95.0%] | 0.7744 [0.7499, 0.7969] | 81.8% [79.1%, 84.1%] | 469 | 5,441 |
| GAPL, COCO-only frozen-backbone reconstruction | 75.3% [68.6%, 80.8%] | 66.1% [62.3%, 69.4%] | 0.7623 [0.7390, 0.7850] | 81.5% [79.0%, 84.1%] | 469 | 5,441 |
| UnivFD | 62.5% [55.7%, 69.5%] | 72.5% [69.1%, 75.9%] | 0.7525 [0.7291, 0.7762] | 80.1% [77.2%, 82.9%] | 469 | 5,441 |
| NPR | 78.9% [72.4%, 84.9%] | 35.0% [31.7%, 38.3%] | 0.5924 [0.5626, 0.6228] | 61.4% [57.8%, 64.8%] | 469 | 5,441 |
| CNNSpot, ImageNet initialization | 34.5% [27.9%, 41.6%] | 73.1% [69.4%, 76.5%] | 0.5917 [0.5690, 0.6152] | 61.8% [58.2%, 65.5%] | 469 | 5,441 |
| AEROBLADE, three autoencoders | 93.8% [90.0%, 97.0%] | 12.8% [10.5%, 15.2%] | 0.5821 [0.5573, 0.6062] | 61.3% [57.4%, 64.9%] | 469 | 5,441 |
| PROBE, COCO-only adversarial-training adaptation | 77.6% [71.4%, 83.9%] | 29.0% [24.8%, 32.8%] | 0.5681 [0.5451, 0.5937] | 60.0% [56.5%, 63.5%] | 469 | 5,441 |
| Depth–normal CNN, both normal fields | 71.4% [64.7%, 78.0%] | 34.2% [29.2%, 38.9%] | 0.5649 [0.5431, 0.5879] | 58.8% [55.1%, 62.3%] | 469 | 5,441 |
| Depth–normal CNN, disagreement map | 81.4% [75.5%, 87.5%] | 21.8% [18.3%, 25.1%] | 0.5402 [0.5139, 0.5671] | 54.3% [50.4%, 58.1%] | 469 | 5,441 |
| Depth–normal CNN, difference vector | 70.1% [63.3%, 76.9%] | 35.5% [31.1%, 40.1%] | 0.5359 [0.5154, 0.5596] | 54.6% [51.1%, 58.7%] | 469 | 5,441 |
| Collinearity across occluders | 84.9% [80.0%, 89.7%] | 21.6% [19.7%, 23.6%] | 0.5276 [0.4898, 0.5640] | 53.0% [48.9%, 56.9%] | 469 | 5,438 |
| Texture autocorrelation, rectified classifier | 95.5% [92.5%, 97.9%] | 6.7% [4.7%, 8.7%] | 0.5272 [0.5022, 0.5547] | 52.2% [50.1%, 54.4%] | 469 | 5,441 |
| Collinearity, raw line count | 66.3% [59.7%, 72.9%] | 37.6% [33.3%, 42.5%] | 0.5226 [0.4980, 0.5490] | 58.9% [55.0%, 62.5%] | 469 | 5,441 |
| Texture, COCO-trained raw lattice classifier | 94.5% [90.6%, 97.7%] | 5.1% [3.1%, 7.5%] | 0.5076 [0.4813, 0.5353] | 52.4% [48.1%, 56.8%] | 469 | 5,441 |
| Texture, COCO-trained raw and rectified classifier | 95.9% [92.6%, 98.5%] | 4.0% [2.7%, 5.5%] | 0.5034 [0.4760, 0.5310] | 51.4% [47.0%, 55.9%] | 469 | 5,441 |
| Texture, COCO-trained line-lattice classifier | 96.2% [92.6%, 98.8%] | 3.1% [2.0%, 4.6%] | 0.5020 [0.4690, 0.5327] | 50.8% [46.9%, 54.7%] | 469 | 5,441 |
| CNNSpot, random initialization | 82.9% [76.8%, 88.5%] | 17.2% [13.9%, 20.3%] | 0.4977 [0.4682, 0.5291] | 52.3% [48.4%, 56.1%] | 469 | 5,441 |
| Texture autocorrelation, COCO-trained reconstruction | 91.9% [87.4%, 95.4%] | 6.5% [4.5%, 8.8%] | 0.4905 [0.4623, 0.5189] | 48.8% [46.4%, 50.9%] | 469 | 5,441 |
| Texture, rectified line-lattice residual | 54.0% [35.3%, 70.6%] | 42.0% [32.4%, 52.0%] | 0.4797 [0.3940, 0.5629] | 47.1% [35.6%, 57.4%] | 87 | 1,084 |
| Texture autocorrelation, raw classifier | 91.3% [86.4%, 95.7%] | 6.4% [4.4%, 8.8%] | 0.4775 [0.4565, 0.4983] | 48.2% [46.1%, 50.0%] | 469 | 5,441 |
| Texture, signed change after rectification | 73.6% [56.4%, 88.4%] | 18.6% [14.6%, 23.7%] | 0.4754 [0.3829, 0.5712] | 51.0% [39.1%, 62.3%] | 87 | 1,084 |
| Wall-corner reprojection | 83.2% [76.4%, 89.6%] | 10.8% [9.2%, 12.3%] | 0.4737 [0.4306, 0.5160] | 49.0% [44.4%, 53.7%] | 440 | 5,200 |
| Depth–normal, mean disagreement | 69.5% [62.7%, 76.1%] | 26.7% [22.5%, 31.2%] | 0.4727 [0.4500, 0.4941] | 49.0% [45.4%, 52.6%] | 469 | 5,441 |
| Depth–normal, upper-half mean | 66.5% [59.3%, 73.1%] | 28.6% [24.4%, 33.1%] | 0.4719 [0.4483, 0.4935] | 48.5% [44.7%, 52.1%] | 469 | 5,441 |
| Object-height consistency | 100.0% [100.0%, 100.0%] | 1.4% [0.3%, 3.0%] | 0.4361 [0.3720, 0.4984] | 41.9% [34.2%, 49.4%] | 89 | 964 |
| Bright low-saturation blob area | 86.4% [80.8%, 91.6%] | 12.0% [9.3%, 14.6%] | 0.4338 [0.4079, 0.4591] | 41.5% [38.1%, 44.8%] | 469 | 5,441 |
| Bright low-saturation blob count | 82.1% [76.4%, 87.7%] | 16.1% [13.7%, 18.7%] | 0.4326 [0.4089, 0.4584] | 42.8% [39.6%, 46.0%] | 469 | 5,441 |
