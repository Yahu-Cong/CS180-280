# AbstractEdit and FLUX.1 [schnell] evaluation

Each table is sorted by AUROC, highest first. Real accuracy is the share of scored real images classified as real. Fake accuracy is the share of scored edited or generated images classified as fake. Scores equal to the cutoff are classified as real. The CSV records each cutoff and its selection rule, along with matched-pair accuracy.

[Results CSV](abstractedit_flux_results.csv)

## AbstractEdit

This evaluation combines abstract and explicit prompts. Fake accuracy and AUROC give equal weight to each prompt-type and editor combination. Coverage varies because some methods abstain on images they cannot score.

| Method | Real accuracy | Fake accuracy | AUROC | Real scored | Fake scored |
|---|---:|---:|---:|---:|---:|
| GAPL, COCO-only LoRA reconstruction | 18.1% | 91.7% | 0.7473 | 469 | 11,040 |
| GAPL, COCO-only frozen-backbone reconstruction | 75.3% | 62.3% | 0.7383 | 469 | 11,040 |
| UnivFD | 62.5% | 69.3% | 0.7267 | 469 | 11,040 |
| CNNSpot, ImageNet initialization | 34.5% | 72.8% | 0.5869 | 469 | 11,040 |
| NPR | 78.9% | 33.1% | 0.5832 | 469 | 11,040 |
| PROBE, COCO-only adversarial-training adaptation | 77.6% | 28.7% | 0.5660 | 469 | 11,040 |
| Depth–normal CNN, both normal fields | 71.4% | 33.4% | 0.5590 | 469 | 11,040 |
| AEROBLADE, three autoencoders | 93.8% | 10.7% | 0.5480 | 469 | 11,040 |
| Depth–normal CNN, difference vector | 70.1% | 35.3% | 0.5385 | 469 | 11,040 |
| Depth–normal CNN, disagreement map | 81.4% | 21.8% | 0.5382 | 469 | 11,040 |
| Collinearity, raw line count | 66.3% | 39.3% | 0.5342 | 469 | 11,040 |
| Collinearity across occluders | 84.9% | 21.4% | 0.5274 | 469 | 11,031 |
| Texture autocorrelation, rectified classifier | 95.5% | 6.4% | 0.5263 | 469 | 11,040 |
| Texture, COCO-trained raw lattice classifier | 94.5% | 5.3% | 0.5119 | 469 | 11,040 |
| Texture, COCO-trained raw and rectified classifier | 95.9% | 4.0% | 0.5069 | 469 | 11,040 |
| Texture, COCO-trained line-lattice classifier | 96.2% | 3.0% | 0.5057 | 469 | 11,040 |
| CNNSpot, random initialization | 82.9% | 17.8% | 0.5035 | 469 | 11,040 |
| Depth–normal, upper-half mean | 66.5% | 31.0% | 0.4916 | 469 | 11,040 |
| Depth–normal, mean disagreement | 69.5% | 28.6% | 0.4914 | 469 | 11,040 |
| Texture autocorrelation, COCO-trained reconstruction | 91.9% | 6.2% | 0.4904 | 469 | 11,040 |
| Texture, rectified line-lattice residual | 54.0% | 43.0% | 0.4874 | 87 | 2,177 |
| Texture autocorrelation, raw classifier | 91.3% | 6.3% | 0.4784 | 469 | 11,040 |
| Wall-corner reprojection | 83.2% | 10.8% | 0.4784 | 440 | 10,510 |
| Texture, signed change after rectification | 73.6% | 18.9% | 0.4780 | 87 | 2,177 |
| Bright low-saturation blob count | 82.1% | 17.2% | 0.4466 | 469 | 11,040 |
| Bright low-saturation blob area | 86.4% | 12.4% | 0.4457 | 469 | 11,040 |
| Object-height consistency | 100.0% | 1.3% | 0.4403 | 89 | 2,251 |

## FLUX.1 [schnell]

This evaluation uses 220 generated images paired with COCO Indoor test photographs. The supplied archive omitted caption instance `c1409_0`, so its pair was excluded. The class-accuracy cutoffs were set on COCO Indoor validation real images. UnivFD’s logistic head was refit on the original COCO Indoor training split with the previously selected regularization.

| Method | Real accuracy | Fake accuracy | AUROC | Real scored | Fake scored |
|---|---:|---:|---:|---:|---:|
| GAPL, COCO-only LoRA reconstruction | 96.4% | 100.0% | 0.9998 | 220 | 220 |
| UnivFD | 95.0% | 98.2% | 0.9938 | 220 | 220 |
| GAPL, COCO-only frozen-backbone reconstruction | 95.9% | 96.8% | 0.9921 | 220 | 220 |
| DINOv3 7B LoRA + MLP | 95.0% | 95.9% | 0.9900 | 220 | 220 |
| NPR | 96.4% | 85.5% | 0.9774 | 220 | 220 |
| CNNSpot, ImageNet initialization | 92.3% | 90.9% | 0.9633 | 220 | 220 |
| Recon3D DINOv2 RGB control | 97.7% | 67.7% | 0.9593 | 220 | 220 |
| PROBE, COCO-only adversarial-training adaptation | 89.1% | 89.5% | 0.9496 | 220 | 220 |
| AEROBLADE, three autoencoders | 94.5% | 66.4% | 0.9104 | 220 | 220 |
| CNNSpot, random initialization | 93.6% | 59.1% | 0.8939 | 220 | 220 |
| Recon3D Concerto (geometry + RGB) | 92.3% | 49.5% | 0.8529 | 220 | 220 |
| Depth–normal CNN, both normal fields | 94.1% | 37.7% | 0.8059 | 220 | 220 |
| Depth–normal CNN, difference vector | 94.5% | 37.7% | 0.7964 | 220 | 220 |
| Recon3D Concerto (geometry) | 95.9% | 22.3% | 0.7738 | 220 | 220 |
| Recon3D Sonata | 92.7% | 32.3% | 0.7477 | 220 | 220 |
| Depth–normal CNN, disagreement map | 95.5% | 24.5% | 0.7076 | 220 | 220 |
| Bright low-saturation blob area | 90.5% | 24.1% | 0.7033 | 220 | 220 |
| Recon3D random encoder | 95.5% | 18.2% | 0.6847 | 220 | 220 |
| Bright low-saturation blob count | 93.6% | 7.3% | 0.6257 | 220 | 220 |
| Texture, COCO-trained raw and rectified classifier | 93.2% | 9.1% | 0.5451 | 220 | 220 |
| Texture autocorrelation, raw classifier | 93.6% | 7.3% | 0.5404 | 220 | 220 |
| Texture autocorrelation, COCO-trained reconstruction | 93.6% | 7.3% | 0.5360 | 220 | 220 |
| Texture, COCO-trained raw lattice classifier | 91.4% | 7.3% | 0.5323 | 220 | 220 |
| Collinearity, raw line count | 93.2% | 11.8% | 0.5222 | 220 | 220 |
| Texture, COCO-trained line-lattice classifier | 95.0% | 3.6% | 0.5213 | 220 | 220 |
| Texture autocorrelation, rectified classifier | 91.4% | 7.3% | 0.5187 | 220 | 220 |
| Recon3D depth statistics | 92.3% | 4.5% | 0.5115 | 220 | 220 |
| Wall-corner reprojection | 91.4% | 8.7% | 0.5057 | 220 | 218 |
| Texture, signed change after rectification | 95.5% | 7.0% | 0.4947 | 66 | 43 |
| Texture, rectified line-lattice residual | 90.9% | 11.6% | 0.4461 | 66 | 43 |
| Object-height consistency | 87.5% | 7.4% | 0.4444 | 24 | 27 |
| Collinearity across occluders | 93.2% | 5.9% | 0.4283 | 219 | 220 |
| Depth–normal, upper-half mean | 93.2% | 3.2% | 0.3888 | 220 | 220 |
| Depth–normal, mean disagreement | 95.0% | 2.3% | 0.3809 | 220 | 220 |
