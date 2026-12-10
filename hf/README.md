---
license: agpl-3.0
library_name: onnx
tags:
- onnx
- object-detection
- image-classification
- defect-detection
---
# Surface defect inspection models

Six ONNX models for surface defect inspection: a YOLOv8n **detector** and a MobileNetV3-Large **classifier** for each of three public datasets. They come from the master thesis *Computer Vision and Deep Learning for Real-Time Quality Inspection in Manufacturing* by Likith Jayaram Gowda.

**Intended use: demo and education only.** Not for production inspection, quality decisions or safety use.

Author: Likith Jayaram Gowda. [Source code, demo and thesis](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/README.md).

## Files

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `NEU-DET/NEU-DET_yolov8n.onnx` | 12312407 | `b098583221f2f879d91ff9bacbcc714668efb9fa57ac098c65907ad51cf16860` |
| `NEU-DET/NEU-DET_mobilenet_v3_large_fp32_sanitized.onnx` | 17095604 | `5e5bbca8c5082b8a2e481bef231f369734bfac64b92e0bcb07c906369f2fdeb3` |
| `DAGM/DAGM_yolov8n.onnx` | 12308357 | `4181907bb31fc113d473d5870fe0b6f51a89d053f011e69167bb5d201753a640` |
| `DAGM/DAGM_mobilenet_v3_large_fp32_sanitized.onnx` | 17080230 | `2c54f69716ddc90c126c6a49a084a3bd7ee9f3a660869761f8aa6d11a8458abf` |
| `KSDD2/KSDD2_yolov8n.onnx` | 12308359 | `c6a1628394a55b5ef335a3c10640e61134cc869048cf49c2b908a180150c64ba` |
| `KSDD2/KSDD2_mobilenet_v3_large_fp32_sanitized.onnx` | 17080230 | `65f2bcf4c3c2bee3358f404fe49f5cd4dd52c1c54498ab6a9f1f2f38eaeb3a19` |

## NEU-DET (hot-rolled steel strip)

- **Detector** (`NEU-DET/NEU-DET_yolov8n.onnx`): boxes around surface defects. It has six output channels, in this order: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled_in_scale`, `scratched`. `scratched` has no training boxes.
- **Classifier** (`NEU-DET/NEU-DET_mobilenet_v3_large_fp32_sanitized.onnx`): the defect type of an image or crop, in this order: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled_in_scale`. There is no defect-free class.

### Split sizes used

| Model | Train | Validation | Test | Counted in |
|---|---|---|---|---|
| Detector | 1085 | 232 | 233 | images |
| Classifier | 3620 | 766 | 805 | samples |

Source: [`results/corrected/model_split_sizes.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/model_split_sizes.csv).

Classifier samples are full images plus crops: the 805 test samples come from 233 images.

### Test metrics

| Detector evaluation | Images | mAP@50 | mAP@50-95 | Precision | Recall | Source |
|---|---|---|---|---|---|---|
| This ONNX file, published test split | 233 | 0.7209 | 0.3957 | 0.6336 | 0.7187 | [`results/corrected/yolo_onnx_validation.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/yolo_onnx_validation.csv) |
| PyTorch weights, published test split | 233 | 0.7235 | 0.4 | 0.6336 | 0.7187 | [`results/corrected/accuracy_detection.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/accuracy_detection.csv) |

The ONNX row was run at confidence 0.001, IoU 0.7, input 672x672.

| Classifier evaluation | Samples | Accuracy | Macro-F1 | Source |
|---|---|---|---|---|
| pytorch, published test split | 805 | 0.9863 | 0.9857 | [`results/corrected/accuracy_classification.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/accuracy_classification.csv) |

The scores above are for the PyTorch weights. This ONNX file, run with the preprocessing below, gets accuracy 0.9863 on 805 images ([`results/corrected/demo_preprocessing_check.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/demo_preprocessing_check.csv)).

### Limits

- Covers 5 of the 6 NEU-DET classes; `scratched` was dropped in preprocessing ([`docs/ERRATA.md`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/docs/ERRATA.md), finding 3).
- Classifier accuracy is measured over correlated samples (crops of the same images).
- 5 near-duplicate test crops were found. Without them classifier accuracy is 0.9862 against 0.9863 published ([`results/corrected/neu_det_clean_rescore.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/neu_det_clean_rescore.csv)). The detector was not re-scored.

## DAGM (DAGM 2007, synthetic textured surfaces)

- **Detector** (`DAGM/DAGM_yolov8n.onnx`): boxes around defects. One class: `defect`.
- **Classifier** (`DAGM/DAGM_mobilenet_v3_large_fp32_sanitized.onnx`): the whole image as `defective` or `non_defective`, in that order.

### Split sizes used

| Model | Train | Validation | Test | Counted in |
|---|---|---|---|---|
| Detector | not recorded | not recorded | 766 | images |
| Classifier | 3616 | 771 | 766 | images |

Source: [`results/corrected/model_split_sizes.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/model_split_sizes.csv).

These are smaller than the sizes the preprocessing notebook reported; fewer files were present when the models ran ([`docs/ERRATA.md`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/docs/ERRATA.md), finding 4).

### Test metrics

| Detector evaluation | Images | mAP@50 | mAP@50-95 | Precision | Recall | Source |
|---|---|---|---|---|---|---|
| This ONNX file, published test split | 766 | 0.9959 | 0.6284 | 0.9641 | 1 | [`results/corrected/yolo_onnx_validation.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/yolo_onnx_validation.csv) |
| PyTorch weights, published test split | 766 | 0.991 | 0.6363 | 0.9641 | 1 | [`results/corrected/accuracy_detection.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/accuracy_detection.csv) |

The ONNX row was run at confidence 0.001, IoU 0.7, input 672x672.

| Classifier evaluation | Samples | Accuracy | Macro-F1 | Source |
|---|---|---|---|---|
| pytorch, published test split | 766 | 0.9634 | 0.9159 | [`results/corrected/accuracy_classification.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/accuracy_classification.csv) |

The scores above are for the PyTorch weights. This ONNX file, run with the preprocessing below, gets accuracy 0.9634 on 766 images ([`results/corrected/demo_preprocessing_check.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/demo_preprocessing_check.csv)).

### Limits

- The reported dataset sizes and split ratio in the thesis are wrong for DAGM ([`docs/ERRATA.md`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/docs/ERRATA.md), finding 4).
- Boxes were derived from masks by thresholding and bounding rectangles, not drawn by hand ([`docs/ERRATA.md`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/docs/ERRATA.md), smaller mismatches).

## KSDD2 (KolektorSDD2, surfaces of industrial production items)

- **Detector** (`KSDD2/KSDD2_yolov8n.onnx`): boxes around defects. One class: `defect`.
- **Classifier** (`KSDD2/KSDD2_mobilenet_v3_large_fp32_sanitized.onnx`): the whole image as `defective` or `non_defective`, in that order.

### Split sizes used

| Model | Train | Validation | Test | Counted in |
|---|---|---|---|---|
| Detector | 4667 | 545 | 503 | images |
| Classifier | 4669 | 545 | 501 | images |

Source: [`results/corrected/model_split_sizes.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/model_split_sizes.csv).

The training sets contain duplicates and test images (see below).

### Test images leaked into training

A second preprocessing run added copies of the dataset under lowercase file names, and they landed in other splits. As a result 365 of 501 test images are in the detector's training file list, and at least 37 are in classifier training ([`results/corrected/ksdd2_leakage_counts.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/ksdd2_leakage_counts.csv)). **The published KSDD2 test scores include images seen in training and are not shown here.**

The scores below use only the **clean subset**: the 136 test images not found in any training source. 5 of them were in the validation split used to select checkpoints, so they are not fully held out.

### Test metrics (clean subset)

| Classifier (ONNX FP32) | Value | 95% CI |
|---|---|---|
| Accuracy | 0.9265 | 0.8824 to 0.9632 |
| Defective recall | 0.9412 | 0.8095 to 1 |
| Defective precision | 0.64 | not computed |
| Macro-F1 | 0.8592 | not computed |

136 images, 17 of them defective. Sources: [`results/corrected/accuracy_classification.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/accuracy_classification.csv), [`results/corrected/ksdd2_clean_rescore.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/ksdd2_clean_rescore.csv). Intervals are a percentile bootstrap over images.

| Detector evaluation | Images | mAP@50 | mAP@50-95 | Precision | Recall | Source |
|---|---|---|---|---|---|---|
| This ONNX file, clean subset | 101 | 0.5502 | 0.2472 | 0.704 | 0.5455 | [`results/corrected/yolo_onnx_validation.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/yolo_onnx_validation.csv) |
| PyTorch weights, clean subset | 101 | 0.5502 | 0.2472 | 0.704 | 0.5455 | [`results/corrected/accuracy_detection.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/accuracy_detection.csv) |

The ONNX row was run at confidence 0.001, IoU 0.7, input 672x672.

Detection covers 101 images (11 defective) because 35 clean images have no label file ([`results/corrected/ksdd2_label_coverage.csv`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/results/corrected/ksdd2_label_coverage.csv)). No confidence intervals were computed for detection.

### Limits

- The sample is very small. Do not rank models on these figures.
- The scores do not measure the effect of the leakage: the clean subset differs from the full test set in size and class mix.
- The class-balanced sampler and class-weighted loss together over-correct, so defective precision is low against recall ([`docs/ERRATA.md`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/docs/ERRATA.md), smaller mismatches).

## Preprocessing (exact)

Both models start from 8-bit RGB. Grayscale is copied to three channels. The two resizes are different; do not share them.

### Detector

1. `r = min(640 / height, 640 / width)`; new size `round(width * r)` by `round(height * r)`, rounding halves to even.
2. Resize with `cv2.INTER_LINEAR` (no antialiasing). Skip if the size does not change.
3. Pad with value 114 to 640 x 640: left = `round((640 - new_width) / 2 - 0.1)`, right = `round((640 - new_width) / 2 + 0.1)`; top and bottom likewise.
4. Divide by 255. No mean or standard deviation. NCHW float32.

Output: `[batch, 4 + classes, anchors]`: box centre x, centre y, width, height, then one score per class (no objectness score). The demo keeps the best class per anchor if its score is at least 0.25, applies per-class NMS at IoU 0.45, subtracts the left and top padding, divides by `r` and clips to the image.

### Classifier

1. Resize to 224 x 224, ignoring aspect ratio, with Pillow's antialiased bilinear resize (what `torchvision.transforms.Resize` does to PIL images). Not `cv2.INTER_LINEAR`, not canvas `drawImage`.
2. Divide by 255, subtract mean `[0.485, 0.456, 0.406]`, divide by standard deviation `[0.229, 0.224, 0.225]`, in float32.
3. NCHW float32, `[batch, 3, 224, 224]`. The output is logits; apply softmax.

Reference code: [`demo/src/lib/preprocess.ts`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/demo/src/lib/preprocess.ts) and [`demo/src/lib/detect.ts`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/demo/src/lib/detect.ts).

## Limits that apply to all models

From [`docs/ERRATA.md`](https://github.com/likithjayaramgowda/Thesis/blob/portfolio/docs/ERRATA.md); read it before citing any number.

- Each model learnt one public benchmark dataset. It knows nothing about other materials, cameras, lighting or defect types.
- Detector mAP is measured at a very low confidence threshold. At the demo's threshold of 0.25, precision and recall differ (finding 2).
- The two-stage pipeline (detector, then classifier on crops) was timed but never scored for accuracy. On DAGM and KSDD2 the classifier was trained on whole images, not crops (finding 10).
- Training runs are not fully documented: the repository does not show the runs that produced these weights, and the stated epoch counts disagree (smaller mismatches).

## Datasets and credits

No images are included in this repository.

- **NEU-DET:** NEU surface defect database (NEU-DET), K. Song and Y. Yan, Northeastern University (http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/). The database page states no licence. Please cite K. Song and Y. Yan, Applied Surface Science 285 (2013) 858-864, and Y. He, K. Song, Q. Meng and Y. Yan, IEEE Trans. Instrum. Meas. 69(4) (2020) 1493-1504.
- **DAGM:** DAGM 2007, Weakly Supervised Learning for Industrial Optical Inspection, M. Wieler, T. Hahn and F. A. Hamprecht (https://zenodo.org/records/12750201), licence CC BY 4.0.
- **KSDD2:** KolektorSDD2, J. Bozic, D. Tabernik and D. Skocaj, Computers in Industry (2021) (https://www.vicos.si/resources/kolektorsdd2/), licence CC BY-NC-SA 4.0 (non-commercial use, share-alike). Weights trained on this dataset should be used for non-commercial purposes only.

## Licence

AGPL-3.0. The datasets keep their own terms, listed above. KSDD2 is CC BY-NC-SA 4.0, so use the KSDD2 models for non-commercial purposes only.
