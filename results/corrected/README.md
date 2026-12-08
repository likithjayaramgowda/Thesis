# KSDD2 re-scored on the leakage-free test subset

365 of 501 test images leaked into YOLO training and at least 37 into classifier training via a second preprocessing run (lowercase file names). Scores below use the 136 clean images only (17 defective), listed in `results/integrity/ksdd2_clean_test.json`.

Source of these counts: `results/corrected/ksdd2_leakage_counts.csv`. The 365 comes from `labels/train.cache`, the file list Ultralytics recorded for training. The `images/train` folder now on disk holds fewer files than that cache and shows fewer overlaps.

Inference only. No model was retrained, and no original result file was changed.

## Read these limits first

1. **Detection is scored on 101 of the 136 images.** 35 clean images have no label file in `datasets/KSDD2/labels/test`, 6 of them defective, so detection covers 11 defective images (`results/corrected/ksdd2_label_coverage.csv`). They are listed in `results/corrected/ksdd2_clean_image_notes.csv`. No label was substituted from another folder.
2. **5 of the 136 images were in the validation split**, which was used to select checkpoints. All 5 are non-defective. They are free of training leakage but not fully held out. Results without them are in the last-but-one table.
3. **The sample is small.** Treat differences between models as inconclusive.
4. **These scores do not measure the effect of leakage.** The clean subset differs from the full test set in size and class mix, so a gap to the published value cannot be put down to leakage alone.

## Classifiers (136 images, 17 defective)

Source: `results/corrected/ksdd2_clean_rescore.csv`, rows with `subset = clean`.

| Model | Accuracy (95% CI) | Macro-F1 | Defective precision | Defective recall (95% CI) |
|---|---|---|---|---|
| resnet50 | 0.9485 (0.9044 to 0.9779) | 0.8905 | 0.75 | 0.8824 (0.6875 to 1.0) |
| efficientnet_b0 | 0.9118 (0.8676 to 0.9559) | 0.8373 | 0.5926 | 0.9412 (0.8 to 1.0) |
| mobilenet_v3_large | 0.9265 (0.8824 to 0.9632) | 0.8592 | 0.64 | 0.9412 (0.8095 to 1.0) |

Confusion matrix (true → predicted):

| Model | Defective → defective | Defective → non-defective | Non-defective → defective | Non-defective → non-defective |
|---|---|---|---|---|
| resnet50 | 15 | 2 | 5 | 114 |
| efficientnet_b0 | 16 | 1 | 11 | 108 |
| mobilenet_v3_large | 16 | 1 | 9 | 110 |

## YOLO (101 labelled images)

Source: `results/corrected/ksdd2_clean_rescore.csv`, rows with `subset = clean`.

| Model | Images | Defective images | Boxes | mAP@50 | mAP@50-95 | P | R |
|---|---|---|---|---|---|---|---|
| yolov8n | 101 | 11 | 11 | 0.5502 | 0.2472 | 0.704 | 0.5455 |
| yolov8s | 101 | 11 | 11 | 0.541 | 0.2631 | 0.572 | 0.6364 |

## Without the 5 validation images

Source: `results/corrected/ksdd2_clean_rescore.csv`, rows with `subset = clean_without_val`.

| Model | Subset | Images | Accuracy or mAP@50 | Macro-F1 or mAP@50-95 | Defective recall or R |
|---|---|---|---|---|---|
| resnet50 | clean_without_val | 131 | 0.9466 | 0.8898 | 0.8824 |
| efficientnet_b0 | clean_without_val | 131 | 0.9084 | 0.8361 | 0.9412 |
| mobilenet_v3_large | clean_without_val | 131 | 0.9237 | 0.8582 | 0.9412 |
| yolov8n | clean_without_val | 97 | 0.5502 | 0.2472 | 0.5455 |
| yolov8s | clean_without_val | 97 | 0.541 | 0.2631 | 0.6364 |

## Reproduction check on unfiltered data

These rows include leaked images. They only test whether this setup reproduces the published numbers. Source: `results/corrected/ksdd2_reproduction_check.csv`; published values come from `results/Colab_results/results/tables/`.

| Model | Metric | Scored on | Images | Without label file | Rerun | Published |
|---|---|---|---|---|---|---|
| resnet50 | test_accuracy | classification/test | 501 | - | 0.9721 | 0.9721 |
| resnet50 | test_f1_macro | classification/test | 501 | - | 0.9328 | 0.9328 |
| efficientnet_b0 | test_accuracy | classification/test | 501 | - | 0.9261 | 0.9261 |
| efficientnet_b0 | test_f1_macro | classification/test | 501 | - | 0.8436 | 0.8436 |
| mobilenet_v3_large | test_accuracy | classification/test | 501 | - | 0.9381 | 0.9381 |
| mobilenet_v3_large | test_f1_macro | classification/test | 501 | - | 0.8673 | 0.8673 |
| yolov8n | map50 | images/test as on disk | 250 | 118 | 0.2598 | 0.6673 |
| yolov8n | map50_95 | images/test as on disk | 250 | 118 | 0.1363 | 0.3552 |
| yolov8n | precision | images/test as on disk | 250 | 118 | 0.3589 | 0.7466 |
| yolov8n | recall | images/test as on disk | 250 | 118 | 0.625 | 0.6481 |
| yolov8n | map50 | classification/test images that have a label | 383 | 0 | 0.654 | 0.6673 |
| yolov8n | map50_95 | classification/test images that have a label | 383 | 0 | 0.3632 | 0.3552 |
| yolov8n | precision | classification/test images that have a label | 383 | 0 | 0.7311 | 0.7466 |
| yolov8n | recall | classification/test images that have a label | 383 | 0 | 0.6443 | 0.6481 |
| yolov8s | map50 | images/test as on disk | 250 | 118 | 0.239 | 0.6422 |
| yolov8s | map50_95 | images/test as on disk | 250 | 118 | 0.112 | 0.3417 |
| yolov8s | precision | images/test as on disk | 250 | 118 | 0.2932 | 0.6447 |
| yolov8s | recall | images/test as on disk | 250 | 118 | 0.625 | 0.7055 |
| yolov8s | map50 | classification/test images that have a label | 383 | 0 | 0.6479 | 0.6422 |
| yolov8s | map50_95 | classification/test images that have a label | 383 | 0 | 0.3373 | 0.3417 |
| yolov8s | precision | classification/test images that have a label | 383 | 0 | 0.6521 | 0.6447 |
| yolov8s | recall | classification/test images that have a label | 383 | 0 | 0.6907 | 0.7055 |

- The classifiers reproduce the published values to four decimals.
- YOLO is close to the published values on the test images that have a label. The published image set is not exactly recoverable from the files on disk.
- YOLO is far from the published values on `images/test` as it is on disk, where many images have no label file and are counted as background. Do not use that folder and `labels/test` together for evaluation.

## Method

- **Classifiers:** `models/cnn/onnx/KSDD2_*_fp32_sanitized.onnx` with ONNX Runtime on CPU. Preprocessing as in notebook 03: RGB, resize to 224x224, ImageNet mean and std. Class order `[defective, non_defective]`; the true label is the parent folder name.
- **YOLO:** `models/yolo/full/KSDD2_*_best.pt`, `model.val` with conf 0.001 and iou 0.7, on CPU. Images and labels were copied to a temporary directory; labels were matched by file stem, ignoring case.
- **Confidence intervals:** percentile bootstrap, 1000 resamples of images, seed 42. With so few defective images, an upper bound of 1.0 does not mean recall is known to be near perfect.
- **Software:** Python 3.14.4, ultralytics 8.4.230, torch 2.15.0 (CPU), torchvision 0.29.2, onnxruntime 1.32.0. These are not the versions used in Colab.

## Files added

All files are new; nothing under `results/` was edited.

| File | Content |
|---|---|
| `ksdd2_clean_rescore.csv` | Scores on the clean subset, with and without the validation images |
| `ksdd2_leakage_counts.csv` | Test and clean images found in each train and validation source |
| `ksdd2_label_coverage.csv` | Images with and without a label file in `labels/test` |
| `ksdd2_clean_image_notes.csv` | Clean images with a missing label or in validation |
| `ksdd2_reproduction_check.csv` | Rerun against published values |
| `rescore_ksdd2_clean.py` | Script that writes the CSVs; run from the repository root |

NEU-DET classifiers were also re-scored without 5 near-duplicate test crops (800 images, inference only): see `results/corrected/neu_det_clean_rescore.csv`, written by `scripts/rescore_neu_det_clean.py`.
