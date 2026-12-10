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

<!-- corrected-tables:start -->
## Corrected tables and ranking

Written by `scripts/build_corrected_tables.py` from existing CSVs; that script runs no model. Findings refer to `docs/ERRATA.md`.

- `accuracy_classification.csv`: NEU-DET and DAGM keep the published test-split values from `TABLE_CNN_ClassificationBenchmark_All.csv` (PyTorch).
- `accuracy_detection.csv`: NEU-DET and DAGM keep the published test-split values from `yolo_test_results.csv` (PyTorch).
- Both accuracy tables: the published KSDD2 rows are replaced by `ksdd2_clean_rescore.csv` rows labelled "clean subset" (classifiers ONNX FP32, detectors PyTorch).
- Both accuracy tables: test-set sizes added with the source of each count; NEU-DET classification has 805 samples from 233 images.
- KSDD2 detection `f1` on the clean subset is calculated here from precision and recall.
- `latency.csv`: built from `performance_all_models.csv`, with `timing_scope` = `end_to_end` (YOLO PyTorch) or `model_only` (ONNX, TFLite); do not compare across scopes (finding 7).
- `latency.csv`: 6 YOLO TFLite rows removed because they timed the wrong file (finding 1).
- `latency.csv`: energy is named `cpu_time_proxy_wh_per_1000`; it is a CPU-time proxy, not a power measurement, and depends on thread count (finding 6).
- `latency.csv`: failed ONNX INT8 timings stay as `error` rows with no latency (finding 5).
- Format key `onnx` is normalised to `onnx_fp32` (finding 8).
- `yolo_local_conf025.csv`: 4 model names written as `int8` (DAGM and KSDD2) are re-derived from `model_path`.
- `yolo_local_conf025.csv`: KSDD2 rows are then left out, because KSDD2 accuracy comes only from the clean-subset re-score.
- `yolo_local_conf025.csv`: YOLO TFLite rows removed; the values use a 0.25 confidence cut and are not ranked (finding 2).
- Ranking input: a row is ranked only if its accuracy was measured in that format; 15 latency rows are left out and listed in `ranking_excluded.csv`.
- `yolo_onnx_validation.csv`: YOLO ONNX FP32 exports and `.pt` weights validated under identical settings (conf 0.001, iou 0.7) by `scripts/validate_yolo_onnx.py`; this step runs models, accuracy only.
- Ranking input: YOLO ONNX FP32 rows are added with the mAP@50 from `yolo_onnx_validation.csv`; PyTorch rows keep the values in `accuracy_detection.csv`.
- `best_models.csv`: YOLO is ranked separately for `end_to_end` (PyTorch) and `model_only` (ONNX FP32), so it does not pick between the two formats; that needs comparable timing.
- Ranking input: the PyTorch values rerun in `yolo_onnx_validation.csv` can differ from the published ones; compare ONNX only with the PyTorch column in the same file.
- Ranking input: NEU-DET and DAGM classifier formats other than PyTorch use `results/tables/cnn_cpu_inference.csv`, whose PyTorch rows match the published values.
- Ranking input: KSDD2 classifier candidates are ONNX FP32 only.
- `best_models.csv`: scoring weights and min-max scaling are those of `local_inference/compare_results.py`, which was not changed; scaling is pooled over all datasets.
- `best_models.csv`: classifier ranking mixes ONNX Runtime and TFLite, which used different thread counts (finding 6).
- `best_models.csv`: KSDD2 rows rest on small clean subsets and should not be used to prefer one model.
- NEU-DET results cover 5 of its 6 classes (finding 3).
<!-- corrected-tables:end -->

`demo_preprocessing_check.csv` (written by `tools/check_demo_preprocessing.py`) confirms that the demo classifier preprocessing gives the same input tensors as notebook 03 and reproduces the MobileNetV3-Large accuracy: published values for NEU-DET and DAGM, clean-subset value for KSDD2.

Three files added for the browser demo in `demo/`. They compare the browser code with the Python code of `tools/make_demo_fixtures.py`; none of them is a new accuracy measurement and no earlier file changed.

- `demo_preprocessing_parity.csv` (written by `demo/tests/unit/letterbox.test.ts`): largest absolute difference between the TypeScript and Python input tensors, starting from the same decoded pixels, for the 48 demo samples and 8 random images of other shapes.
- `demo_browser_parity.csv` (written by `demo/tests/e2e/parity.spec.ts`): every fixture image run in headless Chromium and compared with the fixtures. These rows ran on WebAssembly.
- `demo_browser_parity_webgpu.csv` (same test with `PW_GPU=1`): WebGPU on one machine (Intel Iris Xe, Linux, GPU force-enabled). It records one run, in which DAGM failed. The failure is intermittent, so other runs give other rows.

## Split sizes the published models saw

`results/corrected/model_split_sizes.csv` is new. It collects, per dataset and model kind (detector or classifier), the train, validation and test counts that the training and evaluation notebooks printed, so the Hugging Face model cards can cite them. It changes no existing file.

- **Sources:** each row names its source in the `source` column: the notebook 01 statistics cell, the notebook 02 test evaluation, the notebook 03 dataset cell, or `results/corrected/ksdd2_leakage_counts.csv`. The values were typed in from those notebook outputs; the notebook outputs are in `colab_notebooks/`.
- **DAGM detector:** train and validation counts are empty. Notebook 01 reported 4830 and 1035, but `docs/ERRATA.md` finding 4 shows that fewer files were present when the models ran, and no notebook printed the detector's own counts.
- **KSDD2 detector test:** 503 is the notebook 01 figure; it is not the number of images the published scores were computed on (see the reproduction check above).
- **NEU-DET classifier:** counts are samples (full images plus crops), not images.

## Failure cases of the demo models

`failure_counts.csv` and `failure_cases.csv` are new, written by `tools/make_failure_gallery.py`. Inference only; no earlier file changed. Models: YOLOv8n ONNX and MobileNetV3-L ONNX FP32; the `.pth` weights, used for the Grad-CAM heatmaps, gave the same top-1 class on every classifier test sample (`onnx_pth_class_disagreements`).

A predicted box (confidence 0.25, NMS IoU 0.45) matches a labelled box of the same class at IoU 0.5 or more, one to one. This is a count at one threshold, not mAP.

Source: `results/corrected/failure_counts.csv`.

| Dataset | Subset | Images | Labelled boxes missed | Predicted boxes unmatched | Defective called OK | Good called defective |
|---|---|---|---|---|---|---|
| NEU-DET | full_test | 233 | 178 of 572 | 154 of 548 | - | - |
| DAGM | full_test | 766 | 0 of 98 | 1 of 99 | 17 of 98 | 11 of 668 |
| KSDD2 | full_test | 501 | 13 of 38 | 10 of 35 | 2 of 54 | 29 of 447 |
| KSDD2 | clean | 136 | 5 of 11 | 3 of 9 | 1 of 17 | 9 of 119 |
| KSDD2 | also_in_training | 365 | 8 of 27 | 7 of 26 | 1 of 37 | 20 of 328 |

- **KSDD2 `full_test` includes images seen in training** (`also_in_training` = not in `results/integrity/ksdd2_clean_test.json`). Do not quote it as held-out performance.
- 16 defective KSDD2 images have no box label (`n_defective_without_box_label`). They count for the classifier columns only.
- NEU-DET has no good images. The detector columns use its 233 test images; the classifier was wrong on 11 of 805 samples (`classifier_errors`).
- `failure_cases.csv` lists the 6 worst misses and 6 worst false alarms per dataset, with the sort rule in the script's docstring.
- **Software:** Python 3.14.4, torch 2.15.0 (CPU), torchvision 0.29.2, onnxruntime 1.32.0, opencv 5.1.0, pillow 13.0.0, grad-cam 1.5.7.

## Benchmark v2

`bench_v2.csv`, `bench_v2_yolo_map.csv` and `bench_v2_parity.csv` are new, written by `scripts/bench_v2.py`. Inference only; no earlier result file changed. See `results/corrected/bench_v2_README.md`.
