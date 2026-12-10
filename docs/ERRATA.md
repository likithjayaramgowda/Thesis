# Errata

Known errors and overclaims in the thesis, the README and the benchmarking code. The ten numbered findings are in the benchmarking and reporting layer, so they can be addressed without retraining.

**Status:** this page records the problems. `README.md` has since been rewritten with corrected figures, so mentions of "the README" below refer to the earlier version. Unless an entry says otherwise, the thesis PDF, scripts, figures and original CSVs have not been changed. "Correction" describes how each statement should be read, or what remains to be done.

All energy figures are a **CPU-time proxy** (15 W × CPU share × time), not a power measurement.

Paths: `local/` means `results/tables/`, `colab/` means `results/Colab_results/results/tables/`.

## Findings

### 1. High: YOLO TFLite benchmarks ran the wrong model

- **Problem:** notebook 04, cell 2 takes the first match of a recursive `*.tflite` search under `models/yolo/full/`, so the same file is copied for every run.
- **Evidence:** every `yolo/tflite/` file is 12.28 MB, while the YOLOv8s float32 exports are about 44.8 MB (`colab/optimization_summary.csv`). NEU-DET YOLOv8n and YOLOv8s score identically, and DAGM and KSDD2 score 0.000 (`local/yolo_cpu_inference.csv`).
- **Affects:** the "TFLite drops mean mAP@50 from 0.668 to 0.227" finding (`local/format_comparison.csv`), every YOLO TFLite latency and energy-proxy row, and the TFLite Pareto points.
- **Correction:** all earlier YOLO TFLite results are **withdrawn**. Use the replacements below.
- **Withdrawn:**

| Where | What is withdrawn |
|---|---|
| `local/yolo_cpu_inference.csv` | 6 YOLO TFLite rows (accuracy) |
| `local/performance_all_models.csv` | 6 YOLO TFLite rows (latency) |
| `local/energy_estimation.csv` | 6 YOLO TFLite rows (CPU-time proxy) |
| `local/master_results_yolo.csv`, `local/master_results_all.csv` | 6 YOLO TFLite rows each |
| `local/yolo_pareto_acc_vs_energy.csv` | 2 YOLO TFLite rows |
| `local/format_comparison.csv` | The `yolo,tflite` row (mean mAP@50 0.2271, mean latency 84.2017 ms) |
| `README.md` | YOLO TFLite rows in the local CPU and format comparison tables, and the statements that YOLO TFLite export loses accuracy |
| Figures and thesis | Every YOLO TFLite value, point or bar, and conclusions drawn from them |

- **Done:** the six correct `models/yolo/full/<run>_best_saved_model/<run>_best_float32.tflite` files were validated on the test split at confidence 0.001 and IoU 0.7. mAP@50 and mAP@50-95 match PyTorch and ONNX FP32 to four decimals for all six (`results/corrected/bench_v2_yolo_map.csv`). The TFLite accuracy drop came from the wrong files, not from the conversion. All formats there use a 640x640 input, so the values differ from those validated at 672x672.
- **Done:** latency of the correct files, next to PyTorch and ONNX FP32 at 1 and 4 threads (`results/corrected/bench_v2.csv`; method in `results/corrected/bench_v2_README.md`). It was measured on a different machine from the withdrawn timings, so do not mix the two in one table.
- **Done:** `README.md` was rewritten without the withdrawn rows and statements.
- **Not changed:** the other files in the table above keep their old values. No new energy figures were produced.

### 2. High: local mAP used a 0.25 confidence cut

- **Problem:** `local_inference/run_cpu_inference_yolo.py` passes confidence 0.25 and IoU 0.45 to `model.val()`. Ultralytics validates at 0.001 and 0.7 by default.
- **Evidence:** KSDD2 YOLOv8n scores 0.6673 mAP@50 in the Colab test run (`colab/yolo_test_results.csv`) but 0.3274 locally (`local/yolo_cpu_inference.csv`).
- **Affects:** the thesis quotes the cut values (99.5% DAGM and 71.5% NEU-DET in the abstract, 32.7% KSDD2 in the results and discussion).
- **Correction:** YOLOv8n test mAP@50 is 0.6673 on KSDD2, 0.9910 on DAGM and 0.7235 on NEU-DET (`colab/yolo_test_results.csv`). Local runs should be read only as behaviour at confidence 0.25.

### 3. High: the NEU-DET scratches class was dropped

- **Problem:** notebook 01, cell 7 matches labels against `scratched`. The NEU annotations most likely say `scratches` (not confirmed against the raw files), so no box matches and those images are skipped.
- **Evidence:** the `scratched` row and column of the YOLO confusion matrix are empty (`results/Colab_results/results/figures/FIG_YOLO_ConfusionMatrix_NEU-DET_yolov8n.png`). The CNN per-class report has 5 classes (`colab/TABLE_CNN_PerClassReport.csv`).
- **Affects:** all NEU-DET results, detection and classification. The thesis says all 6 classes were used for detection, captions classification figures as 6-class, and says one class was excluded without saying why.
- **Correction:** read every NEU-DET result as covering 5 of 6 classes. Covering all 6 would require retraining.

### 4. High: dataset sizes differ from what the models saw

- **DAGM:** notebook 01 reports 4,830 / 1,035 / 1,035 images (train / val / test), but notebook 03 found 3,616 / 771 / 766, and the YOLO test run in notebook 02 found 766. The likely cause is files that never synced to Drive.
- **KSDD2:** the processed set has 5,715 images (notebook 01) for a dataset of 3,335. Train has about twice the expected images and 498 defective ones, exactly twice the expected 249. Two of the 503 test images have no label (notebook 02).
- **Affects:** the reported sizes and the "70/15/15" split are wrong for both datasets. KSDD2 duplicates are harmless if confined to train, but are leakage if they reach val or test.
- **Correction:** quote the counts the models saw. Treat KSDD2 results as unconfirmed until a file-hash check has ruled out duplicates across splits.

### 5. Medium: "ONNX INT8 fails on this CPU" contradicts the CSVs

- **Problem:** `measure_performance.py` records an error (`ConvInteger` not implemented) for all 15 INT8 models (`local/performance_all_models.csv`), but the energy, accuracy and combined-pipeline CSVs show INT8 files running.
- **Evidence:** in `local/energy_estimation.csv`, INT8 is about 8 to 15 times slower than FP32.
- **Likely cause:** the scripts ran under different onnxruntime versions. onnxruntime 1.29 runs this operator.
- **Also:** dynamic quantization is the wrong method for these CNNs. NEU-DET EfficientNet-B0 fell to 24% accuracy (`local/cnn_cpu_inference.csv`).
- **Correction:** do not read the failure as a limit of the CPU. Static, calibrated INT8 has not been tried.

### 6. Medium: the energy proxy mostly reflects thread count

- **Problem:** TFLite ran on one thread (average CPU about 8 to 16% of a 12-thread CPU), while ONNX Runtime used most cores (about 62 to 89%) (`local/energy_estimation.csv`).
- **Affects:** "TFLite uses 2 to 6 times less energy" is an artifact, and ONNX and TFLite latencies are not like for like.
- **Correction:** read energy values only as a CPU-time proxy. A fair comparison needs fixed thread counts.
- **Done:** latency was re-measured with every format fixed at 1 and at 4 threads (`results/corrected/bench_v2.csv`). The energy proxy was not recomputed.

### 7. Medium: PyTorch and ONNX YOLO timings cover different work

- **Problem:** PyTorch timing is Ultralytics end to end (letterbox, model, NMS). ONNX and TFLite timing is a bare model call on a random tensor.
- **Affects:** the ONNX speed advantage (mean 89.93 ms against 124.86 ms, `local/format_comparison.csv`) is inflated by the pre- and post-processing time.
- **Correction:** do not compare these numbers. Both need to be timed end to end, or both model only.
- **Done:** PyTorch, ONNX FP32 and TFLite FP32 were timed both model only and end to end, with shared pre- and post-processing (`results/corrected/bench_v2.csv`).

### 8. Medium: the best-model ranking cannot pick YOLO ONNX

- **Problem:** `compare_results.py` merges on format name, but the accuracy CSV says `onnx` and the latency and energy CSVs say `onnx_fp32`. DAGM and KSDD2 INT8 rows were parsed as model `int8`.
- **Affects:** ONNX rows have no latency, so `local/best_models_summary.csv` picks PyTorch for detection.
- **Correction:** disregard the YOLO ranking in `local/best_models_summary.csv`; use `results/corrected/best_models.csv`.
- **Done:** keys are normalised, model names are re-derived and the ranking is rerun (`scripts/build_corrected_tables.py`). `compare_results.py` and the original CSVs are unchanged.
- **Done:** the six YOLO ONNX FP32 exports were validated next to their `.pt` weights at confidence 0.001 and IoU 0.7. mAP@50, mAP@50-95, precision and recall agree to four decimals (`results/corrected/yolo_onnx_validation.csv`). KSDD2 uses the 101 labelled clean-subset images.
- **Note:** in that run, PyTorch mAP on NEU-DET and DAGM differs slightly from the published values (`colab/yolo_test_results.csv`); precision and recall match. The cause has not been checked.
- **Open:** which format ranks best for YOLO. ONNX and PyTorch are ranked separately because their timings cover different work (finding 7).

### 9. Medium: CNN "TensorRT FP16" timings are not verified as TensorRT FP16

- **Problem:** notebook 04b builds `.engine` files, but cell 5 then times an onnxruntime session on the `.onnx` file. It lists the TensorRT and CUDA providers and requests no FP16 option. The log does not show which provider or precision was used.
- **Also:** YOLO TensorRT timings appear dominated by Python overhead. YOLOv8s is faster than YOLOv8n on NEU-DET (`colab/TABLE_TensorRT_Benchmarks.csv`).
- **Correction:** read the CNN figures as ONNX Runtime on a T4 GPU, and do not treat any of these as a TensorRT upper bound.

### 10. Medium: the combined pipeline is timed but never scored

- **Problem:** `run_combined_pipeline.py` times the first 50 test images by file name and never compares outputs with labels. On DAGM and KSDD2 the classifier was trained on whole images (defective or not) but is applied to crops YOLO has already flagged, about 0.1 crops per image.
- **Affects:** "end-to-end under 100 ms" holds only for YOLOv8n in PyTorch on DAGM and KSDD2. On NEU-DET, YOLOv8n takes 104 to 157 ms in PyTorch and 361 to 666 ms in ONNX FP32. With YOLOv8s the ranges are 219 to 341 ms and 725 to 1,000 ms (`local/combined_pipeline_results.csv`). Two runtimes competing for cores is a probable cause of the ONNX slowdown.
- **Correction:** these are speed figures only, with no accuracy behind them. Report latency per stage.

## Leakage checks

No leakage was found in the code. Two checks needed the original data:

- **Done:** whether the KSDD2 duplicates cross splits (finding 4). They do; see below.
- **Open:** why NEU-DET has about 50 more images than 5 classes × 300 would give (1,550 against 1,500).

Duplicate check by dataset (`scripts/check_splits.py`, files on disk only; reports in `results/integrity/`):

- **DAGM:** clean. No exact duplicates across splits; the near matches are texture false positives (max correlation 0.60 over 20,000 sampled pairs, `results/integrity/dagm_near_correlation.csv`).
- **NEU-DET:** 5 near-duplicate test crops, all correctly classified by the three classifiers; after removing them, accuracy and macro-F1 are within 0.0001 of the published values (`results/corrected/neu_det_clean_rescore.csv`).
- **KSDD2:** leakage confirmed and re-scored on the 136 clean images (detectors on the 101 of them that have labels); details below.

### KSDD2: test images leaked into training

365 of 501 test images leaked into YOLO training and at least 37 into classifier training via a second preprocessing run (lowercase file names). Published KSDD2 test scores therefore include images seen in training.

**Evidence:**

- Notebook 01's statistics cell reports 4,667 KSDD2 training images, 498 with boxes. The same cell counts 503 test images; the 501 above are the files in `classification/test`.
- `results/integrity/ksdd2_clean_test.json` lists the 136 test images (17 defective) used as the clean subset.
- `results/corrected/ksdd2_leakage_counts.csv` gives the overlap by file name, ignoring case and `(1)` suffixes: 365 in `labels/train.cache` and 37 in `classification/train`.

**5 of the 136 images were in validation**, so they are free of training leakage but not fully held out.

**Clean-subset results** (`results/corrected/ksdd2_clean_rescore.csv`, `subset = clean`; method and limits in `results/corrected/README.md`):

| Classifier | Images (defective) | Accuracy (95% CI) | Macro-F1 | Defective precision | Defective recall (95% CI) |
|---|---|---|---|---|---|
| ResNet-50 | 136 (17) | 0.9485 (0.9044 to 0.9779) | 0.8905 | 0.75 | 0.8824 (0.6875 to 1.0) |
| EfficientNet-B0 | 136 (17) | 0.9118 (0.8676 to 0.9559) | 0.8373 | 0.5926 | 0.9412 (0.8 to 1.0) |
| MobileNetV3-Large | 136 (17) | 0.9265 (0.8824 to 0.9632) | 0.8592 | 0.64 | 0.9412 (0.8095 to 1.0) |

| Detector | Images (defective) | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|
| YOLOv8n | 101 (11) | 0.5502 | 0.2472 | 0.704 | 0.5455 |
| YOLOv8s | 101 (11) | 0.541 | 0.2631 | 0.572 | 0.6364 |

Detection covers 101 images because 35 of the 136 have no label file in `labels/test`. No confidence intervals were computed for the detection metrics. The samples are small, so do not rank models on these figures.

## Smaller mismatches between thesis, README and code

- **YOLO epochs:** the README and `colab/TABLE_YOLO_Hyperparameters.csv` say 100; the committed notebook 02 says 40. Its committed run skipped training, and notebook 01 skipped processing already on Drive, so the repository does not show the runs that produced those models and datasets.
- **CNN epochs:** the thesis says up to 100 for NEU-DET; the code runs at most 50. The cosine schedule bottoms out at epoch 45, so in any run that goes further the learning rate rises again.
- **Class weighting:** the class-weighted loss applies to all three datasets (the README says KSDD2 only). KSDD2 also oversamples, which over-corrects: defective-class precision is 0.60 to 0.81 against recall of 0.93 to 0.96 (`colab/TABLE_CNN_PerClassReport.csv`).
- **Pruning:** the README says structured 20% with a 1-epoch fine-tune. The code does unstructured 30% with no fine-tune and no evaluation, and file size is unchanged.
- **Export check:** notebook 04 promises to check exported accuracy against 95% of the original, but no cell does. The local CNN script does compare formats.
- **ONNX opset:** given as both 13 and 18. YOLO used 13 and the CNNs 18.
- **Thesis Tables 4.4 to 4.6:** test accuracy is labelled "Validation Accuracy".
- **Thesis Table 4.7:** "Best Accuracy" names MobileNetV3-Large, although ResNet-50 scored higher (`colab/cnn_test_results.csv`).
- **Thesis Table 4.14:** YOLO ONNX rows show 0.10383 Wh per 1,000 frames, which is the ResNet-50 value.
- **Thesis Table 4.2:** the YOLOv8s precision, recall and F1 (0.2604, 0.1512, 0.3333) are its local mAP@50, mAP@50-95 and precision, shifted two columns (`local/yolo_cpu_inference.csv`).
- **DAGM boxes:** the thesis describes high-quantile thresholds and morphological filtering. The code thresholds the mask at 10 and takes bounding rectangles.
- **NEU-DET classification test set:** 805 samples from 233 images (full images plus their crops), so accuracy is measured over correlated samples.
- **README:** it links a missing `docs/thesis_explanation_document.md` and says "4 YOLO models"; there are 6.
- **Video output:** `realtime_simulation.py --save_video` opens a 640×480 writer whatever the frame size, so the MP4 can be empty or broken.
- **Novelty claims:** the "first time in the literature" statements in thesis section 5.2 have not been substantiated and should not be relied on.
