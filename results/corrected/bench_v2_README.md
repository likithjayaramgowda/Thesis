# Benchmark v2: PyTorch, ONNX FP32 and TFLite FP32 on CPU

Written by `scripts/bench_v2.py`. Inference only; no model was retrained and no original result file was changed. It replaces the withdrawn YOLO TFLite results (`docs/ERRATA.md` finding 1).

## Files

| File | Content |
|---|---|
| `bench_v2.csv` | Latency of the 6 YOLO and 9 CNN models, 3 formats, 1 and 4 threads, with machine, power settings and library versions on every row |
| `bench_v2_yolo_map.csv` | YOLO test-split accuracy in each format |
| `bench_v2_parity.csv` | Raw outputs of ONNX and TFLite compared with PyTorch on the same inputs |

## Method

- **Machine:** 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz, 4 physical cores, Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic. CPU governor `powersave`, energy preference `performance`, power profile `performance`, on AC power.
- **Software:** Python 3.12.16, torch 2.15.0+cpu, onnxruntime 1.32.0, TFLite from tensorflow 2.22.0, ultralytics 8.4.231. The mAP run loads TFLite through ai-edge-litert (version in `bench_v2_yolo_map.csv`).
- **Runs:** each model, format and thread count ran 3 times in a fresh process: 20 warm-up calls (not timed), then 100 timed calls on test images. `median_ms`, `iqr_ms` and `p95_ms` pool the 300 timed calls; `run1_median_ms` to `run3_median_ms` show the runs separately.
- **`model_only`:** input tensor in, output tensor out.
- **`end_to_end`** (YOLO only): image file, letterbox to 640x640, model, NMS (confidence 0.25, IoU 0.45), boxes. All backends share the same NumPy and OpenCV code.
- **Discarded runs:** runs taken while another project was loading the CPU, and runs interrupted by the laptop sleeping, were thrown away and measured again. The 3 runs of a config were therefore not all taken in one sitting.
- **No energy figures** were measured.

## Latency, NEU-DET models

Median ms (IQR). Source: `results/corrected/bench_v2.csv`, which also has the DAGM and KSDD2 models.

### YOLO, model only

| Model | Threads | PyTorch | ONNX FP32 | TFLite FP32 |
|---|---|---|---|---|
| yolov8n | 1 | 103.87 (3.59) | 87.72 (4.52) | 96.42 (3.63) |
| yolov8n | 4 | 56.52 (3.39) | 41.87 (0.52) | 40.18 (0.29) |
| yolov8s | 1 | 307.15 (8.45) | 272.37 (7.42) | 318.35 (7.89) |
| yolov8s | 4 | 148.79 (7.08) | 117.24 (0.86) | 125.50 (0.76) |

### YOLO, end to end

| Model | Threads | PyTorch | ONNX FP32 | TFLite FP32 |
|---|---|---|---|---|
| yolov8n | 1 | 111.32 (6.76) | 91.47 (2.89) | 103.57 (3.91) |
| yolov8n | 4 | 61.54 (3.96) | 49.12 (0.91) | 47.84 (0.61) |
| yolov8s | 1 | 315.04 (16.36) | 278.00 (9.15) | 327.36 (9.20) |
| yolov8s | 4 | 152.67 (3.41) | 124.60 (0.86) | 133.23 (1.03) |

### CNN classifiers, model only

| Model | Threads | PyTorch | ONNX FP32 | TFLite FP32 |
|---|---|---|---|---|
| resnet50 | 1 | 96.87 (3.49) | 71.20 (4.18) | 86.49 (2.99) |
| resnet50 | 4 | 46.51 (1.13) | 28.85 (1.55) | 35.94 (0.55) |
| efficientnet_b0 | 1 | 23.47 (6.34) | 12.47 (1.86) | 12.26 (0.54) |
| efficientnet_b0 | 4 | 18.91 (0.43) | 6.47 (0.24) | 5.75 (0.03) |
| mobilenet_v3_large | 1 | 13.85 (2.82) | 5.66 (0.50) | 6.28 (0.47) |
| mobilenet_v3_large | 4 | 13.86 (0.70) | 3.06 (0.04) | 2.91 (0.03) |

## YOLO accuracy

mAP@50 / mAP@50-95 on the test split, confidence 0.001, IoU 0.7. Source: `results/corrected/bench_v2_yolo_map.csv`.

| Dataset | Model | Images | PyTorch | ONNX FP32 | TFLite FP32 |
|---|---|---|---|---|---|
| NEU-DET | yolov8n | 233 | 0.6732 / 0.3666 | 0.6732 / 0.3666 | 0.6732 / 0.3666 |
| NEU-DET | yolov8s | 233 | 0.6705 / 0.3722 | 0.6705 / 0.3722 | 0.6705 / 0.3722 |
| DAGM | yolov8n | 766 | 1.0000 / 0.6224 | 1.0000 / 0.6224 | 1.0000 / 0.6224 |
| DAGM | yolov8s | 766 | 0.9943 / 0.6152 | 0.9943 / 0.6152 | 0.9943 / 0.6152 |
| KSDD2 | yolov8n | 101 | 0.4659 / 0.2351 | 0.4659 / 0.2351 | 0.4659 / 0.2351 |
| KSDD2 | yolov8s | 101 | 0.5649 / 0.2606 | 0.5649 / 0.2606 | 0.5649 / 0.2606 |

The three formats agree. **These values are not the published ones.** TFLite has a fixed 640x640 input, so all formats were validated at 640x640. `yolo_onnx_validation.csv` and `ksdd2_clean_rescore.csv` used 672x672 (Ultralytics rectangular validation); rerunning the `.pt` weights that way in this environment gave their values again. Compare formats only within one input shape.

KSDD2 uses the 101 labelled images of the leakage-free subset, so treat its values as rough. NEU-DET covers 5 of its 6 classes.

## Output parity

`bench_v2_parity.csv`: over 10 test images per YOLO model, ONNX and TFLite boxes differ from PyTorch by at most 0.0065 px and give the same number of detections. All CNN exports pick the same class as PyTorch on all 100 images tested.

## Limits

- One laptop. Do not compare these latencies with the earlier tables in `results/tables/`, which came from a different setup.
- Run-to-run spread (largest minus smallest run median, relative to the pooled median) is 2.7% for the typical config, but exceeds 19% for the noisiest 5% and reaches 40%. Do not read much into small gaps between formats.
- Threads were limited by each runtime's setting, not pinned to cores.
- Other desktop programs stayed open; `max_load_1min_before_run` records the load.

## Reproduce

From the repository root, with `models/` and `datasets/` present:

    python scripts/bench_v2.py

Finished latency runs are cached in the system temporary directory (`--work`); delete the cache to measure afresh.
