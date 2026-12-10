# Surface defect inspection

I trained models to find surface defects in manufacturing images, put them in a browser demo and a Docker API, then audited my own thesis results and published what was wrong.

By Likith Jayaram Gowda. This is my master thesis, *Computer Vision and Deep Learning for Real-Time Quality Inspection in Manufacturing*.

## Demo

**[Try it in your browser](https://defect-inspection-bk0.pages.dev/)** · [Where it fails](https://defect-inspection-bk0.pages.dev/failures.html)

![The demo running NEU-DET images down the conveyor, showing each defect type, box and latency](docs/img/demo.gif)

*A screen recording of the NEU-DET run line. The speeds shown are from the machine that recorded it; see [CPU speed](#cpu-speed) for benchmarks.*

## What it does

- **Finds and names defects** with a YOLOv8n detector and a MobileNetV3-Large classifier, trained separately on three public datasets: NEU-DET (hot-rolled steel), DAGM 2007 (synthetic textures) and KSDD2 (industrial parts).
- **Runs in the browser** on WebAssembly, so images never leave your device. Its outputs are checked against the Python pipeline ([`results/corrected/demo_browser_parity.csv`](results/corrected/demo_browser_parity.csv)).
- **Runs as a Docker API** (FastAPI and ONNX Runtime, no PyTorch) that returns boxes, classes, a verdict and the latency of each stage.

## How it works

<a href="https://defect-inspection-bk0.pages.dev/how.html"><img src="docs/img/pipeline.svg" alt="Animated pipeline diagram. Offline: three datasets, split and leakage check, training, export to ONNX and TFLite, benchmark and audit. In the browser: image, preprocessing, ONNX Runtime Web, NMS, boxes and class, verdict, with models fetched from Hugging Face."></a>

<details>
<summary>Text version</summary>

```mermaid
flowchart TB
  subgraph offline["Offline (thesis)"]
    direction TB
    D["Datasets<br/>NEU-DET, DAGM, KSDD2"] --> S["Split + leakage check<br/>(check added in my audit)"]
    S --> T["Train<br/>YOLOv8n / s<br/>ResNet-50, EfficientNet-B0, MobileNetV3-L"]
    T --> E["Export<br/>ONNX, TFLite"]
    E --> B["Benchmark + audit<br/>results/corrected"]
  end
  subgraph live["Live demo (browser)"]
    direction TB
    I["Image"] --> P["Preprocess<br/>YOLO: letterbox 640<br/>classifier: antialiased resize 224"]
    P --> R["ONNX Runtime Web<br/>WebAssembly, in a Web Worker"]
    H[("Models on<br/>Hugging Face")] -. fetched .-> R
    R --> N["NMS"]
    N --> O["Boxes + class"]
    O --> V["Verdict"]
  end
```

</details>

## Results

These are the corrected figures. Read [docs/ERRATA.md](docs/ERRATA.md) before citing anything from the thesis.

- NEU-DET results cover 5 of its 6 classes.
- KSDD2 is scored only on the test images that did not leak into training. That sample is small, so don't rank models on it.

### Detection

Source: [`results/corrected/accuracy_detection.csv`](results/corrected/accuracy_detection.csv)

| Dataset | Model | Test images | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| NEU-DET | YOLOv8n | 233 | 0.7235 | 0.4000 | 0.6336 | 0.7187 |
| NEU-DET | YOLOv8s | 233 | 0.7191 | 0.4047 | 0.6812 | 0.6813 |
| DAGM | YOLOv8n | 766 | 0.9910 | 0.6363 | 0.9641 | 1.0000 |
| DAGM | YOLOv8s | 766 | 0.9931 | 0.6223 | 0.9674 | 0.9898 |
| KSDD2 (clean subset) | YOLOv8n | 101 | 0.5502 | 0.2472 | 0.7040 | 0.5455 |
| KSDD2 (clean subset) | YOLOv8s | 101 | 0.5410 | 0.2631 | 0.5720 | 0.6364 |

These headline values come from validation at the training image size setting (`imgsz=640`). The demo and API feed the detector a fixed 640×640 image, which gives different values; see [accuracy at 640×640](#accuracy-at-640640).

### Classification

Source: [`results/corrected/accuracy_classification.csv`](results/corrected/accuracy_classification.csv)

| Dataset | Model | Test samples | Accuracy | Macro-F1 |
|---|---|---|---|---|
| NEU-DET | ResNet-50 | 805 | 0.9988 | 0.9990 |
| NEU-DET | EfficientNet-B0 | 805 | 0.9851 | 0.9855 |
| NEU-DET | MobileNetV3-Large | 805 | 0.9863 | 0.9857 |
| DAGM | ResNet-50 | 766 | 0.9948 | 0.9882 |
| DAGM | EfficientNet-B0 | 766 | 0.8629 | 0.7499 |
| DAGM | MobileNetV3-Large | 766 | 0.9634 | 0.9159 |
| KSDD2 (clean subset) | ResNet-50 | 136 | 0.9485 | 0.8905 |
| KSDD2 (clean subset) | EfficientNet-B0 | 136 | 0.9118 | 0.8373 |
| KSDD2 (clean subset) | MobileNetV3-Large | 136 | 0.9265 | 0.8592 |

The 805 NEU-DET samples are full images plus crops from 233 images, so they are not independent.

## Where it fails

The [Where it fails](https://defect-inspection-bk0.pages.dev/failures.html) page shows the worst misses and false alarms of the demo models, with Grad-CAM heatmaps for the classifier.

Counts at detector confidence 0.25; a box counts as found if the class matches and IoU is at least 0.5. Source: [`results/corrected/failure_counts.csv`](results/corrected/failure_counts.csv)

| Dataset | Images | Labelled boxes missed | Predicted boxes that match nothing | Defective images the classifier passed | Good images the classifier rejected |
|---|---|---|---|---|---|
| NEU-DET | 233 | 178 of 572 | 154 of 548 | no good images in this dataset | no good images in this dataset |
| DAGM | 766 | 0 of 98 | 1 of 99 | 17 of 98 | 11 of 668 |
| KSDD2 (clean subset) | 136 | 5 of 11 | 3 of 9 | 1 of 17 | 9 of 119 |

**NEU-DET behaves like a classification dataset.** The detector misses 31% of the labelled boxes (178 of 572), while the classifier is wrong on only 11 of 805 samples ([`failure_counts.csv`](results/corrected/failure_counts.csv)), an accuracy of 0.9863 ([`accuracy_classification.csv`](results/corrected/accuracy_classification.csv)). Naming the defect type works far better than locating each defect, so the demo leads with the classifier's answer and treats the boxes as approximate.

## CPU speed

Benchmark v2, NEU-DET models, median milliseconds per image on a laptop CPU (Intel i7-1165G7). Source: [`results/corrected/bench_v2.csv`](results/corrected/bench_v2.csv); method in [`bench_v2_README.md`](results/corrected/bench_v2_README.md).

Timing scope:

- **End to end:** image file in, boxes out (read, resize, model, NMS). Detector only; it does not include the classifier.
- **Model only:** input tensor in, output tensor out.

These are native timings, not browser timings. Only compare numbers within the same scope.

| Model | Scope | Threads | PyTorch | ONNX FP32 | TFLite FP32 |
|---|---|---|---|---|---|
| YOLOv8n | end to end | 1 | 111.32 | 91.47 | 103.57 |
| YOLOv8n | end to end | 4 | 61.54 | 49.12 | 47.84 |
| YOLOv8s | end to end | 4 | 152.67 | 124.60 | 133.23 |
| YOLOv8n | model only | 4 | 56.52 | 41.87 | 40.18 |
| YOLOv8s | model only | 4 | 148.79 | 117.24 | 125.50 |
| ResNet-50 | model only | 4 | 46.51 | 28.85 | 35.94 |
| EfficientNet-B0 | model only | 4 | 18.91 | 6.47 | 5.75 |
| MobileNetV3-Large | model only | 1 | 13.85 | 5.66 | 6.28 |
| MobileNetV3-Large | model only | 4 | 13.86 | 3.06 | 2.91 |

### Accuracy at 640×640

All three formats give the same mAP, so converting the detector costs no accuracy. These values use the demo's 640×640 input; the headline table above does not. mAP@50, source: [`results/corrected/bench_v2_yolo_map.csv`](results/corrected/bench_v2_yolo_map.csv)

| Dataset | Model | Images | PyTorch | ONNX FP32 | TFLite FP32 |
|---|---|---|---|---|---|
| NEU-DET | YOLOv8n | 233 | 0.6732 | 0.6732 | 0.6732 |
| NEU-DET | YOLOv8s | 233 | 0.6705 | 0.6705 | 0.6705 |
| DAGM | YOLOv8n | 766 | 1.0000 | 1.0000 | 1.0000 |
| DAGM | YOLOv8s | 766 | 0.9943 | 0.9943 | 0.9943 |
| KSDD2 (clean subset) | YOLOv8n | 101 | 0.4659 | 0.4659 | 0.4659 |
| KSDD2 (clean subset) | YOLOv8s | 101 | 0.5649 | 0.5649 | 0.5649 |

## What I found and fixed

I audited my own thesis after submitting it. The full list is in [docs/ERRATA.md](docs/ERRATA.md).

- **Test data leaked into training.** A second preprocessing run copied KSDD2 under lowercase file names, putting 365 of 501 test images into detector training ([`ksdd2_leakage_counts.csv`](results/corrected/ksdd2_leakage_counts.csv)). I re-scored the models on the images that did not leak ([`ksdd2_clean_rescore.csv`](results/corrected/ksdd2_clean_rescore.csv)).
- **The TFLite benchmark ran the wrong model.** A file search picked up the same file for every run, and I had reported that TFLite conversion destroyed accuracy. With the correct files, TFLite matches PyTorch ([`bench_v2_yolo_map.csv`](results/corrected/bench_v2_yolo_map.csv)).
- **Some mAP values were computed with the wrong threshold.** My local script cut detections at confidence 0.25, which put KSDD2 YOLOv8n at 0.3274 ([`yolo_cpu_inference.csv`](results/tables/yolo_cpu_inference.csv)) against 0.6673 at the standard setting ([`yolo_test_results.csv`](results/Colab_results/results/tables/yolo_test_results.csv)). Both figures predate the leakage fix; use the tables above.
- **The speed comparison was not like for like.** PyTorch was timed end to end, ONNX on the model alone, and thread counts differed between formats. I re-timed all formats with matching scope and fixed threads ([`bench_v2.csv`](results/corrected/bench_v2.csv)).
- **A whole defect class was missing.** NEU-DET's scratches class was dropped in preprocessing, most likely because of a label name mismatch. This one is not fixed, because it needs retraining; every NEU-DET result here covers the other 5 classes.

## Limits

- This is a research and demo project, not a production inspection system.
- Each model learnt one benchmark dataset. I have not tested it on other materials, cameras or lighting.
- KSDD2 results rest on 136 images (17 defective) for classification and 101 (11 defective) for detection ([`accuracy_classification.csv`](results/corrected/accuracy_classification.csv), [`accuracy_detection.csv`](results/corrected/accuracy_detection.csv)). A few of them were in the validation split.
- The detector-then-classifier pipeline was timed but never scored for accuracy as a whole.
- I did not measure energy use. The energy figures in the thesis are a CPU-time proxy, not power measurements.

## Run it locally

### Docker API

The model weights are not in this repository. Download them once (needs Python):

```bash
python -m api.fetch_models https://huggingface.co/likithjayaramgowda234/defect-inspection-models/resolve/main downloaded-models
```

Then build, run and send an image:

```bash
docker build -f api/Dockerfile -t defect-api .
docker run -d -p 8000:8000 -v "$PWD/downloaded-models:/models:ro" defect-api
curl -F dataset=KSDD2 -F image=@demo/public/samples/KSDD2/ksdd2_Train_12070.jpg http://127.0.0.1:8000/inspect
```

Give the service a few seconds to start before the `curl`. Details are in [api/README.md](api/README.md).

### Browser demo

Needs Node 22.

```bash
cd demo
npm install
VITE_MODEL_BASE_URL=https://huggingface.co/likithjayaramgowda234/defect-inspection-models/resolve/main npm run dev
```

Then open http://localhost:5173. Details are in [demo/README.md](demo/README.md).

### Repository layout

| Folder | Content |
|---|---|
| `colab_notebooks/` | Data preparation, training and export, as submitted |
| `local_inference/` | CPU benchmark scripts, as submitted |
| `demo/` | Browser demo |
| `api/` | Docker API |
| `results/` | Original results; corrections are in `results/corrected/` |
| `scripts/`, `tools/` | Re-scoring, benchmark v2 and demo tooling |

## Thesis

[Read the thesis (PDF)](Computer%20Vision%20and%20Deep%20Learning%20for%20Real%20time%20Inspection%20%283121844%29.pdf). It is the version I submitted, so it still contains the errors listed in [docs/ERRATA.md](docs/ERRATA.md).

The repository as it was when I submitted the thesis is tagged [`thesis-submitted`](https://github.com/likithjayaramgowda/Thesis/tree/thesis-submitted).

## Citation

```bibtex
@misc{gowda2026inspection,
  author       = {Likith Jayaram Gowda},
  title        = {Computer Vision and Deep Learning for Real-Time Quality Inspection in Manufacturing},
  year         = {2026},
  howpublished = {\url{https://github.com/likithjayaramgowda/Thesis}},
  note         = {Master's thesis}
}
```

## Data and licence

- [NEU-DET](http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/): Song and Yan (2013); He et al. (2020). The database page states no licence.
- [DAGM 2007](https://zenodo.org/records/12750201): Wieler, Hahn and Hamprecht. CC BY 4.0.
- [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/): Božič, Tabernik and Skočaj (2021). CC BY-NC-SA 4.0 (non-commercial use).

Copyright (C) 2026 Likith Jayaram Gowda. The code, the demo and the YOLOv8 weights are licensed under the GNU Affero General Public License v3.0 ([LICENSE](LICENSE)). The datasets keep their own licences; weights trained on KSDD2 should be used for non-commercial purposes only.
