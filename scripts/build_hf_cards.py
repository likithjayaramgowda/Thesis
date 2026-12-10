"""Build hf/, the content of the one Hugging Face model repository: a model card and one folder per dataset.

    hf/README.md
    hf/<dataset>/<dataset>_yolov8n.onnx
    hf/<dataset>/<dataset>_mobilenet_v3_large_fp32_sanitized.onnx

Every result number in the card is read from a CSV under results/corrected/ and cited by path.
Run from anywhere:  python scripts/build_hf_cards.py
Needs only the standard library. The ONNX files come from models/ (local, git-ignored).
"""
import csv
import hashlib
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORR = ROOT / "results" / "corrected"
OUT = ROOT / "hf"
AUTHOR = "Likith Jayaram Gowda"
REPO_URL = "https://github.com/likithjayaramgowda/Thesis"
BLOB_URL = REPO_URL + "/blob/portfolio/"

DATASETS = ["NEU-DET", "DAGM", "KSDD2"]
DET_FILE = "{ds}_yolov8n.onnx"
CLS_FILE = "{ds}_mobilenet_v3_large_fp32_sanitized.onnx"
REPO_NAME = "defect-inspection-models"

DET_CLASSES = {"NEU-DET": ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratched"],
               "DAGM": ["defect"], "KSDD2": ["defect"]}
CLS_CLASSES = {"NEU-DET": ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale"],
               "DAGM": ["defective", "non_defective"], "KSDD2": ["defective", "non_defective"]}

DATASET_CREDITS = {
    "NEU-DET": "NEU surface defect database (NEU-DET), K. Song and Y. Yan, Northeastern University "
               "(http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/). The database page states no licence. "
               "Please cite K. Song and Y. Yan, Applied Surface Science 285 (2013) 858-864, and Y. He, K. Song, Q. Meng "
               "and Y. Yan, IEEE Trans. Instrum. Meas. 69(4) (2020) 1493-1504.",
    "DAGM": "DAGM 2007, Weakly Supervised Learning for Industrial Optical Inspection, M. Wieler, T. Hahn and "
            "F. A. Hamprecht (https://zenodo.org/records/12750201), licence CC BY 4.0.",
    "KSDD2": "KolektorSDD2, J. Bozic, D. Tabernik and D. Skocaj, Computers in Industry (2021) "
             "(https://www.vicos.si/resources/kolektorsdd2/), licence CC BY-NC-SA 4.0 (non-commercial use, "
             "share-alike). Weights trained on this dataset should be used for non-commercial purposes only.",
}
def rows(name):
    with open(CORR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(table, **keys):
    hits = [r for r in table if all(r[k] == v for k, v in keys.items())]
    if len(hits) != 1:
        raise SystemExit(f"expected one row for {keys}, found {len(hits)}")
    return hits[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def num(v, digits=4):
    return f"{float(v):.{digits}f}".rstrip("0").rstrip(".") if v not in ("", None) else "n/a"


def split_text(kind, ds):
    r = pick(rows("model_split_sizes.csv"), model_kind=kind, dataset=ds)
    parts = [f"{k} {r[k] if r[k] else 'not recorded'}" for k in ("train", "val", "test")]
    return f"{', '.join(parts)} ({r['unit']})", r


def interval(r, key):
    return f"{num(r[key + '_ci95_low'])} to {num(r[key + '_ci95_high'])}"


def split_table(ds):
    table = rows("model_split_sizes.csv")
    out = "| Model | Train | Validation | Test | Counted in |\n|---|---|---|---|---|\n"
    for kind, label in (("detector", "Detector"), ("classifier", "Classifier")):
        r = pick(table, model_kind=kind, dataset=ds)
        out += f"| {label} | {r['train'] or 'not recorded'} | {r['val'] or 'not recorded'} | {r['test']} | {r['unit']} |\n"
    return out + "\nSource: `results/corrected/model_split_sizes.csv`.\n"


def detector_table(ds):
    val = pick(rows("yolo_onnx_validation.csv"), dataset=ds, model="yolov8n")
    pub = pick(rows("accuracy_detection.csv"), dataset=ds, model="yolov8n")
    return (
        "| Detector evaluation | Images | mAP@50 | mAP@50-95 | Precision | Recall | Source |\n|---|---|---|---|---|---|---|\n"
        f"| This ONNX file, {val['evaluation_set']} | {val['n_images']} | {num(val['onnx_fp32_map50'])} | {num(val['onnx_fp32_map50_95'])} | "
        f"{num(val['onnx_fp32_precision'])} | {num(val['onnx_fp32_recall'])} | `results/corrected/yolo_onnx_validation.csv` |\n"
        f"| PyTorch weights, {pub['evaluation_set']} | {pub['n_samples']} | {num(pub['map50'])} | {num(pub['map50_95'])} | "
        f"{num(pub['precision'])} | {num(pub['recall'])} | `results/corrected/accuracy_detection.csv` |\n\n"
        f"The ONNX row was run at confidence {val['conf']}, IoU {val['iou']}, input {val['input_shape']}.\n")


def classifier_table(ds):
    acc = pick(rows("accuracy_classification.csv"), dataset=ds, model="mobilenet_v3_large")
    chk = pick(rows("demo_preprocessing_check.csv"), dataset=ds, model="mobilenet_v3_large")
    out = ("| Classifier evaluation | Samples | Accuracy | Macro-F1 | Source |\n|---|---|---|---|---|\n"
           f"| {acc['format']}, {acc['evaluation_set']} | {acc['n_samples']} | {num(acc['test_accuracy'])} | {num(acc['test_f1_macro'])} | "
           "`results/corrected/accuracy_classification.csv` |\n")
    if acc["format"] == "pytorch":
        out += (f"\nThe scores above are for the PyTorch weights. This ONNX file, run with the preprocessing below, gets accuracy "
                f"{num(chk['accuracy'])} on {chk['n_images']} images (`results/corrected/demo_preprocessing_check.csv`).\n")
    return out


def neu_section():
    acc = pick(rows("accuracy_classification.csv"), dataset="NEU-DET", model="mobilenet_v3_large")
    n = pick(rows("neu_det_clean_rescore.csv"), model="mobilenet_v3_large")
    return f"""## NEU-DET (hot-rolled steel strip)

- **Detector** (`NEU-DET/NEU-DET_yolov8n.onnx`): boxes around surface defects. It has six output channels, in this order: {', '.join(f'`{c}`' for c in DET_CLASSES['NEU-DET'])}. `scratched` has no training boxes.
- **Classifier** (`NEU-DET/NEU-DET_mobilenet_v3_large_fp32_sanitized.onnx`): the defect type of an image or crop, in this order: {', '.join(f'`{c}`' for c in CLS_CLASSES['NEU-DET'])}. There is no defect-free class.

### Split sizes used

{split_table('NEU-DET')}
Classifier samples are full images plus crops: the {acc['n_samples']} test samples come from {acc['n_source_images']} images.

### Test metrics

{detector_table('NEU-DET')}
{classifier_table('NEU-DET')}
### Limits

- Covers {acc['num_classes']} of the {len(DET_CLASSES['NEU-DET'])} NEU-DET classes; `scratched` was dropped in preprocessing (`docs/ERRATA.md`, finding 3).
- Classifier accuracy is measured over correlated samples (crops of the same images).
- {n['n_removed']} near-duplicate test crops were found. Without them classifier accuracy is {num(n['accuracy'])} against {num(n['published_accuracy'])} published (`results/corrected/neu_det_clean_rescore.csv`). The detector was not re-scored.
"""


def dagm_section():
    return f"""## DAGM (DAGM 2007, synthetic textured surfaces)

- **Detector** (`DAGM/DAGM_yolov8n.onnx`): boxes around defects. One class: `defect`.
- **Classifier** (`DAGM/DAGM_mobilenet_v3_large_fp32_sanitized.onnx`): the whole image as `defective` or `non_defective`, in that order.

### Split sizes used

{split_table('DAGM')}
These are smaller than the sizes the preprocessing notebook reported; fewer files were present when the models ran (`docs/ERRATA.md`, finding 4).

### Test metrics

{detector_table('DAGM')}
{classifier_table('DAGM')}
### Limits

- The reported dataset sizes and split ratio in the thesis are wrong for DAGM (`docs/ERRATA.md`, finding 4).
- Boxes were derived from masks by thresholding and bounding rectangles, not drawn by hand (`docs/ERRATA.md`, smaller mismatches).
"""


def ksdd2_section():
    acc = pick(rows("accuracy_classification.csv"), dataset="KSDD2", model="mobilenet_v3_large")
    det = pick(rows("accuracy_detection.csv"), dataset="KSDD2", model="yolov8n")
    res = pick(rows("ksdd2_clean_rescore.csv"), model="mobilenet_v3_large", subset="clean")
    leak = rows("ksdd2_leakage_counts.csv")
    yolo = pick(leak, source="datasets/KSDD2/labels/train.cache")
    cls = pick(leak, source="datasets/KSDD2/classification/train")
    val = pick(leak, source="datasets/KSDD2/classification/val")
    cov = [r for r in rows("ksdd2_label_coverage.csv") if r["set"] == "clean"]
    unlabelled = sum(int(r["without_label"]) for r in cov)
    return f"""## KSDD2 (KolektorSDD2, surfaces of industrial production items)

- **Detector** (`KSDD2/KSDD2_yolov8n.onnx`): boxes around defects. One class: `defect`.
- **Classifier** (`KSDD2/KSDD2_mobilenet_v3_large_fp32_sanitized.onnx`): the whole image as `defective` or `non_defective`, in that order.

### Split sizes used

{split_table('KSDD2')}
The training sets contain duplicates and test images (see below).

### Test images leaked into training

A second preprocessing run added copies of the dataset under lowercase file names, and they landed in other splits. As a result {yolo['full_test_images_found']} of {yolo['full_test_images']} test images are in the detector's training file list, and at least {cls['full_test_images_found']} are in classifier training (`results/corrected/ksdd2_leakage_counts.csv`). **The published KSDD2 test scores include images seen in training and are not shown here.**

The scores below use only the **clean subset**: the {cls['clean_images']} test images not found in any training source. {val['clean_images_found']} of them were in the validation split used to select checkpoints, so they are not fully held out.

### Test metrics (clean subset)

| Classifier (ONNX FP32) | Value | 95% CI |
|---|---|---|
| Accuracy | {num(acc['test_accuracy'])} | {interval(acc, 'accuracy')} |
| Defective recall | {num(acc['defective_recall'])} | {interval(acc, 'defective_recall')} |
| Defective precision | {num(res['defective_precision'])} | not computed |
| Macro-F1 | {num(acc['test_f1_macro'])} | not computed |

{acc['n_samples']} images, {acc['n_defective']} of them defective. Sources: `results/corrected/accuracy_classification.csv`, `results/corrected/ksdd2_clean_rescore.csv`. Intervals are a percentile bootstrap over images.

{detector_table('KSDD2')}
Detection covers {det['n_samples']} images ({det['n_defective']} defective) because {unlabelled} clean images have no label file (`results/corrected/ksdd2_label_coverage.csv`). No confidence intervals were computed for detection.

### Limits

- The sample is very small. Do not rank models on these figures.
- The scores do not measure the effect of the leakage: the clean subset differs from the full test set in size and class mix.
- The class-balanced sampler and class-weighted loss together over-correct, so defective precision is low against recall (`docs/ERRATA.md`, smaller mismatches).
"""


def link_repo_paths(text):
    """Turns each `docs/...`, `results/...` or `demo/...` path into a link to that file on GitHub."""
    return re.sub(r"`((?:docs|results|demo)/[\w./-]+)`", lambda m: f"[`{m[1]}`]({BLOB_URL}{m[1]})", text)


def card():
    files = "| File | Size (bytes) | SHA-256 |\n|---|---|---|\n"
    for ds in DATASETS:
        for tmpl in (DET_FILE, CLS_FILE):
            f = OUT / ds / tmpl.format(ds=ds)
            files += f"| `{ds}/{f.name}` | {f.stat().st_size} | `{sha256(f)}` |\n"
    credits = "\n".join(f"- **{ds}:** {DATASET_CREDITS[ds]}" for ds in DATASETS)
    return f"""---
license: agpl-3.0
library_name: onnx
tags:
- onnx
- object-detection
- image-classification
- defect-detection
---
# Surface defect inspection models

Six ONNX models for surface defect inspection: a YOLOv8n **detector** and a MobileNetV3-Large **classifier** for each of three public datasets. They come from the master thesis *Computer Vision and Deep Learning for Real-Time Quality Inspection in Manufacturing* by {AUTHOR}.

**Intended use: demo and education only.** Not for production inspection, quality decisions or safety use.

Author: {AUTHOR}. [Source code, demo and thesis]({BLOB_URL}README.md).

## Files

{files}
{neu_section()}
{dagm_section()}
{ksdd2_section()}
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

Reference code: `demo/src/lib/preprocess.ts` and `demo/src/lib/detect.ts`.

## Limits that apply to all models

From `docs/ERRATA.md`; read it before citing any number.

- Each model learnt one public benchmark dataset. It knows nothing about other materials, cameras, lighting or defect types.
- Detector mAP is measured at a very low confidence threshold. At the demo's threshold of 0.25, precision and recall differ (finding 2).
- The two-stage pipeline (detector, then classifier on crops) was timed but never scored for accuracy. On DAGM and KSDD2 the classifier was trained on whole images, not crops (finding 10).
- Training runs are not fully documented: the repository does not show the runs that produced these weights, and the stated epoch counts disagree (smaller mismatches).

## Datasets and credits

No images are included in this repository.

{credits}

## Licence

AGPL-3.0. The datasets keep their own terms, listed above. KSDD2 is CC BY-NC-SA 4.0, so use the KSDD2 models for non-commercial purposes only.
"""


def main():
    for ds in DATASETS:
        (OUT / ds).mkdir(parents=True, exist_ok=True)
        for src_dir, tmpl in (("yolo", DET_FILE), ("cnn", CLS_FILE)):
            src = ROOT / "models" / src_dir / "onnx" / tmpl.format(ds=ds)
            if not src.exists():
                raise SystemExit(f"missing {src}")
            dst = OUT / ds / src.name
            if not dst.exists() or sha256(dst) != sha256(src):
                shutil.copy2(src, dst)
    (OUT / "README.md").write_text(link_repo_paths(card()), encoding="utf-8")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"{f.stat().st_size:>10}  {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
