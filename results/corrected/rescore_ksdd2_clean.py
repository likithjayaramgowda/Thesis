"""Re-score the existing KSDD2 models on the clean test subset. Inference only.

Run from the repository root:  python results/corrected/rescore_ksdd2_clean.py
Reads datasets/ and models/, writes only to results/corrected/ and a temporary directory.
"""
import csv, json, os, re, shutil, tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="ksdd2_clean_"))
os.environ.update(YOLO_CONFIG_DIR=str(TMP / "cfg"), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
(TMP / "cfg").mkdir()

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO, settings

settings.update({"sync": False})

ROOT = Path("datasets/KSDD2")
OUT = Path("results/corrected")
CLASSES = ["defective", "non_defective"]
CNNS = ["resnet50", "efficientnet_b0", "mobilenet_v3_large"]
YOLOS = ["yolov8n", "yolov8s"]
N_BOOT, SEED = 1000, 42

clean = [Path(p) for p in json.loads(Path("results/integrity/ksdd2_clean_test.json").read_text())]
assert len(clean) == 136 and sum(p.parent.name == "defective" for p in clean) == 17


def key(name):
    """File stem, lower-cased, without a '(1)' style duplicate suffix."""
    return re.sub(r"\(\d+\)$", "", Path(name).stem).lower()


# ---- leakage counts (also records which clean images were in validation) ----
full_test = sorted(ROOT.glob("classification/test/*/*.jpg"))
test_keys = {key(p.name) for p in full_test}
clean_keys = {key(p.name) for p in clean}


def cache_names(split):
    # Read file names from the Ultralytics cache as bytes, without unpickling it.
    raw = (ROOT / f"labels/{split}.cache").read_bytes()
    return {m.decode() for m in re.findall(rb"ksdd2_[A-Za-z]+_\d+(?:\(\d+\))?\.jpg", raw)}


sources = {}
for split in ("train", "val"):
    sources[f"labels/{split}.cache"] = cache_names(split)
    sources[f"images/{split}"] = {p.name for p in ROOT.glob(f"images/{split}/*.jpg")}
    sources[f"classification/{split}"] = {p.name for p in ROOT.glob(f"classification/{split}/*/*.jpg")}

leak_rows = []
for name, files in sources.items():
    keys = {key(f) for f in files}
    leak_rows.append({"source": f"datasets/KSDD2/{name}", "files": len(files),
                      "full_test_images": len(test_keys), "full_test_images_found": len(test_keys & keys),
                      "clean_images": len(clean_keys), "clean_images_found": len(clean_keys & keys)})
leak = {r["source"].removeprefix("datasets/KSDD2/"): r for r in leak_rows}
assert leak["labels/train.cache"]["full_test_images_found"] == 365
assert leak["classification/train"]["full_test_images_found"] == 37
assert leak["labels/train.cache"]["clean_images_found"] == 0
assert leak["classification/train"]["clean_images_found"] == 0

val_keys = {key(f) for f in sources["classification/val"] | sources["labels/val.cache"]}
in_val = [p for p in clean if key(p.name) in val_keys]

# ---- labels for YOLO ----
label_by_stem = {p.stem.lower(): p for p in ROOT.glob("labels/test/*.txt")}
missing = [p for p in clean if p.stem.lower() not in label_by_stem]
labelled = [p for p in clean if p.stem.lower() in label_by_stem]

# ---- classifiers ----
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict(session, paths):
    name = session.get_inputs()[0].name
    out = []
    for p in paths:
        x = tf(Image.open(p).convert("RGB")).unsqueeze(0).numpy()
        logits = session.run(None, {name: x})[0]
        assert logits.shape == (1, 2)
        out.append(int(logits.argmax()))
    return np.array(out)


def cls_metrics(y, pred):
    cm = np.array([[np.sum((y == t) & (pred == q)) for q in (0, 1)] for t in (0, 1)])
    prec = [cm[i, i] / max(cm[:, i].sum(), 1) for i in (0, 1)]
    rec = [cm[i, i] / max(cm[i].sum(), 1) for i in (0, 1)]
    f1 = [2 * cm[i, i] / max(cm[:, i].sum() + cm[i].sum(), 1) for i in (0, 1)]
    return {"accuracy": np.mean(y == pred), "f1_macro": np.mean(f1),
            "defective_precision": prec[0], "defective_recall": rec[0],
            "true_def_pred_def": cm[0, 0], "true_def_pred_ok": cm[0, 1],
            "true_ok_pred_def": cm[1, 0], "true_ok_pred_ok": cm[1, 1]}


def bootstrap(y, pred):
    rng = np.random.default_rng(SEED)
    acc, rec = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        yy, pp = y[i], pred[i]
        acc.append(np.mean(yy == pp))
        assert (yy == 0).any()
        rec.append(np.mean(pp[yy == 0] == 0))
    a, r = np.percentile(acc, [2.5, 97.5]), np.percentile(rec, [2.5, 97.5])
    return {"accuracy_ci95_low": a[0], "accuracy_ci95_high": a[1],
            "defective_recall_ci95_low": r[0], "defective_recall_ci95_high": r[1]}


# ---- YOLO ----
def yolo_val(weights, images, tag):
    d = TMP / tag
    if not d.exists():
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir()
        for p in images:
            shutil.copyfile(p, d / "images" / p.name)
            # Only the original-test check can lack a label; Ultralytics then scores it as background.
            if p.stem.lower() in label_by_stem:
                shutil.copyfile(label_by_stem[p.stem.lower()], d / "labels" / f"{p.stem}.txt")
        (d / "data.yaml").write_text(
            f"path: {d}\ntrain: images\nval: images\ntest: images\nnc: 1\nnames: ['defect']\n")
    have = [label_by_stem[p.stem.lower()] for p in images if p.stem.lower() in label_by_stem]
    boxes = [l for f in have for l in f.read_text().splitlines() if l.strip()]
    m = YOLO(weights).val(data=str(d / "data.yaml"), split="test", conf=0.001, iou=0.7, device="cpu",
                          plots=False, verbose=False, project=str(TMP / "runs"), name=tag, exist_ok=True)
    return {"n_images": len(images), "n_without_label_file": len(images) - len(have),
            "n_defective": sum(p.parent.name == "defective" for p in images),
            "n_boxes": len(boxes), "map50": m.box.map50, "map50_95": m.box.map,
            "precision": m.box.mp, "recall": m.box.mr}


rows, check_rows = [], []
subsets = {"clean": clean, "clean_without_val": [p for p in clean if p not in in_val]}
for model in CNNS:
    s = ort.InferenceSession(f"models/cnn/onnx/KSDD2_{model}_fp32_sanitized.onnx",
                             providers=["CPUExecutionProvider"])
    for subset, paths in subsets.items():
        y = np.array([CLASSES.index(p.parent.name) for p in paths])
        pred = predict(s, paths)
        rows.append({"task": "classification", "model": model, "subset": subset,
                     "n_images": len(y), "n_defective": int(np.sum(y == 0)),
                     **cls_metrics(y, pred), **bootstrap(y, pred)})
    y = np.array([CLASSES.index(p.parent.name) for p in full_test])
    m = cls_metrics(y, predict(s, full_test))
    check_rows += [{"model": model, "metric": k, "check_set": "classification/test",
                    "n_images_here": len(y), "rerun": m[v]}
                   for k, v in (("test_accuracy", "accuracy"), ("test_f1_macro", "f1_macro"))]

orig_yolo_test = sorted(ROOT.glob("images/test/*.jpg"))
labelled_full = [p for p in full_test if p.stem.lower() in label_by_stem]
for model in YOLOS:
    w = f"models/yolo/full/KSDD2_{model}_best.pt"
    for subset, paths in subsets.items():
        usable = [p for p in paths if p in labelled]
        rows.append({"task": "detection", "model": model, "subset": subset, **yolo_val(w, usable, subset)})
    for check_set, paths in (("images/test as on disk", orig_yolo_test),
                             ("classification/test images that have a label", labelled_full)):
        m = yolo_val(w, paths, check_set.split()[0].replace("/", "_"))
        check_rows += [{"model": model, "metric": k, "check_set": check_set, "n_images_here": m["n_images"],
                        "n_without_label_file": m["n_without_label_file"], "rerun": m[k]}
                       for k in ("map50", "map50_95", "precision", "recall")]

# ---- compare the check run against the published values ----
published = {}
for f in ("cnn_test_results.csv", "yolo_test_results.csv"):
    path = f"results/Colab_results/results/tables/{f}"
    for r in csv.DictReader(open(path)):
        if r["dataset"] == "KSDD2":
            for k, v in r.items():
                published[(r["model"], k)] = (v, path)
for r in check_rows:
    r["published"], r["published_source"] = published[(r["model"], r["metric"])]
    r["difference"] = r["rerun"] - float(r["published"])


def write(name, data):
    fields = list(dict.fromkeys(k for r in data for k in r))
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fields, restval="", lineterminator="\n")
        w.writeheader()
        for r in data:
            w.writerow({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()})


coverage = []
for name, paths in (("full_test", full_test), ("clean", clean)):
    for c in CLASSES:
        group = [p for p in paths if p.parent.name == c]
        n = sum(p.stem.lower() in label_by_stem for p in group)
        coverage.append({"set": name, "class": c, "images": len(group), "with_label": n,
                         "without_label": len(group) - n})

write("ksdd2_label_coverage.csv", coverage)
write("ksdd2_clean_rescore.csv", rows)
write("ksdd2_leakage_counts.csv", leak_rows)
write("ksdd2_reproduction_check.csv", check_rows)
write("ksdd2_clean_image_notes.csv",
      [{"image": str(p), "class": p.parent.name, "label_missing_in_labels_test": p in missing,
        "also_in_validation": p in in_val} for p in clean if p in missing or p in in_val])
shutil.rmtree(TMP)

print("scored by YOLO:", len(labelled), "missing labels:", len(missing), "in val:", len(in_val),
      [(p.name, p.parent.name, p in missing) for p in in_val])
