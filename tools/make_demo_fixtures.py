"""Make demo samples and expected model outputs for the browser parity test. Inference only.

Usage (from the repository root):  python tools/make_demo_fixtures.py
Requires: numpy, pillow, opencv-python, onnxruntime, ultralytics (for the cross-check).
Reads datasets/ and models/; writes only to demo/public/samples/ and demo/public/fixtures/.
"""
import csv
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image

DATA = Path("datasets")
SAMPLES = Path("demo/public/samples")
FIXTURES = Path("demo/public/fixtures")
SEED, N_SAMPLES = 42, 16
DET_SIZE, PAD_VALUE, CONF, IOU = 640, 114, 0.25, 0.45
CLS_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NEU = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale"]
DET_CLASSES = {"NEU-DET": NEU + ["scratched"], "DAGM": ["defect"], "KSDD2": ["defect"]}
CLS_CLASSES = {"NEU-DET": NEU, "DAGM": ["defective", "non_defective"],
               "KSDD2": ["defective", "non_defective"]}
N_CROSS_CHECK = 5


# ---- sample selection ----

def read_label(path):
    return [line.split() for line in path.read_text().splitlines() if line.strip()]


def neu_excluded_sources():
    """Source images of the near-duplicate test crops (inclusion_143_crop1.jpg -> inclusion_143)."""
    with open("results/integrity/cross_split_pairs.csv", newline="") as f:
        crops = {r["file_b"] for r in csv.DictReader(f)
                 if r["dataset"] == "NEU-DET" and r["split_b"] == "test"}
    assert len(crops) == 5
    return {re.sub(r"_crop\d+$", "", Path(c).stem) for c in crops}


def ksdd2_candidates():
    """Clean-subset images with a label file, leaving out those that were also in validation."""
    clean = [Path(p) for p in json.loads(Path("results/integrity/ksdd2_clean_test.json").read_text())]
    with open("results/corrected/ksdd2_clean_image_notes.csv", newline="") as f:
        in_val = {Path(r["image"]).name for r in csv.DictReader(f) if r["also_in_validation"] == "True"}
    labels = {p.stem.lower(): p for p in (DATA / "KSDD2/labels/test").glob("*.txt")}
    return [(p, labels[p.stem.lower()]) for p in clean
            if p.stem.lower() in labels and p.name not in in_val]


def select(dataset):
    rng = random.Random(SEED)
    if dataset == "KSDD2":
        pairs = ksdd2_candidates()
    else:
        skip = neu_excluded_sources() if dataset == "NEU-DET" else set()
        pairs = [(p, DATA / dataset / "labels/test" / f"{p.stem}.txt")
                 for p in sorted((DATA / dataset / "images/test").glob("*.jpg")) if p.stem not in skip]
        pairs = [(p, label) for p, label in pairs if label.is_file()]
    pairs.sort(key=lambda x: x[0].name)

    if dataset == "NEU-DET":
        chosen = []
        for class_id in range(len(NEU)):
            pool = [x for x in pairs if {int(b[0]) for b in read_label(x[1])} == {class_id}]
            chosen += rng.sample(pool, 3)
        chosen += rng.sample([x for x in pairs if x not in chosen], N_SAMPLES - len(chosen))
    else:
        bad = [x for x in pairs if read_label(x[1])]
        good = [x for x in pairs if not read_label(x[1])]
        chosen = rng.sample(bad, N_SAMPLES // 2) + rng.sample(good, N_SAMPLES // 2)
    assert len({x[0].name for x in chosen}) == N_SAMPLES
    return sorted(chosen, key=lambda x: x[0].name)


def write_samples(dataset, chosen):
    folder = SAMPLES / dataset
    folder.mkdir(parents=True, exist_ok=True)
    stale = {p.name for p in folder.iterdir()} - {x[0].name for x in chosen}
    if stale:
        raise SystemExit(f"{folder} has files outside the selection; remove them first: {sorted(stale)}")
    entries = []
    for image, label in chosen:
        target = folder / image.name
        shutil.copyfile(image, target)
        assert target.read_bytes() == image.read_bytes()
        height, width = cv2.imread(str(target)).shape[:2]
        boxes = []
        for class_id, cx, cy, w, h in read_label(label):
            cx, w = float(cx) * width, float(w) * width
            cy, h = float(cy) * height, float(h) * height
            boxes.append({"class_id": int(class_id), "class": DET_CLASSES[dataset][int(class_id)],
                          "x1": round(cx - w / 2, 2), "y1": round(cy - h / 2, 2),
                          "x2": round(cx + w / 2, 2), "y2": round(cy + h / 2, 2)})
        entries.append({"file": image.name, "width": width, "height": height,
                        "bytes": target.stat().st_size, "boxes": boxes})
    write_json(SAMPLES / f"{dataset}.json",
               {"dataset": dataset, "classes": DET_CLASSES[dataset], "images": entries})
    return entries


# ---- inference ----

def letterbox(rgb):
    height, width = rgb.shape[:2]
    scale = min(DET_SIZE / height, DET_SIZE / width)
    new_w, new_h = round(width * scale), round(height * scale)
    if (new_w, new_h) != (width, height):
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (DET_SIZE - new_w) / 2, (DET_SIZE - new_h) / 2
    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)
    out = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(PAD_VALUE,) * 3)
    return out, scale, left, top


def iou_one_to_many(box, boxes):
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:], boxes[:, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def nms(boxes, scores):
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best, order = order[0], order[1:]
        keep.append(best)
        order = order[iou_one_to_many(boxes[best], boxes[order]) <= IOU]
    return keep


def detect(session, bgr, classes):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    boxed, scale, left, top = letterbox(rgb)
    x = (boxed.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = session.run(None, {session.get_inputs()[0].name: x})[0]
    assert out.shape == (1, 4 + len(classes), 8400), out.shape
    pred = out[0].T
    class_ids = pred[:, 4:].argmax(axis=1)  # one class per anchor: its highest score
    scores = pred[np.arange(len(pred)), 4 + class_ids]
    mask = scores >= CONF
    cx, cy, w, h = pred[mask, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    scores, class_ids = scores[mask], class_ids[mask]

    height, width = bgr.shape[:2]
    found = []
    for c in np.unique(class_ids):
        idx = np.nonzero(class_ids == c)[0]
        for i in idx[nms(boxes[idx], scores[idx])]:
            x1, y1, x2, y2 = (boxes[i] - [left, top, left, top]) / scale
            found.append({"class_id": int(c), "class": classes[c], "confidence": round(float(scores[i]), 6),
                          "x1": round(float(np.clip(x1, 0, width)), 3),
                          "y1": round(float(np.clip(y1, 0, height)), 3),
                          "x2": round(float(np.clip(x2, 0, width)), 3),
                          "y2": round(float(np.clip(y2, 0, height)), 3)})
    return sorted(found, key=lambda d: -d["confidence"])


def classifier_input(path):
    """Same steps as notebook 03: PIL decode, antialiased bilinear resize, /255, normalise, NCHW."""
    with Image.open(path) as im:
        small = im.convert("RGB").resize((CLS_SIZE, CLS_SIZE), Image.Resampling.BILINEAR)
    x = (np.asarray(small, dtype=np.float32) / np.float32(255.0) - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def classify(session, path, classes):
    x = classifier_input(path)
    logits = session.run(None, {session.get_inputs()[0].name: x})[0]
    assert logits.shape == (1, len(classes)), logits.shape
    logits = logits[0].astype(np.float64)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return {"class_id": int(probs.argmax()), "class": classes[int(probs.argmax())],
            "probabilities": {c: round(float(p), 6) for c, p in zip(classes, probs)}}


# ---- cross-check against Ultralytics ----

def cross_check(dataset, images, results):
    """Compare ONNX detections with Ultralytics .pt predictions. Returns (mismatches, max diffs)."""
    from ultralytics import YOLO

    model = YOLO(f"models/yolo/full/{dataset}_yolov8n_best.pt")
    problems, max_px, max_conf, n_boxes = [], 0.0, 0.0, 0
    for name in images:
        r = model.predict(str(SAMPLES / dataset / name), conf=CONF, iou=IOU, imgsz=DET_SIZE,
                          device="cpu", save=False, verbose=False)[0]
        theirs = [(int(c), float(s), np.array(b, dtype=float)) for c, s, b in
                  zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        ours = results[name]
        if len(ours) != len(theirs):
            problems.append(f"{name}: {len(ours)} ONNX boxes, {len(theirs)} Ultralytics boxes")
        for d in ours:
            box = np.array([d["x1"], d["y1"], d["x2"], d["y2"]])
            if not theirs:
                problems.append(f"{name}: ONNX box without a partner: {d}")
                continue
            k = int(np.argmax(iou_one_to_many(box, np.stack([t[2] for t in theirs]))))
            cls, conf, other = theirs.pop(k)
            px, dc = float(np.abs(box - other).max()), abs(conf - d["confidence"])
            n_boxes += 1
            max_px, max_conf = max(max_px, px), max(max_conf, dc)
            if cls != d["class_id"]:
                problems.append(f"{name}: class {d['class_id']} (ONNX) vs {cls} (Ultralytics)")
            if px > 1.0 or dc > 0.01:
                problems.append(f"{name}: box differs by {px:.2f} px, confidence by {dc:.4f}")
        problems += [f"{name}: Ultralytics box without a partner: class {c}, conf {s:.3f}"
                     for c, s, _ in theirs]
    return problems, n_boxes, max_px, max_conf


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    tmp = tempfile.mkdtemp(prefix="demo_fixtures_")
    os.environ.update(YOLO_CONFIG_DIR=tmp, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    with open("results/corrected/yolo_onnx_validation.csv", newline="") as f:
        yolo_files = {r["dataset"]: r["onnx_file"] for r in csv.DictReader(f) if r["model"] == "yolov8n"}

    failed = False
    for dataset in DET_CLASSES:
        entries = write_samples(dataset, select(dataset))
        cls_file = f"models/cnn/onnx/{dataset}_mobilenet_v3_large_fp32_sanitized.onnx"
        det = ort.InferenceSession(yolo_files[dataset], providers=["CPUExecutionProvider"])
        cls = ort.InferenceSession(cls_file, providers=["CPUExecutionProvider"])
        images, detections = [], {}
        for e in entries:
            bgr = cv2.imread(str(SAMPLES / dataset / e["file"]), cv2.IMREAD_COLOR)
            detections[e["file"]] = detect(det, bgr, DET_CLASSES[dataset])
            images.append({"file": e["file"], "detections": detections[e["file"]],
                           "classification": classify(cls, SAMPLES / dataset / e["file"], CLS_CLASSES[dataset])})
        write_json(FIXTURES / f"{dataset}.json", {
            "dataset": dataset,
            "detector": {"file": yolo_files[dataset], "sha256": sha256(yolo_files[dataset]),
                         "classes": DET_CLASSES[dataset], "input_size": DET_SIZE, "pad_value": PAD_VALUE,
                         "conf_threshold": CONF, "iou_threshold": IOU,
                         "preprocessing": "RGB; letterbox with bilinear resize (no antialias); /255; NCHW float32",
                         "decoding": "best class per anchor; per-class greedy NMS; xyxy in original pixels"},
            "classifier": {"file": cls_file, "sha256": sha256(cls_file), "classes": CLS_CLASSES[dataset],
                           "input_size": CLS_SIZE, "mean": MEAN.round(3).tolist(), "std": STD.round(3).tolist(),
                           "preprocessing": "RGB; antialiased bilinear resize to 224x224 as in Pillow (aspect not "
                                            "kept; see demo/README.md); /255; normalise; NCHW float32; softmax"},
            "versions": {"onnxruntime": ort.__version__, "opencv": cv2.__version__,
                         "pillow": PIL.__version__},
            "images": images})

        # Check images that have detections first, so the comparison is not between empty lists.
        names = sorted(detections, key=lambda n: (not detections[n], n))[:N_CROSS_CHECK]
        problems, n_boxes, max_px, max_conf = cross_check(dataset, names, detections)
        failed |= bool(problems)
        print(f"CHECK {dataset}: {len(names)} images, {n_boxes} matched boxes, max box diff {max_px:.3f} px, "
              f"max confidence diff {max_conf:.5f}, mismatches {len(problems)}")
        for p in problems:
            print("CHECK   ", p)
    shutil.rmtree(tmp, ignore_errors=True)
    if failed:
        raise SystemExit("cross-check found mismatches (listed above)")


if __name__ == "__main__":
    main()
