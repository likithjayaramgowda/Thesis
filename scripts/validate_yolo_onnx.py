"""Validate the YOLO ONNX FP32 exports against their .pt weights under identical settings.

Accuracy only, inference only. Run from the repository root:  python scripts/validate_yolo_onnx.py
Writes results/corrected/yolo_onnx_validation.csv; datasets/ is only read.
"""
import csv
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="yolo_onnx_val_"))
(TMP / "cfg").mkdir()
os.environ.update(YOLO_CONFIG_DIR=str(TMP / "cfg"), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")

import onnxruntime  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO, settings  # noqa: E402

settings.update({"sync": False})

DATA = Path("datasets")
OUT = Path("results/corrected/yolo_onnx_validation.csv")
SETTINGS = dict(split="test", conf=0.001, iou=0.7, imgsz=640, batch=1, device="cpu",
                plots=False, verbose=False, exist_ok=True)
METRICS = ["map50", "map50_95", "precision", "recall"]


def ksdd2_clean_labelled():
    """The 101 clean-subset images that have a label, as in ksdd2_clean_rescore.csv."""
    clean = [Path(p) for p in json.loads(Path("results/integrity/ksdd2_clean_test.json").read_text())]
    labels = {p.stem.lower(): p for p in (DATA / "KSDD2/labels/test").glob("*.txt")}
    return [(p, labels[p.stem.lower()]) for p in clean if p.stem.lower() in labels]


def full_test(dataset):
    images = sorted((DATA / dataset / "images/test").glob("*.jpg"))
    pairs = [(p, DATA / dataset / "labels/test" / f"{p.stem}.txt") for p in images]
    assert all(label.is_file() for _, label in pairs), f"{dataset}: test image without a label"
    return pairs


def make_dataset(dataset, pairs):
    root = TMP / dataset
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for image, label in pairs:
        shutil.copyfile(image, root / "images" / image.name)
        shutil.copyfile(label, root / "labels" / f"{image.stem}.txt")
    source = (DATA / dataset / "data.yaml").read_text()
    classes = re.search(r"^nc:.*\nnames:.*$", source, re.M).group(0)
    (root / "data.yaml").write_text(f"path: {root}\ntrain: images\nval: images\ntest: images\n{classes}\n")
    return root / "data.yaml"


def validate(weights, data, tag):
    seen = {}

    def record(validator):
        shapes = validator.dataloader.dataset.batch_shapes
        seen["shape"] = sorted({f"{int(h)}x{int(w)}" for h, w in shapes})

    model = YOLO(weights, task="detect")
    model.add_callback("on_val_end", record)
    box = model.val(data=str(data), project=str(TMP / "runs"), name=tag, **SETTINGS).box
    values = dict(zip(METRICS, (box.map50, box.map, box.mp, box.mr)))
    return {k: float(v) for k, v in values.items()}, "+".join(seen["shape"])


def main():
    sets = {"NEU-DET": (full_test("NEU-DET"), "published test split", 233),
            "DAGM": (full_test("DAGM"), "published test split", 766),
            "KSDD2": (ksdd2_clean_labelled(), "clean subset", 101)}
    rows = []
    for dataset, (pairs, evaluation_set, expected) in sets.items():
        assert len(pairs) == expected, (dataset, len(pairs))
        data = make_dataset(dataset, pairs)
        for model in ("yolov8n", "yolov8s"):
            pt_file = f"models/yolo/full/{dataset}_{model}_best.pt"
            onnx_file = f"models/yolo/onnx/{dataset}_{model}.onnx"
            pt, pt_shape = validate(pt_file, data, f"{dataset}_{model}_pt")
            ox, ox_shape = validate(onnx_file, data, f"{dataset}_{model}_onnx")
            assert pt_shape == ox_shape, (pt_shape, ox_shape)
            row = {"dataset": dataset, "model": model, "evaluation_set": evaluation_set,
                   "n_images": len(pairs)}
            for m in METRICS:
                row[f"pytorch_{m}"] = round(pt[m], 4)
                row[f"onnx_fp32_{m}"] = round(ox[m], 4)
                row[f"diff_{m}"] = round(ox[m] - pt[m], 4)
            row.update(conf=SETTINGS["conf"], iou=SETTINGS["iou"], batch=SETTINGS["batch"],
                       input_shape=pt_shape, pytorch_file=pt_file, onnx_file=onnx_file,
                       ultralytics=ultralytics.__version__, onnxruntime=onnxruntime.__version__,
                       torch=torch.__version__)
            rows.append(row)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    shutil.rmtree(TMP)
    for r in rows:
        print("RESULT", r["dataset"], r["model"], r["n_images"], r["input_shape"],
              " | ".join(f"{m} pt={r[f'pytorch_{m}']} onnx={r[f'onnx_fp32_{m}']} d={r[f'diff_{m}']}"
                         for m in METRICS))


if __name__ == "__main__":
    main()
