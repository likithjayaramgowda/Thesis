"""Re-score the NEU-DET classifiers without test crops that near-duplicate a train or val crop.

Inference only. Run from the repository root:  python scripts/rescore_neu_det_clean.py
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

ROOT = Path("datasets/NEU-DET")
PUBLISHED = "results/Colab_results/results/tables/cnn_test_results.csv"
MODELS = {"resnet50": "NEU-DET_resnet50_sanitized.onnx",
          "efficientnet_b0": "NEU-DET_efficientnet_b0_fp32_sanitized.onnx",
          "mobilenet_v3_large": "NEU-DET_mobilenet_v3_large_fp32_sanitized.onnx"}

classes = sorted(d.name for d in (ROOT / "classification/train").iterdir() if d.is_dir())
full = sorted(ROOT.glob("classification/test/*/*.jpg"))
dupes = {r["file_b"] for r in csv.DictReader(open("results/integrity/cross_split_pairs.csv"))
         if r["dataset"] == "NEU-DET" and r["split_b"] == "test"}
clean = [p for p in full if p.relative_to(ROOT).as_posix() not in dupes]
assert len(dupes) == 5 and len(clean) == len(full) - 5

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
published = {r["model"]: r for r in csv.DictReader(open(PUBLISHED)) if r["dataset"] == "NEU-DET"}


def scores(y, pred):
    f1 = [2 * np.sum((y == c) & (pred == c)) / (np.sum(y == c) + np.sum(pred == c))
          for c in sorted(set(y) | set(pred))]
    return np.mean(y == pred), np.mean(f1)


rows = []
for model, filename in MODELS.items():
    path = f"models/cnn/onnx/{filename}"
    types = Counter(t.data_type for t in onnx.load(path).graph.initializer)
    print(model, "weight tensor types:", {onnx.TensorProto.DataType.Name(k): v for k, v in types.items()})
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    pred = {}
    for p in full:
        logits = session.run(None, {name: tf(Image.open(p).convert("RGB")).unsqueeze(0).numpy()})[0]
        assert logits.shape == (1, len(classes))
        pred[p] = int(logits.argmax())
    result = {}
    for subset, paths in (("full", full), ("clean", clean)):
        y = np.array([classes.index(p.parent.name) for p in paths])
        q = np.array([pred[p] for p in paths])
        result[subset] = (len(paths), int(np.sum(y != q)), *scores(y, q))
    n, errors, acc, f1 = result["clean"]
    rows.append({"model": model, "model_file": path, "n_images": n, "n_removed": len(full) - n,
                 "n_errors": errors, "accuracy": round(acc, 4), "f1_macro": round(f1, 4),
                 "published_accuracy": published[model]["test_accuracy"],
                 "published_f1_macro": published[model]["test_f1_macro"],
                 "published_source": PUBLISHED, "full_test_n_images": result["full"][0],
                 "full_test_rerun_accuracy": round(result["full"][2], 4),
                 "full_test_rerun_f1_macro": round(result["full"][3], 4),
                 "full_test_rerun_errors": result["full"][1]})

with open("results/corrected/neu_det_clean_rescore.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
