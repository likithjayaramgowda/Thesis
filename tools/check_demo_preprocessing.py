"""Check that the demo classifier preprocessing reproduces the reference test accuracy. Inference only.

Usage (from the repository root):  python tools/check_demo_preprocessing.py
Requires torchvision in addition to the packages of make_demo_fixtures.py.
Writes results/corrected/demo_preprocessing_check.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image
from torchvision import transforms

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
from make_demo_fixtures import CLS_CLASSES, MEAN, STD, classifier_input  # noqa: E402

PUBLISHED = "results/Colab_results/results/tables/TABLE_CNN_ClassificationBenchmark_All.csv"
CLEAN = "results/corrected/ksdd2_clean_rescore.csv"
OUT = "results/corrected/demo_preprocessing_check.csv"

NOTEBOOK_03 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def reference(dataset):
    path = CLEAN if dataset == "KSDD2" else PUBLISHED
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if dataset == "KSDD2":
                if (r["task"], r["model"], r["subset"]) == ("classification", "mobilenet_v3_large", "clean"):
                    return float(r["accuracy"]), "clean subset", path
            elif (r["dataset"], r["model"]) == (dataset, "mobilenet_v3_large"):
                return float(r["test_accuracy"]), "published test split", path
    raise LookupError(dataset)


def test_images(dataset):
    if dataset == "KSDD2":
        return [Path(p) for p in json.loads(Path("results/integrity/ksdd2_clean_test.json").read_text())]
    return sorted(Path("datasets", dataset, "classification/test").glob("*/*.jpg"))


def main():
    assert np.allclose(MEAN, [0.485, 0.456, 0.406]) and np.allclose(STD, [0.229, 0.224, 0.225])
    rows = []
    for dataset, classes in CLS_CLASSES.items():
        model = f"models/cnn/onnx/{dataset}_mobilenet_v3_large_fp32_sanitized.onnx"
        session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        paths = test_images(dataset)
        correct, identical = 0, 0
        for path in paths:
            x = classifier_input(path)
            with Image.open(path) as im:
                identical += np.array_equal(x[0], NOTEBOOK_03(im.convert("RGB")).numpy())
            correct += int(session.run(None, {name: x})[0].argmax()) == classes.index(path.parent.name)
        expected, evaluation_set, source = reference(dataset)
        accuracy = round(correct / len(paths), 4)
        rows.append({"dataset": dataset, "model": "mobilenet_v3_large", "evaluation_set": evaluation_set,
                     "n_images": len(paths), "n_correct": correct, "accuracy": accuracy,
                     "reference_accuracy": expected, "reference_source": source,
                     "reproduced": accuracy == expected,
                     "input_tensors_identical_to_notebook_03": identical, "pillow": PIL.__version__})
        print(rows[-1])
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if not all(r["reproduced"] and r["input_tensors_identical_to_notebook_03"] == r["n_images"] for r in rows):
        raise SystemExit("preprocessing does not reproduce the reference (see above)")


if __name__ == "__main__":
    main()
