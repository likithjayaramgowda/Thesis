"""Find and render the worst misses and false alarms of the demo models. Inference only.

The panels are saved as WebP, quality 85.

Usage (from the repository root):  python tools/make_failure_gallery.py
Requires: grad-cam, torch, torchvision, onnxruntime, opencv-python, pillow, numpy.
Reads datasets/ and models/; writes only to demo/public/gallery/, results/corrected/failure_counts.csv
and results/corrected/failure_cases.csv.

Definitions (YOLOv8n ONNX at confidence 0.25, NMS IoU 0.45):
- a predicted box matches a ground-truth box of the same class at IoU >= 0.5, one to one,
  taken in order of confidence;
- miss: a ground-truth box without a match, or a defective image the classifier calls non_defective;
- false alarm: a predicted box without a match, or a good image the classifier calls defective.
NEU-DET has no good images, so only the box rules apply to it; a wrong defect type from the
classifier is used for ranking the misses.

"Worst" is a sort order, one entry per image:
- misses: number of models that missed completely (detector: no box reaches IoU 0.1 with a missed
  defect; classifier: says non_defective, or the wrong type on NEU-DET), then the classifier's
  probability for its wrong answer, then the area of the largest missed defect;
- false alarms: image without any defect first, then boxes clear of every defect (IoU < 0.1),
  then the number of models raising the alarm, then the highest probability or confidence among them.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw, ImageFont
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
from make_demo_fixtures import (CLS_CLASSES, DET_CLASSES, classifier_input, classify,  # noqa: E402
                                detect, iou_one_to_many, read_label, write_json)

DATA = Path("datasets")
GALLERY = Path("demo/public/gallery")
COUNTS = "results/corrected/failure_counts.csv"
CASES = "results/corrected/failure_cases.csv"
CLEAN = "results/integrity/ksdd2_clean_test.json"
CONF, MATCH_IOU, CLEAR_IOU, N_WORST = 0.25, 0.5, 0.1, 6
PANEL, GAP, HEAD, FOOT = 360, 8, 28, 28
BG, TEXT, TRUTH, PRED = (18, 21, 26), (232, 237, 243), (64, 224, 255), (255, 176, 32)


def ground_truth(dataset, path, labels, width, height):
    """Boxes in pixels, or None if a defective image has no label file."""
    label = labels.get(path.stem.lower())
    if label is None:
        return None
    boxes = []
    for class_id, cx, cy, w, h in read_label(label):
        cx, w = float(cx) * width, float(w) * width
        cy, h = float(cy) * height, float(h) * height
        boxes.append({"class": DET_CLASSES[dataset][int(class_id)],
                      "box": np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])})
    return boxes


def xyxy(d):
    return np.array([d["x1"], d["y1"], d["x2"], d["y2"]])


def best_iou(box, others):
    return float(iou_one_to_many(box, np.stack(others)).max()) if others else 0.0


def match(truth, found):
    """Indices of matched ground-truth boxes and matched predictions."""
    hit_t, hit_p = set(), set()
    for i, d in enumerate(found):  # already sorted by confidence
        free = [j for j, t in enumerate(truth) if j not in hit_t and t["class"] == d["class"]]
        if not free:
            continue
        ious = iou_one_to_many(xyxy(d), np.stack([truth[j]["box"] for j in free]))
        k = int(ious.argmax())
        if ious[k] >= MATCH_IOU:
            hit_t.add(free[k])
            hit_p.add(i)
    return hit_t, hit_p


def analyse(dataset, path, folder, det, cls, labels, clean):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    height, width = bgr.shape[:2]
    found = detect(det, bgr, DET_CLASSES[dataset])
    answer = classify(cls, path, CLS_CLASSES[dataset])
    truth = ground_truth(dataset, path, labels, width, height)
    if dataset == "NEU-DET":
        assert truth, path
        defective = True
        types = {t["class"] for t in truth}
        cls_wrong = answer["class"] not in types
        cls_miss = cls_false = False
    else:
        defective = folder == "defective"
        if not defective:
            truth = []  # the folder says there is no defect, with or without a label file
        types = set()
        cls_miss = defective and answer["class"] == "non_defective"
        cls_false = not defective and answer["class"] == "defective"
        cls_wrong = cls_miss
    hit_t, hit_p = match(truth or [], found)
    missed = [t for j, t in enumerate(truth or []) if j not in hit_t]
    # A defective image without a box label cannot tell a right box from a wrong one.
    extra = [] if truth is None else [d for i, d in enumerate(found) if i not in hit_p]
    return {"path": path, "dataset": dataset, "width": width, "height": height, "found": found,
            "answer": answer, "truth": truth, "defective": defective,
            "missed": missed, "extra": extra, "cls_miss": cls_miss, "cls_false": cls_false,
            "cls_wrong": cls_wrong, "in_training": clean is not None and path.name not in clean}


def miss_key(r):
    boxes = [xyxy(d) for d in r["found"]]
    total = [t for t in r["missed"] if best_iou(t["box"], boxes) < CLEAR_IOU]
    p = r["answer"]["probabilities"][r["answer"]["class"]] if r["cls_wrong"] else 0.0
    area = max((float(np.prod(t["box"][2:] - t["box"][:2])) for t in r["missed"]), default=0.0)
    return (bool(total) + r["cls_wrong"], p, area / (r["width"] * r["height"]))


def clear_boxes(r):
    truth = [t["box"] for t in r["truth"] or []]
    return [d for d in r["extra"] if best_iou(xyxy(d), truth) < CLEAR_IOU]


def false_key(r):
    clear = clear_boxes(r)
    boxes = clear or r["extra"]
    scores = [d["confidence"] for d in boxes[:1]]
    if r["cls_false"]:
        scores.append(r["answer"]["probabilities"]["defective"])
    return (not r["defective"], bool(clear) or r["cls_false"], bool(boxes) + r["cls_false"], max(scores))


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 'es' if word.endswith('x') else 's'}"


def verdict_words(r):
    a = r["answer"]
    word = "non-defective" if a["class"] == "non_defective" else a["class"].replace("_", " ")
    return f"{word} ({a['probabilities'][a['class']]:.2f})"


def caption(r, kind):
    truth = r["truth"]
    if kind == "miss":
        if truth is None:
            text = "Defective image (no box label): "
        else:
            what = "/".join(sorted({t["class"] for t in r["missed"]})).replace("_", " ")
            n = len(r["missed"])
            if not n:
                text = "The detector matched every labelled defect, but "
            elif r["dataset"] == "NEU-DET":
                text = f"{n} of {plural(len(truth), f'{what} box')} not matched"
            else:
                text = f"{n} of {plural(len(truth), 'defect box')} not matched"
            if n:
                near = max((best_iou(t["box"], [xyxy(d) for d in r["found"]]) for t in r["missed"]), default=0)
                text += " (no box nearby)" if near < CLEAR_IOU else f" (closest box IoU {near:.2f})"
                text += "; "
        text += f"the classifier says {verdict_words(r)}"
    else:
        parts = []
        if r["extra"]:
            clear = clear_boxes(r)
            top = (clear or r["extra"])[0]  # the box false_key ranks by
            where = "a good image" if not r["defective"] else "a defective image"
            text = f"{plural(len(r['extra']), 'unmatched box')} on {where}"
            text += ": one" if len(r["extra"]) > 1 else ","
            text += f" at confidence {top['confidence']:.2f}"
            if r["defective"]:
                iou = best_iou(xyxy(top), [t["box"] for t in r["truth"]])
                text += " away from every labelled defect" if iou < CLEAR_IOU else f" (best IoU {iou:.2f})"
            parts.append(text)
        if r["cls_false"]:
            parts.append(f"the classifier calls this good image defective ({r['answer']['probabilities']['defective']:.2f})")
        else:
            parts.append(f"the classifier says {verdict_words(r)}")
        text = "; ".join(parts)
    text = text[0].upper() + text[1:] + "."
    if r["in_training"]:
        text += " This image was also in the training data."
    return text


# ---- rendering ----

def load_pth(dataset):
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(CLS_CLASSES[dataset]))
    state = torch.load(f"models/cnn/full/{dataset}_mobilenet_v3_large_best.pth", map_location="cpu",
                       weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def draw_boxes(image, boxes, scale, color):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=13)
    for box, label in boxes:
        x1, y1, x2, y2 = (float(v) * scale for v in box)
        x2, y2 = min(x2, image.width - 1), min(y2, image.height - 1)
        draw.rectangle([x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)], outline=color, width=2)
        if label:
            w = draw.textlength(label, font=font) + 6
            x, y = max(min(x1, image.width - w), 0), max(y1 - 16, 0)
            draw.rectangle([x, y, x + w, y + 16], fill=color)
            draw.text((x + 3, y + 1), label, fill=(0, 0, 0), font=font)


def render(r, cam, pth, target):
    with Image.open(r["path"]) as im:
        base = im.convert("RGB").resize((PANEL, PANEL), Image.Resampling.BILINEAR)
    scale = PANEL / max(r["width"], r["height"])
    truth_panel, pred_panel = base.copy(), base.copy()
    draw_boxes(truth_panel, [(t["box"], t["class"].replace("_", " ")) for t in r["truth"] or []], scale, TRUTH)
    draw_boxes(pred_panel, [(xyxy(d), f"{d['class'].replace('_', ' ')} {d['confidence']:.2f}") for d in r["found"]],
               scale, PRED)

    x = torch.from_numpy(classifier_input(r["path"]))
    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(CLS_CLASSES[r["dataset"]].index(target))])[0]
    heat = cv2.resize(heat, (PANEL, PANEL), interpolation=cv2.INTER_LINEAR).clip(0, 1)
    cam_panel = Image.fromarray(show_cam_on_image(np.asarray(base, np.float32) / 255, heat, use_rgb=True))

    if r["truth"] is None:
        truth_text = "defective, no box label"
    elif r["truth"]:
        truth_text = plural(len(r["truth"]), "defect box")
    else:
        truth_text = "no defect"
    pred_text = f"{plural(len(r['found']), 'box')} | classifier: {verdict_words(r)}"
    cam_text = f"for the '{target.replace('_', ' ')}' score" if heat.max() > 0 else "no positive evidence"

    sheet = Image.new("RGB", (3 * PANEL + 4 * GAP, HEAD + PANEL + FOOT), BG)
    draw = ImageDraw.Draw(sheet)
    title, small = ImageFont.load_default(size=15), ImageFont.load_default(size=13)
    for i, (name, panel, note) in enumerate((("Ground truth", truth_panel, truth_text),
                                             ("Prediction", pred_panel, pred_text),
                                             ("Grad-CAM", cam_panel, cam_text))):
        left = GAP + i * (PANEL + GAP)
        draw.text((left, 6), name, fill=TEXT, font=title)
        sheet.paste(panel, (left, HEAD))
        draw.text((left, HEAD + PANEL + 6), note, fill=TEXT, font=small)
    # 256 colours before the lossy WebP step keeps the files small.
    return sheet.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).convert("RGB")


# ---- main ----

def count_row(dataset, subset, results, cls_samples):
    binary = dataset != "NEU-DET"
    boxed = [r for r in results if r["truth"] is not None]
    good = [r for r in results if not r["defective"]]
    bad = [r for r in results if r["defective"]]
    return {
        "dataset": dataset, "subset": subset, "confidence": CONF, "match_iou": MATCH_IOU,
        "n_images": len(results), "n_defective": len(bad), "n_good": len(good),
        "n_defective_without_box_label": len(results) - len(boxed),
        "gt_boxes": sum(len(r["truth"]) for r in boxed),
        "gt_boxes_missed": sum(len(r["missed"]) for r in boxed),
        "images_with_missed_box": sum(bool(r["missed"]) for r in boxed),
        "pred_boxes_scored": sum(len(r["found"]) for r in boxed),
        "false_alarm_boxes": sum(len(r["extra"]) for r in boxed),
        "good_images_with_box": sum(bool(r["found"]) for r in good) if binary else "",
        "classifier_defective_called_ok": sum(r["cls_miss"] for r in results) if binary else "",
        "classifier_good_called_defective": sum(r["cls_false"] for r in results) if binary else "",
        "miss_images": sum(bool(r["missed"]) or r["cls_miss"] for r in results),
        "false_alarm_images": sum(bool(r["extra"]) or r["cls_false"] for r in results),
        **cls_samples,
    }


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    with open("results/corrected/yolo_onnx_validation.csv", newline="") as f:
        yolo_files = {r["dataset"]: r["onnx_file"] for r in csv.DictReader(f) if r["model"] == "yolov8n"}
    clean_names = {Path(p).name for p in json.loads(Path(CLEAN).read_text())}
    counts, cases = [], []
    for dataset, classes in CLS_CLASSES.items():
        det = ort.InferenceSession(yolo_files[dataset], providers=["CPUExecutionProvider"])
        cls = ort.InferenceSession(f"models/cnn/onnx/{dataset}_mobilenet_v3_large_fp32_sanitized.onnx",
                                   providers=["CPUExecutionProvider"])
        pth = load_pth(dataset)
        labels = {p.stem.lower(): p for p in (DATA / dataset / "labels/test").glob("*.txt")}
        clean = clean_names if dataset == "KSDD2" else None

        # The classifier's own full test split (NEU-DET: full images and crops), also run through the .pth.
        samples = sorted((DATA / dataset / "classification/test").glob("*/*.jpg"))
        errors = disagree = 0
        for path in samples:
            onnx_class = classify(cls, path, classes)["class"]
            with torch.no_grad():
                pth_class = classes[int(pth(torch.from_numpy(classifier_input(path))).argmax())]
            errors += onnx_class != path.parent.name
            disagree += onnx_class != pth_class
        cls_samples = {"classifier_test_samples": len(samples), "classifier_errors": errors,
                       "onnx_pth_class_disagreements": disagree}

        if dataset == "NEU-DET":  # the detector's split; the classifier folder also holds crops of these
            pairs = [(p, None) for p in sorted((DATA / dataset / "images/test").glob("*.jpg"))]
        else:  # KSDD2 images/test is incomplete on disk, so both binary datasets use classification/test
            pairs = [(p, p.parent.name) for p in samples]
        results = [analyse(dataset, p, folder, det, cls, labels, clean) for p, folder in pairs]

        counts.append(count_row(dataset, "full_test", results, cls_samples))
        if dataset == "KSDD2":
            blank = dict.fromkeys(cls_samples, "")
            counts.append(count_row(dataset, "clean", [r for r in results if not r["in_training"]], blank))
            counts.append(count_row(dataset, "also_in_training", [r for r in results if r["in_training"]], blank))
        print(counts[-1] if dataset != "KSDD2" else counts[-3:])

        misses = sorted((r for r in results if r["missed"] or r["cls_miss"]),
                        key=lambda r: (miss_key(r), r["path"].name), reverse=True)[:N_WORST]
        alarms = sorted((r for r in results if r["extra"] or r["cls_false"]),
                        key=lambda r: (false_key(r), r["path"].name), reverse=True)[:N_WORST]

        folder = GALLERY / dataset
        folder.mkdir(parents=True, exist_ok=True)
        for old in [*folder.glob("*.png"), *folder.glob("*.webp")]:
            old.unlink()
        cam = GradCAM(model=pth, target_layers=[pth.features[-1]])
        items = []
        for kind, chosen in (("miss", misses), ("false_alarm", alarms)):
            for rank, r in enumerate(chosen, 1):
                # Binary datasets: always the evidence for "defective". NEU-DET: the predicted type.
                target = r["answer"]["class"] if dataset == "NEU-DET" else "defective"
                name = f"{kind}_{rank}.webp"
                render(r, cam, pth, target).save(folder / name, quality=85, method=6)
                text = caption(r, kind)
                items.append({"kind": kind, "rank": rank, "image": name, "source": r["path"].name,
                              "caption": text, "inTraining": r["in_training"]})
                cases.append({"dataset": dataset, "kind": kind, "rank": rank,
                              "image": r["path"].relative_to(DATA).as_posix(),
                              "gallery_file": (folder / name).as_posix(),
                              "gt_boxes": "" if r["truth"] is None else len(r["truth"]),
                              "pred_boxes": len(r["found"]), "missed_boxes": len(r["missed"]),
                              "false_alarm_boxes": len(r["extra"]),
                              "top_box_confidence": r["found"][0]["confidence"] if r["found"] else "",
                              "classifier_class": r["answer"]["class"],
                              "classifier_probability": r["answer"]["probabilities"][r["answer"]["class"]],
                              "gradcam_class": target, "also_in_training": r["in_training"], "caption": text})
        write_json(folder / "index.json", {"dataset": dataset, "items": items})
        print(dataset, f"{len(misses)} misses, {len(alarms)} false alarms rendered")
    write_csv(COUNTS, counts)
    write_csv(CASES, cases)


if __name__ == "__main__":
    main()
