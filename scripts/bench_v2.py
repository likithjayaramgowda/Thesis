"""CPU benchmark of the 6 YOLO and 9 CNN models in PyTorch, ONNX FP32 and TFLite FP32. Inference only.

Usage (from the repository root):
    python scripts/bench_v2.py                    # parity check, latency, YOLO mAP
    python scripts/bench_v2.py --stage latency    # one stage: parity | latency | map
Requires: torch, torchvision, ultralytics, onnxruntime, tensorflow, ai-edge-litert (mAP only),
opencv-python, numpy, pillow. Reads models/ and datasets/; writes only to results/corrected/.

Latency: each config (model, format, thread count) runs in a fresh process, 3 times, with the runs
spread over 3 rounds so that slow drift affects all configs alike. A run is 20 untimed warm-up calls
and then 100 timed calls on real test images.
Scopes: model_only = input tensor in, output tensor out. end_to_end (YOLO) = image file, letterbox,
model, NMS, boxes, with the same NumPy/OpenCV code for every backend.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

DATA = Path("datasets")
MODELS = Path("models")
OUT = Path("results/corrected")
DATASETS = ["NEU-DET", "DAGM", "KSDD2"]
YOLO_MODELS = ["yolov8n", "yolov8s"]
CNN_MODELS = ["resnet50", "efficientnet_b0", "mobilenet_v3_large"]
CNN_CLASSES = {"NEU-DET": 5, "DAGM": 2, "KSDD2": 2}
FORMATS = ["pytorch", "onnx_fp32", "tflite_fp32"]
THREADS = [1, 4]
RUNS, WARMUP, TIMED = 3, 20, 100
DET_SIZE, CLS_SIZE, PAD_VALUE = 640, 224, 114
E2E_CONF, E2E_IOU, MAX_DET = 0.25, 0.45, 300
VAL_CONF, VAL_IOU = 0.001, 0.7
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---- files ----

def model_file(kind, dataset, model, fmt):
    run = f"{dataset}_{model}"
    if kind == "yolo":
        path = {"pytorch": MODELS / f"yolo/full/{run}_best.pt",
                "onnx_fp32": MODELS / f"yolo/onnx/{run}.onnx",
                "tflite_fp32": MODELS / f"yolo/full/{run}_best_saved_model/{run}_best_float32.tflite"}[fmt]
    else:
        if fmt == "onnx_fp32":
            path = MODELS / f"cnn/onnx/{run}_fp32_sanitized.onnx"
            if not path.is_file():
                path = MODELS / f"cnn/onnx/{run}_sanitized.onnx"
        else:
            path = {"pytorch": MODELS / f"cnn/full/{run}_best.pth",
                    "tflite_fp32": MODELS / f"cnn/tflite/{run}.tflite"}[fmt]
    assert path.is_file(), f"missing model file: {path}"
    return path


def all_models():
    return ([("yolo", d, m) for d in DATASETS for m in YOLO_MODELS]
            + [("cnn", d, m) for d in DATASETS for m in CNN_MODELS])


def test_images(kind, dataset, n=TIMED):
    """n test images, evenly spaced over the sorted file list."""
    root = DATA / dataset / ("images/test" if kind == "yolo" else "classification/test")
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    assert len(files) >= n, (root, len(files))
    return [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]


# ---- pre- and post-processing, shared by every backend ----

def letterbox(path):
    import cv2

    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    gain = min(DET_SIZE / h, DET_SIZE / w)
    new_w, new_h = round(w * gain), round(h * gain)
    if (new_w, new_h) != (w, h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (DET_SIZE - new_w) / 2, (DET_SIZE - new_h) / 2
    top, left = round(pad_y - 0.1), round(pad_x - 0.1)
    canvas = np.full((DET_SIZE, DET_SIZE, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top:top + new_h, left:left + new_w] = image
    tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), (gain, left, top, w, h)


def nms(boxes, scores, iou_limit):
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size and len(keep) < MAX_DET:
        i, rest = order[0], order[1:]
        keep.append(i)
        left_top = np.maximum(boxes[i, :2], boxes[rest, :2])
        right_bottom = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.prod(np.clip(right_bottom - left_top, 0, None), axis=1)
        order = rest[inter / (areas[i] + areas[rest] - inter + 1e-9) <= iou_limit]
    return np.array(keep, dtype=int)


def postprocess(output, geometry):
    """output: [1, 4 + classes, anchors] with xywh in input pixels. Returns [x1, y1, x2, y2, score, class]."""
    gain, left, top, width, height = geometry
    pred = output[0]
    class_scores = pred[4:]
    classes = class_scores.argmax(0)
    scores = class_scores.max(0)
    mask = scores > E2E_CONF
    xy, wh = pred[:2, mask].T, pred[2:4, mask].T
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1)
    scores, classes = scores[mask], classes[mask]
    keep = nms(boxes + classes[:, None] * 4096.0, scores, E2E_IOU)
    boxes = (boxes[keep] - [left, top, left, top]) / gain
    boxes = boxes.clip(0, [width, height, width, height])
    return np.column_stack([boxes, scores[keep], classes[keep]])


def cnn_tensor(path):
    from PIL import Image

    image = Image.open(path).convert("RGB").resize((CLS_SIZE, CLS_SIZE), Image.BILINEAR)
    array = (np.asarray(image, dtype=np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


# ---- backends: each returns (to_native, infer, finish) ----
# to_native converts an NCHW float32 array to what the runtime takes, infer runs the model,
# finish converts the YOLO output to input pixels. model_only times infer alone.

def load_backend(kind, dataset, model, fmt, threads):
    path = model_file(kind, dataset, model, fmt)
    identity = lambda x: x  # noqa: E731

    if fmt == "pytorch":
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        if kind == "yolo":
            from ultralytics import YOLO

            net = YOLO(str(path)).model.float().fuse().eval()
        else:
            import torchvision

            net = getattr(torchvision.models, model)(weights=None)
            n = CNN_CLASSES[dataset]
            if model == "resnet50":
                net.fc = torch.nn.Linear(net.fc.in_features, n)
            else:
                net.classifier[-1] = torch.nn.Linear(net.classifier[-1].in_features, n)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            net.eval()
        torch.set_num_threads(threads)  # again: importing ultralytics changes it

        def infer(x):
            with torch.inference_mode():
                y = net(x)
            return (y[0] if isinstance(y, (tuple, list)) else y).numpy()

        assert torch.get_num_threads() == threads
        return torch.from_numpy, infer, identity

    if fmt == "onnx_fp32":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        return identity, lambda x: session.run(None, {name: x})[0], identity

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=threads)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    size = DET_SIZE if kind == "yolo" else CLS_SIZE
    assert list(inp["shape"]) == [1, size, size, 3], (path, inp["shape"])

    def infer(x):
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        return interpreter.get_tensor(out["index"])

    def finish(y):
        if kind != "yolo":
            return y
        y = y.copy()
        y[:, :4] *= DET_SIZE  # these exports give box coordinates normalised to 0..1
        return y

    return lambda x: np.ascontiguousarray(x.transpose(0, 2, 3, 1)), infer, finish


# ---- latency ----

def timed_calls(call, items):
    for i in range(WARMUP):
        call(items[i % len(items)])
    times = []
    for i in range(TIMED):
        item = items[i % len(items)]
        start = time.perf_counter()
        call(item)
        times.append((time.perf_counter() - start) * 1000)
    return times


def latency_worker(kind, dataset, model, fmt, threads):
    import cv2

    cv2.setNumThreads(threads)
    to_native, infer, finish = load_backend(kind, dataset, model, fmt, threads)
    images = test_images(kind, dataset)
    arrays = [letterbox(p)[0] if kind == "yolo" else cnn_tensor(p) for p in images]
    tensors = [to_native(a) for a in arrays]
    result = {"model_only": timed_calls(infer, tensors)}
    if kind == "yolo":
        def end_to_end(path):
            array, geometry = letterbox(path)
            return postprocess(finish(infer(to_native(array))), geometry)

        result["end_to_end"] = timed_calls(end_to_end, images)
    return result


# ---- environment ----

def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "unavailable"


def sysfs_values(pattern):
    values = {read(p) for p in Path("/sys/devices/system/cpu").glob(pattern)}
    return "+".join(sorted(values)) or "unavailable"


def version(*names):
    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return "not installed"


def power_state():
    try:
        profile = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True,
                                 timeout=10).stdout.strip() or "unavailable"
    except (OSError, subprocess.TimeoutExpired):
        profile = "unavailable"
    ac = [read(p / "online") for p in Path("/sys/class/power_supply").glob("A*")]
    return {"cpu_governor": sysfs_values("cpu[0-9]*/cpufreq/scaling_governor"),
            "energy_performance_preference": sysfs_values("cpu[0-9]*/cpufreq/energy_performance_preference"),
            "power_profile": profile,
            "ac_power": {"1": "yes", "0": "no"}.get(ac[0], ac[0]) if ac else "unavailable"}


def machine():
    cpuinfo = read("/proc/cpuinfo")
    cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines()
                if line.startswith("model name")), platform.processor())
    cores = set()
    for block in cpuinfo.split("\n\n"):
        fields = dict((k.strip(), v.strip()) for k, v in
                      (line.split(":", 1) for line in block.splitlines() if ":" in line))
        if "core id" in fields:
            cores.add((fields.get("physical id"), fields["core id"]))
    os_name = next((line.split("=", 1)[1].strip('"') for line in read("/etc/os-release").splitlines()
                    if line.startswith("PRETTY_NAME=")), platform.system())
    return {"cpu": cpu, "physical_cores": len(cores), "logical_cpus": os.cpu_count(),
            "os": f"{os_name}, kernel {platform.release()}"}


def versions():
    return {"python": platform.python_version(), "torch": version("torch"),
            "onnxruntime_version": version("onnxruntime"),
            "tflite_version": f"tensorflow {version('tensorflow-cpu', 'tensorflow')}",
            "ultralytics": version("ultralytics"), "numpy": version("numpy"),
            "opencv": version("opencv-python-headless", "opencv-python")}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def spawn(args, work):
    """Run this script as a worker and return what it wrote."""
    result = work / "result.json"
    result.unlink(missing_ok=True)
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", YOLO_CONFIG_DIR=str(work / "yolo_config"),
               YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    if args[0] == "latency":
        env["OMP_NUM_THREADS"] = args[-1]
    done = subprocess.run([sys.executable, __file__, "--worker", json.dumps(args), "--result", str(result)],
                          env=env, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"worker {args} failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return json.loads(result.read_text())


def run_latency(work):
    """Finished runs are cached in work/, so an interrupted benchmark resumes where it stopped."""
    configs = [(k, d, m, f, t) for k, d, m in all_models() for t in THREADS for f in FORMATS]
    samples = {}
    for run in range(1, RUNS + 1):
        for n, config in enumerate(configs, 1):
            cache = work / f"run{run}_{'_'.join(map(str, config))}.json"
            if cache.is_file():
                record = json.loads(cache.read_text())
            else:
                state = power_state()
                state["load_1min"] = round(os.getloadavg()[0], 2)
                state["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                times = spawn(["latency", *config[:4], str(config[4])], work)
                record = {"state": state, "times": times}
                cache.write_text(json.dumps(record))
            samples.setdefault(config, []).append(record)
            medians = " ".join(f"{s}={np.median(t):.1f}ms" for s, t in record["times"].items())
            print(f"run {run}/{RUNS} [{n}/{len(configs)}] {' '.join(map(str, config))} {medians}", flush=True)

    host, libs, rows = machine(), versions(), []
    for (kind, dataset, model, fmt, threads), records in samples.items():
        path = model_file(kind, dataset, model, fmt)
        for scope in records[0]["times"]:
            per_run = [np.array(r["times"][scope]) for r in records]
            pooled = np.concatenate(per_run)
            q1, median, q3, p95 = np.percentile(pooled, [25, 50, 75, 95])
            row = {"type": kind, "dataset": dataset, "model": model, "format": fmt, "scope": scope,
                   "threads": threads, "runs": len(records), "warmup_per_run": WARMUP,
                   "timed_per_run": TIMED, "median_ms": round(median, 2), "iqr_ms": round(q3 - q1, 2),
                   "q1_ms": round(q1, 2), "q3_ms": round(q3, 2), "p95_ms": round(p95, 2)}
            row.update({f"run{i}_median_ms": round(float(np.median(t)), 2)
                        for i, t in enumerate(per_run, 1)})
            for key in records[0]["state"]:
                if key not in ("load_1min", "utc"):
                    row[key] = "+".join(sorted({r["state"][key] for r in records}))
            row["max_load_1min_before_run"] = max(r["state"]["load_1min"] for r in records)
            row["first_run_utc"] = min(r["state"]["utc"] for r in records)
            row.update(host, **libs)
            row["e2e_conf"], row["e2e_iou"] = ((E2E_CONF, E2E_IOU) if scope == "end_to_end" else ("", ""))
            row["model_file"] = path.as_posix()
            row["size_mb"] = round(path.stat().st_size / 1e6, 2)
            rows.append(row)
    write_csv(OUT / "bench_v2.csv", rows)


# ---- parity: do the three formats compute the same thing? ----

def parity_worker(kind, dataset, model, fmt):
    to_native, infer, finish = load_backend(kind, dataset, model, fmt, 4)
    n = 10 if kind == "yolo" else TIMED
    outputs, detections = [], []
    for path in test_images(kind, dataset, n):
        if kind == "yolo":
            array, geometry = letterbox(path)
            y = finish(infer(to_native(array)))
            detections.append(postprocess(y, geometry).tolist())
        else:
            y = infer(to_native(cnn_tensor(path)))
        outputs.append(np.array(y))
    target = Path(os.environ["BENCH_PARITY_NPY"])
    np.save(target, np.concatenate(outputs))
    return {"detections": detections}


def run_parity(work):
    rows = []
    for kind, dataset, model in all_models():
        got = {}
        for fmt in FORMATS:
            os.environ["BENCH_PARITY_NPY"] = str(work / f"parity_{fmt}.npy")
            result = spawn(["parity", kind, dataset, model, fmt], work)
            got[fmt] = (np.load(os.environ["BENCH_PARITY_NPY"]), result["detections"])
        ref, ref_det = got["pytorch"]
        for fmt in FORMATS[1:]:
            out, det = got[fmt]
            assert out.shape == ref.shape, (kind, dataset, model, fmt, out.shape, ref.shape)
            row = {"type": kind, "dataset": dataset, "model": model, "format": fmt,
                   "compared_with": "pytorch", "n_images": len(ref)}
            if kind == "yolo":
                row.update(max_abs_box_diff_px=round(float(np.abs(out[:, :4] - ref[:, :4]).max()), 4),
                           max_abs_score_diff=round(float(np.abs(out[:, 4:] - ref[:, 4:]).max()), 6),
                           max_abs_logit_diff="", top1_agreement="",
                           boxes_pytorch=sum(map(len, ref_det)), boxes_this_format=sum(map(len, det)))
            else:
                row.update(max_abs_box_diff_px="", max_abs_score_diff="",
                           max_abs_logit_diff=round(float(np.abs(out - ref).max()), 6),
                           top1_agreement=round(float((out.argmax(1) == ref.argmax(1)).mean()), 4),
                           boxes_pytorch="", boxes_this_format="")
            rows.append(row)
            print("parity", *row.values(), flush=True)
    write_csv(OUT / "bench_v2_parity.csv", rows)


# ---- YOLO mAP ----

def map_worker():
    """Standard validation protocol on the test split, with the same 640x640 input for every format."""
    import shutil

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import validate_yolo_onnx as v  # test-set definitions shared with the earlier ONNX check

    sets = {"NEU-DET": (v.full_test("NEU-DET"), "published test split", 233),
            "DAGM": (v.full_test("DAGM"), "published test split", 766),
            "KSDD2": (v.ksdd2_clean_labelled(), "clean subset", 101)}
    rows = []
    for dataset, (pairs, evaluation_set, expected) in sets.items():
        assert len(pairs) == expected, (dataset, len(pairs))
        data = v.make_dataset(dataset, pairs)
        for model in YOLO_MODELS:
            reference = None
            for fmt in FORMATS:
                path = model_file("yolo", dataset, model, fmt)
                seen = {}

                def record(validator):
                    seen["shape"] = f"{validator.args.imgsz}"
                    seen["rect"] = validator.args.rect

                net = v.YOLO(str(path), task="detect")
                net.add_callback("on_val_end", record)
                box = net.val(data=str(data), split="test", conf=VAL_CONF, iou=VAL_IOU, imgsz=DET_SIZE,
                              batch=1, rect=False, device="cpu", plots=False, verbose=False,
                              project=str(v.TMP / "runs"), name=f"{dataset}_{model}_{fmt}",
                              exist_ok=True).box
                assert seen["rect"] is False
                values = {"map50": float(box.map50), "map50_95": float(box.map),
                          "precision": float(box.mp), "recall": float(box.mr)}
                reference = reference or values
                row = {"dataset": dataset, "model": model, "format": fmt,
                       "evaluation_set": evaluation_set, "n_images": len(pairs)}
                row.update({k: round(x, 4) for k, x in values.items()})
                row["map50_minus_pytorch"] = round(values["map50"] - reference["map50"], 4)
                row["map50_95_minus_pytorch"] = round(values["map50_95"] - reference["map50_95"], 4)
                row.update(conf=VAL_CONF, iou=VAL_IOU, input_shape=f"{DET_SIZE}x{DET_SIZE}",
                           model_file=path.as_posix(), ultralytics=version("ultralytics"),
                           torch=version("torch"), onnxruntime_version=version("onnxruntime"),
                           tflite_version=f"ai-edge-litert {version('ai-edge-litert')}")
                rows.append(row)
                print("map", dataset, model, fmt, row["map50"], row["map50_95"], flush=True)
    shutil.rmtree(v.TMP)
    write_csv(OUT / "bench_v2_yolo_map.csv", rows)
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", choices=["all", "parity", "latency", "map"], default="all")
    parser.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "bench_v2_work",
                        help="cache of finished latency runs; delete it to measure afresh")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        task, *rest = json.loads(args.worker)
        if task == "latency":
            out = latency_worker(*rest[:4], int(rest[4]))
        elif task == "parity":
            out = parity_worker(*rest)
        else:
            out = map_worker()
        args.result.write_text(json.dumps(out))
        return

    for kind, dataset, model in all_models():
        for fmt in FORMATS:
            model_file(kind, dataset, model, fmt)
    cores = machine()["physical_cores"]
    if cores != max(THREADS):
        print(f"note: this machine has {cores} physical cores; thread counts stay fixed at {THREADS}")
    args.work.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "parity"):
        run_parity(args.work)
    if args.stage in ("all", "latency"):
        run_latency(args.work)
    if args.stage in ("all", "map"):
        spawn(["map"], args.work)
        print(f"wrote {OUT / 'bench_v2_yolo_map.csv'}")


if __name__ == "__main__":
    main()
