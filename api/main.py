"""HTTP inspection service. Inference only.

Preprocessing, decoding and NMS are imported from tools/make_demo_fixtures.py, which also
produced demo/public/fixtures. The verdict rule is the one in demo/src/lib/verdict.ts.
"""
import io
import os
import time
from contextlib import asynccontextmanager
from enum import Enum

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from api.models import MODELS, find_model
from tools.make_demo_fixtures import CLS_CLASSES, CONF, DET_CLASSES, classify, detect

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
Dataset = Enum("Dataset", {name: name for name in MODELS}, type=str)
sessions = {}


@asynccontextmanager
async def lifespan(app):
    root = os.environ.get("MODEL_DIR", "models")
    for dataset, tasks in MODELS.items():
        sessions[dataset] = {
            task: ort.InferenceSession(str(find_model(root, dataset, task)),
                                       providers=["CPUExecutionProvider"])
            for task in tasks
        }
    yield
    sessions.clear()


app = FastAPI(title="Surface defect inspection", lifespan=lifespan)


class TimedSession:
    """Records when run() starts and ends, to split a call into pre, inference and post."""

    def __init__(self, session):
        self.session = session

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, *args):
        self.start = time.perf_counter()
        out = self.session.run(*args)
        self.end = time.perf_counter()
        return out


def timed(function, session, *args):
    """Returns the result and the milliseconds spent before, in and after the model."""
    wrapped = TimedSession(session)
    begin = time.perf_counter()
    result = function(wrapped, *args)
    done = time.perf_counter()
    spans = (wrapped.start - begin, wrapped.end - wrapped.start, done - wrapped.end)
    return result, [round(s * 1000, 3) for s in spans]


def decode_image(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
    except Image.DecompressionBombError:
        raise HTTPException(413, "image has too many pixels")
    except OSError:
        raise HTTPException(400, "the file is not a readable image")
    if width * height > MAX_PIXELS:
        raise HTTPException(413, "image has too many pixels")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "the file is not a readable image")
    return bgr


def verdict(dataset, detections, class_name):
    """DAGM, KSDD2: FAIL if there is a box or the classifier says defective.
    NEU-DET: the classifier's defect type; it has no defect-free images, so only boxes flag."""
    n = len(detections)
    boxes = f"{n} box{'' if n == 1 else 'es'} at or above {CONF:.2f}"
    if dataset == "NEU-DET":
        return {"label": class_name, "flagged": n > 0,
                "reason": f"defect type from the classifier; {boxes}"}
    flagged = n > 0 or class_name == "defective"
    return {"label": "FAIL" if flagged else "PASS", "flagged": flagged,
            "reason": f"{boxes}; classifier says {class_name}"}


@app.get("/health")
def health():
    return {"status": "ok", "datasets": list(sessions), "onnxruntime": ort.__version__}


@app.post("/inspect")
def inspect(image: UploadFile = File(...), dataset: Dataset = Form(...)):
    name = dataset.value
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"image is larger than {MAX_BYTES} bytes")

    start = time.perf_counter()
    bgr = decode_image(data)
    decode_ms = round((time.perf_counter() - start) * 1000, 3)
    try:
        detections, det_ms = timed(detect, sessions[name]["detector"], bgr, DET_CLASSES[name])
        classification, cls_ms = timed(classify, sessions[name]["classifier"],
                                       io.BytesIO(data), CLS_CLASSES[name])
    except OSError:
        raise HTTPException(400, "the file is not a readable image")
    total_ms = round((time.perf_counter() - start) * 1000, 3)

    stages = ("preprocess", "inference", "postprocess")
    return {
        "dataset": name,
        "width": bgr.shape[1],
        "height": bgr.shape[0],
        "detections": detections,
        "classification": classification,
        "verdict": verdict(name, detections, classification["class"]),
        "latency_ms": {
            "decode": decode_ms,
            **{f"detector_{s}": ms for s, ms in zip(stages, det_ms)},
            **{f"classifier_{s}": ms for s, ms in zip(stages, cls_ms)},
            "total": total_ms,
        },
    }
