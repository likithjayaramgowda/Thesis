"""The six ONNX files the service runs, pinned by SHA-256 (same files as demo/src/config.ts)."""
import hashlib
from pathlib import Path

MODELS = {
    "NEU-DET": {
        "detector": ("NEU-DET_yolov8n.onnx",
                     "b098583221f2f879d91ff9bacbcc714668efb9fa57ac098c65907ad51cf16860"),
        "classifier": ("NEU-DET_mobilenet_v3_large_fp32_sanitized.onnx",
                       "5e5bbca8c5082b8a2e481bef231f369734bfac64b92e0bcb07c906369f2fdeb3"),
    },
    "DAGM": {
        "detector": ("DAGM_yolov8n.onnx",
                     "4181907bb31fc113d473d5870fe0b6f51a89d053f011e69167bb5d201753a640"),
        "classifier": ("DAGM_mobilenet_v3_large_fp32_sanitized.onnx",
                       "2c54f69716ddc90c126c6a49a084a3bd7ee9f3a660869761f8aa6d11a8458abf"),
    },
    "KSDD2": {
        "detector": ("KSDD2_yolov8n.onnx",
                     "c6a1628394a55b5ef335a3c10640e61134cc869048cf49c2b908a180150c64ba"),
        "classifier": ("KSDD2_mobilenet_v3_large_fp32_sanitized.onnx",
                       "65f2bcf4c3c2bee3358f404fe49f5cd4dd52c1c54498ab6a9f1f2f38eaeb3a19"),
    },
}
LOCAL_FOLDERS = {"detector": "yolo/onnx", "classifier": "cnn/onnx"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_model(root, dataset, task):
    """Path of a verified model file. Accepts the download layout (<root>/<dataset>/<file>)
    and the layout of the local models/ folder (<root>/yolo/onnx/, <root>/cnn/onnx/)."""
    name, expected = MODELS[dataset][task]
    for path in (Path(root) / dataset / name, Path(root) / LOCAL_FOLDERS[task] / name):
        if path.is_file():
            if sha256(path) != expected:
                raise RuntimeError(f"{path}: SHA-256 differs from the expected model file")
            return path
    raise RuntimeError(f"{name} not found under {root}")
