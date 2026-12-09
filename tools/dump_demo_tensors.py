"""Dump decoded pixels and preprocessed tensors for the demo's Vitest comparison. Inference-free.

Usage (from the repository root):  python tools/dump_demo_tensors.py
Reads demo/public/samples/; writes only to demo/.tensors/ (git-ignored, about 430 MB).
The tensors come from the functions of make_demo_fixtures.py, so there is one definition of each.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
from make_demo_fixtures import SAMPLES, classifier_input, letterbox  # noqa: E402

OUT = Path("demo/.tensors")
# (width, height) of random images. Every demo sample is square, so these cover uploads of other shapes.
SYNTHETIC = [(1280, 720), (333, 777), (1999, 1501), (641, 639), (97, 53), (640, 480), (4000, 650), (800, 800)]


def dump(name, bgr, pil):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    boxed, scale, left, top = letterbox(rgb)
    rgb.tofile(OUT / f"{name}.cv2.rgb")
    (boxed.astype(np.float32) / 255.0).transpose(2, 0, 1).tofile(OUT / f"{name}.det.f32")
    entry = {"name": name, "width": rgb.shape[1], "height": rgb.shape[0],
             "scale": scale, "left": left, "top": top}
    if pil is not None:
        np.asarray(Image.open(pil).convert("RGB")).tofile(OUT / f"{name}.pil.rgb")
        classifier_input(pil).tofile(OUT / f"{name}.cls.f32")
    return entry


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    samples = [dump(f"{p.parent.name}__{p.stem}", cv2.imread(str(p), cv2.IMREAD_COLOR), p)
               for p in sorted(SAMPLES.glob("*/*.jpg"))]
    assert len(samples) == 48
    rng = np.random.default_rng(42)
    synthetic = []
    for width, height in SYNTHETIC:
        bgr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        png = OUT / f"synthetic_{width}x{height}.png"
        cv2.imwrite(str(png), bgr)
        synthetic.append(dump(png.stem, bgr, png))
    (OUT / "meta.json").write_text(json.dumps(
        {"samples": samples, "synthetic": synthetic, "opencv": cv2.__version__}) + "\n")
    print(f"wrote {len(samples)} samples and {len(synthetic)} synthetic images to {OUT}")


if __name__ == "__main__":
    main()
