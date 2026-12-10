"""Posts three demo samples to a running service and compares with demo/public/fixtures.

Usage:  API_URL=http://127.0.0.1:8000 pytest api/tests
"""
import json
import os
from pathlib import Path

import httpx
import pytest

PUBLIC = Path(__file__).resolve().parents[2] / "demo/public"
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
BOX_TOLERANCE_PX = 1.0
SCORE_TOLERANCE = 0.01

# One per dataset, with the verdict worked out by hand from the fixture.
CASES = [
    ("NEU-DET", "patches_128.jpg", "patches", True),
    ("DAGM", "dagm_c1_test_0254.jpg", "PASS", False),
    ("KSDD2", "ksdd2_Train_12070.jpg", "FAIL", True),
]


def post(dataset, content, name="image.jpg"):
    return httpx.post(f"{API_URL}/inspect", data={"dataset": dataset},
                      files={"image": (name, content, "image/jpeg")}, timeout=60)


def test_health():
    response = httpx.get(f"{API_URL}/health", timeout=10)
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["datasets"] == ["NEU-DET", "DAGM", "KSDD2"]


@pytest.mark.parametrize("dataset,file,label,flagged", CASES)
def test_inspect_matches_fixture(dataset, file, label, flagged):
    fixture = json.loads((PUBLIC / f"fixtures/{dataset}.json").read_text())
    want = next(i for i in fixture["images"] if i["file"] == file)

    response = post(dataset, (PUBLIC / "samples" / dataset / file).read_bytes(), file)
    assert response.status_code == 200, response.text
    got = response.json()

    assert len(got["detections"]) == len(want["detections"])
    for g, w in zip(got["detections"], want["detections"]):
        assert g["class"] == w["class"]
        assert g["confidence"] == pytest.approx(w["confidence"], abs=SCORE_TOLERANCE)
        for key in ("x1", "y1", "x2", "y2"):
            assert g[key] == pytest.approx(w[key], abs=BOX_TOLERANCE_PX)

    assert got["classification"]["class"] == want["classification"]["class"]
    assert got["classification"]["probabilities"] == pytest.approx(
        want["classification"]["probabilities"], abs=SCORE_TOLERANCE)

    assert got["verdict"]["label"] == label
    assert got["verdict"]["flagged"] is flagged

    latency = got["latency_ms"]
    assert set(latency) == {"decode", "total"} | {
        f"{model}_{stage}" for model in ("detector", "classifier")
        for stage in ("preprocess", "inference", "postprocess")}
    assert all(ms >= 0 for ms in latency.values())
    assert latency["total"] >= latency["detector_inference"] + latency["classifier_inference"]


def test_rejects_unknown_dataset():
    assert post("COCO", b"x").status_code == 422


def test_rejects_file_that_is_not_an_image():
    assert post("DAGM", b"not an image").status_code == 400
