# Inspection API

A FastAPI service that runs the same ONNX models as the browser demo on the CPU with onnxruntime. For demo and education only, not for production inspection.

Author: Likith Jayaram Gowda. Licence: AGPL-3.0 (see [LICENSE](../LICENSE)). The KSDD2 models are for non-commercial use only (see the [model card](../hf/README.md)).

## Run

From the repository root, with the models in `models/`:

```bash
docker build -f api/Dockerfile -t defect-api .
docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" defect-api
```

The weights are not part of the image. Without a local `models/` folder, download them first and mount that folder instead:

```bash
python -m api.fetch_models https://huggingface.co/likithjayaramgowda234/defect-inspection-models/resolve/main downloaded-models
```

The service checks the SHA-256 of every model at start-up and does not start if one is missing or different.

## Endpoints

`GET /health` returns the status, the loaded datasets and the onnxruntime version.

`POST /inspect` takes a multipart form with `image` (the file) and `dataset` (`NEU-DET`, `DAGM` or `KSDD2`):

```bash
curl -F dataset=KSDD2 -F image=@demo/public/samples/KSDD2/ksdd2_Train_12070.jpg http://127.0.0.1:8000/inspect
```

The response has:

| Field | Content |
|---|---|
| `detections` | boxes (`x1`, `y1`, `x2`, `y2` in image pixels) with `class` and `confidence` of at least 0.25 |
| `classification` | the whole-image class and the probability of each class |
| `verdict` | `label`, `flagged` and `reason`, by the same rule as the demo. DAGM and KSDD2: `PASS` or `FAIL`. NEU-DET: the defect type, flagged if there is a box |
| `latency_ms` | `decode`, then `preprocess`, `inference` and `postprocess` for the detector and the classifier, and `total`. Measured per request on the machine serving it; upload and network time are not included |

An unknown dataset gives 422, a file that is not an image 400, and an image over 10 MB or 25 megapixels 413.

## Test

With the service running:

```bash
pip install -r api/requirements-test.txt
pytest api/tests
```

The test posts one sample per dataset and compares boxes, classes and scores with `demo/public/fixtures/`.
