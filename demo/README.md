# Surface defect inspection demo

A static site (Vite, TypeScript, onnxruntime-web) that runs YOLOv8n and MobileNetV3-L in the browser. There is no backend, and images are never uploaded.

Author: Likith Jayaram Gowda

## Run

Needs Node 22 and, for local use, the six ONNX files in `models/` at the repository root.

```sh
cd demo
npm install
npm run dev          # http://localhost:5173
```

The models run on WebAssembly. WebGPU was removed because it gave wrong outputs on an Intel Iris Xe GPU and its runtime file exceeded the host's per-file size limit.

## Models

`MODEL_BASE_URL` in `src/config.ts` says where the models come from. It is set at build time with `VITE_MODEL_BASE_URL`.

- **Development:** the default `/models/`. A plugin in `vite.config.ts` serves these files from `models/`; they are never copied into the build.
- **Production:** `https://huggingface.co/likithjayaramgowda234/defect-inspection-models/resolve/main`. The app appends `/<dataset>/<file>`.

| Dataset | Detector (`models/yolo/onnx/`) | Classifier (`models/cnn/onnx/`) |
|---|---|---|
| NEU-DET | `NEU-DET_yolov8n.onnx` | `NEU-DET_mobilenet_v3_large_fp32_sanitized.onnx` |
| DAGM | `DAGM_yolov8n.onnx` | `DAGM_mobilenet_v3_large_fp32_sanitized.onnx` |
| KSDD2 | `KSDD2_yolov8n.onnx` | `KSDD2_mobilenet_v3_large_fp32_sanitized.onnx` |

The app accepts a download only if its size and SHA-256 match `src/config.ts`, then keeps it in the Cache API (cache `models-v1`).

## Test

```sh
python tools/dump_demo_tensors.py   # from the repository root; writes demo/.tensors/ (git-ignored)
cd demo
npm test                            # Vitest: letterbox, classifier resize, NMS, verdict
npx playwright install chromium     # once
npm run test:e2e                    # builds, then parity and UI tests in headless Chromium
npm run check:size                  # after a build: fails if a file in dist/ is over 24 MiB
```

The Python script needs the packages of `tools/make_demo_fixtures.py`, in the versions recorded in the fixtures. The Playwright tests need the ONNX files in `models/`.

The parity test runs all fixture images of each dataset and fails if a top-1 class differs, a class probability or box confidence differs by more than 0.02, a box matches with IoU below 0.95, or a box is missing or extra.

To regenerate the CSVs in `results/corrected/`, delete `demo_browser_parity.csv` and set `WRITE_PARITY_CSV=1` for the commands above.

### Results

- Preprocessing: `results/corrected/demo_preprocessing_parity.csv` records no difference from the Python tensors.
- WebAssembly: `results/corrected/demo_browser_parity.csv` records no failures.

## Embedding

`src/embed.ts` exports `mountDemo(el, { modelBaseUrl, basePath, theme, links })`. The whole console mounts into `el`; `main.ts` does the same for the standalone page. One instance per page (element ids are used by the tests). `mountDemo` returns `{ destroy() }`.

- `modelBaseUrl`: where the ONNX files come from (default `MODEL_BASE_URL`). `basePath`: where `samples/` is served (default the Vite base).
- `theme`: `'dark'`, `'light'`, or an object of custom properties.
- All CSS is under `.sdi-demo` and uses `--demo-bg`, `--demo-surface`, `--demo-text`, `--demo-accent` (FAIL, reject gate), `--demo-pass`, `--demo-font`, `--demo-font-mono`, `--demo-radius` and a few more, listed at the top of `src/demo.css`. There are no global resets.
- Every number in the "How it works" drawer is read from CSVs in `results/corrected/` at build time (`src/data.ts`); the drawer lists them in its footnote.

## Deploy

1. Build the model folder and upload it to one Hugging Face repository, `<user>/defect-inspection-models`, with one folder per dataset (from the repository root; needs `huggingface_hub`):
   ```sh
   python scripts/build_hf_cards.py          # writes hf/: the model card and the six ONNX files
   hf auth login
   python scripts/publish_hf.py --dry-run && python scripts/publish_hf.py
   ```
2. Build with the Hugging Face URL, then test that build:
   ```sh
   cd demo
   export VITE_MODEL_BASE_URL=https://huggingface.co/likithjayaramgowda234/defect-inspection-models/resolve/main
   npm run test:e2e
   ```
   `tests/e2e/remote-models.spec.ts` checks that all six models are downloaded from that URL. To serve from a sub-path (for example `/projects/defect-inspection/`), also set `VITE_BASE_PATH`.
3. Check the file sizes with `npm run check:size`, then upload `dist/` to Cloudflare Pages, which rejects files over 25 MiB.

Checks:

- **Headers:** multi-threaded WebAssembly needs `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`. Cloudflare Pages reads them from `public/_headers`, and `vite.config.ts` sends the same ones locally. Without them, or in a browser that does not support `credentialless`, the demo runs on one thread.
- **CI:** on every push, `.github/workflows/demo.yml` builds, checks `dist/_headers` and runs the size check. Playwright runs only if the repository variable `VITE_MODEL_BASE_URL` is set, because the models are not in the repository.
- **Licences:** the build contains the sample images. KSDD2 is CC BY-NC-SA 4.0 (non-commercial). The NEU database page states no licence. The page lists all three datasets and their credits.

## Where it fails

`failures.html` shows the worst misses and false alarms of the two models on each test split: ground truth, prediction and a Grad-CAM heatmap of the classifier. Regenerate from the repository root (needs the datasets, the models and the `grad-cam` package):

```sh
python tools/make_failure_gallery.py
```

It writes `public/gallery/<ds>/` (panels and `index.json` with the captions), `results/corrected/failure_counts.csv` and `results/corrected/failure_cases.csv`. The panels (WebP, quality 85) are committed, so a build from a fresh clone includes them. A host site that uses `mountDemo()` needs `failures.html` and `gallery/` served under `basePath` for the link in the header.

Images from [NEU-DET](http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/), [DAGM 2007](https://zenodo.org/records/12750201) and [KSDD2](https://www.vicos.si/resources/kolektorsdd2/) ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)), shown for non-commercial research and demonstration only.

## How it behaves

- **Verdict:** DAGM and KSDD2 FAIL if a box reaches the threshold or the classifier says defective. NEU-DET shows the classifier's defect type; its reject gate follows the boxes only, because it has no defect-free images.
- **Confidence slider:** NMS runs once down to 0.05, and the slider filters that result. This gives the same boxes as running NMS at the chosen threshold.
- **Classify crops (NEU-DET):** each box at or above the current threshold is cut with integer coordinates and no padding, as in notebook 01. The training crops were also saved as JPEG once, which the demo does not repeat. Crop labels are not covered by the parity fixtures.
- **Latency:** `performance.now()` inside the worker, after one warm-up run. Decoding and drawing are not included.
- **Run line:** one image in flight at a time, nothing queued. The achieved rate covers the last 5 seconds. It stops when the tab is hidden.
- **Decoding:** each sample is decoded to RGBA once and reused.

# Demo samples and parity fixtures

| Path | Content |
|---|---|
| `public/samples/<ds>/` | Test images, copied unchanged |
| `public/samples/<ds>.json` | File name, size and ground-truth boxes in pixels |
| `public/fixtures/<ds>.json` | Expected detector and classifier outputs from Python onnxruntime |

`<ds>` is `NEU-DET`, `DAGM` or `KSDD2`. Regenerate from the repository root with `python tools/make_demo_fixtures.py`. Check the classifier preprocessing with `python tools/check_demo_preprocessing.py`; its result is in `results/corrected/demo_preprocessing_check.csv`.

## Classifier preprocessing

The classifier resize is **Pillow's antialiased bilinear resize**, which is what `torchvision.transforms.Resize` applies to the PIL images in notebook 03. It is not `cv2.INTER_LINEAR` and not canvas `drawImage`.

1. Decode to 8-bit RGB. A grayscale image is copied to all three channels.
2. Resize to 224x224 without keeping the aspect ratio, in two separable passes. The first pass is rounded to 8 bits before the second starts. A pass whose length does not change leaves the pixels unchanged.
3. Divide by 255, subtract the mean `[0.485, 0.456, 0.406]`, divide by the standard deviation `[0.229, 0.224, 0.225]`, all in 32-bit floats.
4. Lay out as NCHW float32. Apply softmax to the model output.

### Pass order

Pillow 13.0.0 runs the **horizontal pass first**, except when `height - outHeight > 0` and `height - outHeight > 2 * (width - outWidth)`; then it runs the vertical pass first. The order changes some output bytes by 1. Square inputs, including every sample here, take the horizontal pass first.

### Resampling filter

For one axis of length `inSize` resized to `outSize`:

- **Kernel:** triangle, `f(t) = 1 - |t|` for `|t| < 1`, otherwise 0.
- **Scale:** `scale = inSize / outSize`; `filterScale = max(scale, 1)`.
- **Antialiasing:** when shrinking, the kernel is stretched by `filterScale`, so its radius is `support = filterScale` input pixels. When enlarging, the radius is 1.
- **Window for output pixel `i`:** `center = (i + 0.5) * scale`; input pixels from `trunc(center - support + 0.5)`, clamped to 0, up to but not including `trunc(center + support + 0.5)`, clamped to `inSize`.
- **Weights:** `f((x + 0.5 - center) / filterScale)` for each input pixel `x` in the window, then divided by their sum. Pixels cut off at the border are dropped, not repeated.
- **Fixed point:** each weight becomes `trunc(w * 2^22 + 0.5)`. The output is `(2^21 + sum(pixel * weight)) >> 22`, clamped to 0..255.

### Reference implementation

`rgb` is a `Uint8Array` of length `width * height * 3` in RGB order. From canvas `ImageData`, drop the alpha channel first.

<!-- resize-code:start -->
```js
const PRECISION = 22;

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = filterScale; // bilinear radius 1, stretched when shrinking
  const out = [];
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const first = Math.max(Math.trunc(center - support + 0.5), 0);
    const end = Math.min(Math.trunc(center + support + 0.5), inSize);
    const weights = [];
    let sum = 0;
    for (let x = first; x < end; x++) {
      const t = Math.abs((x - center + 0.5) * (1 / filterScale));
      const w = t < 1 ? 1 - t : 0;
      weights.push(w);
      sum += w;
    }
    const fixed = weights.map((w) => Math.trunc(0.5 + (sum ? w / sum : w) * (1 << PRECISION)));
    out.push({ first, fixed });
  }
  return out;
}

const clip8 = (v) => Math.min(Math.max(v >> PRECISION, 0), 255);

// Resamples one axis. alongX = true changes the width, false changes the height.
function pass(src, width, height, outSize, alongX) {
  const table = coefficients(alongX ? width : height, outSize);
  const outW = alongX ? outSize : width;
  const outH = alongX ? height : outSize;
  const step = alongX ? 3 : width * 3; // distance between neighbours on the resampled axis
  const out = new Uint8Array(outW * outH * 3);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const { first, fixed } = table[alongX ? x : y];
      const start = alongX ? (y * width + first) * 3 : (first * width + x) * 3;
      for (let c = 0; c < 3; c++) {
        let acc = 1 << (PRECISION - 1);
        for (let k = 0; k < fixed.length; k++) acc += src[start + k * step + c] * fixed[k];
        out[(y * outW + x) * 3 + c] = clip8(acc);
      }
    }
  }
  return out;
}

function resizeBilinearAA(rgb, width, height, outW, outH) {
  const verticalFirst = height - outH > 0 && height - outH > (width - outW) * 2;
  if (verticalFirst) {
    const tmp = pass(rgb, width, height, outH, false);
    return pass(tmp, width, outH, outW, true);
  }
  const tmp = pass(rgb, width, height, outW, true);
  return pass(tmp, outW, height, outH, false);
}

function classifierInput(rgb, width, height) {
  const size = 224;
  const mean = [0.485, 0.456, 0.406].map(Math.fround);
  const std = [0.229, 0.224, 0.225].map(Math.fround);
  const small = resizeBilinearAA(rgb, width, height, size, size);
  const out = new Float32Array(3 * size * size); // NCHW with N = 1
  for (let p = 0; p < size * size; p++) {
    for (let c = 0; c < 3; c++) {
      const unit = Math.fround(small[p * 3 + c] / 255);
      out[c * size * size + p] = Math.fround(unit - mean[c]) / std[c];
    }
  }
  return out;
}
```
<!-- resize-code:end -->

## Detector preprocessing differs

Do not reuse the resize above for the detector. It uses a letterbox with plain bilinear resizing and **no antialiasing** (`cv2.INTER_LINEAR`, pixel centres at `i + 0.5`):

1. `r = min(640 / height, 640 / width)`; new size `round(width * r)` by `round(height * r)`; skip the resize if the size does not change.
2. `padX = (640 - newWidth) / 2`; left `round(padX - 0.1)`, right `round(padX + 0.1)`; the same for top and bottom. Pad with 114.
3. Divide by 255; NCHW float32.
4. Keep the best class per anchor with score at least 0.25, apply per-class NMS at IoU 0.45, then subtract the left and top padding, divide by `r` and clip to the image.

`src/lib/preprocess.ts` also reproduces OpenCV's fixed-point rounding. It gave the same tensors as OpenCV 5.1.0 on the images listed in `results/corrected/demo_preprocessing_parity.csv`; other OpenCV versions were not compared.

## Parity testing

- The reference code gives the same bytes as Pillow 13.0.0 when both start from the same decoded pixels. Other Pillow versions were not compared.
- **Browser JPEG decoding may differ slightly from OpenCV and Pillow.** The demo decodes once with `createImageBitmap(blob, { colorSpaceConversion: "none" })` for both models. The pixels were not compared directly; the effect shows only in the output differences in `results/corrected/demo_browser_parity.csv`, measured in Chromium. Other browsers were not tested.
- Uploads can differ more: EXIF rotation is applied to both models, while the Python classifier ignores it, and partly transparent images may not keep their colour values.
- Fixtures record the model file names and SHA-256 hashes; check them before comparing outputs.
