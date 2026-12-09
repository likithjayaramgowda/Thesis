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

| URL parameter | Effect |
|---|---|
| none | WebAssembly. The tick box "WebGPU: experimental (may be wrong on some GPUs)" switches to WebGPU if a hardware adapter passes a self-check against WebAssembly; otherwise the page stays on WebAssembly and says why. |
| `?ep=wasm` | WebAssembly, box disabled |
| `?ep=webgpu` | WebGPU without the self-check, for testing only |

## Models

`MODEL_BASE_URL` in `src/config.ts` says where the models come from. It is set at build time with `VITE_MODEL_BASE_URL`.

- **Development:** the default `/models/`. A plugin in `vite.config.ts` serves these files from `models/`; they are never copied into the build.
- **Production:** the URL of the Hugging Face repository. `{dataset}` and `{task}` (`detector` or `classifier`) are replaced if there are several repositories. The file name is appended.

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
npm test                            # Vitest: letterbox, classifier resize, NMS, verdict, self-check
npx playwright install chromium     # once
npm run test:e2e                    # builds, then parity and UI tests in headless Chromium
PW_GPU=1 npm run test:e2e           # also tries the machine's GPU for the WebGPU tests (expected to fail on the Iris Xe)
```

The Python script needs the packages of `tools/make_demo_fixtures.py`, in the versions recorded in the fixtures. The Playwright tests need the ONNX files in `models/`.

The parity test runs all fixture images of each dataset and fails if a top-1 class differs, a class probability or box confidence differs by more than 0.02, a box matches with IoU below 0.95, or a box is missing or extra. Without a hardware GPU the three WebGPU tests are reported as skipped.

To regenerate the CSVs in `results/corrected/`, delete `demo_browser_parity*.csv` and set `WRITE_PARITY_CSV=1` for the commands above.

### Results

- Preprocessing: `results/corrected/demo_preprocessing_parity.csv` records no difference from the Python tensors.
- WebAssembly: `results/corrected/demo_browser_parity.csv` records no failures.
- **WebGPU is off by default because of this.** On an Intel Iris Xe (Linux, force-enabled in headless Chrome) it intermittently returned wrong outputs; the run in [`results/corrected/demo_browser_parity_webgpu.csv`](../results/corrected/demo_browser_parity_webgpu.csv) failed on DAGM.
- **WebGPU is not reliable on the one hardware GPU tried** (Intel Iris Xe, Linux, force-enabled in headless Chrome). It intermittently returned wrong outputs without an error; see `results/corrected/demo_browser_parity_webgpu.csv`. The same inputs were correct on WebAssembly. The cause (driver, Chrome or ONNX Runtime) has not been identified. No other GPU or operating system was tested.

What the app does about it:

- creates WebGPU sessions with `preferredLayout: 'NCHW'` and `validationMode: 'full'`, which reduced the errors but did not remove them;
- when the WebGPU box is ticked, compares WebGPU with WebAssembly on test inputs after loading, and uses WebAssembly if they differ. **An intermittent error can pass this check**;
- rejects software WebGPU adapters (the page stays on WebAssembly).

## Embedding

`src/embed.ts` exports `mountDemo(el, { modelBaseUrl, basePath, theme, links })`. The whole console mounts into `el`; `main.ts` does the same for the standalone page. One instance per page (element ids are used by the tests). `mountDemo` returns `{ destroy() }`.

- `modelBaseUrl`: where the ONNX files come from (default `MODEL_BASE_URL`). `basePath`: where `samples/` is served (default the Vite base).
- `theme`: `'dark'`, `'light'`, or an object of custom properties.
- All CSS is under `.sdi-demo` and uses `--demo-bg`, `--demo-surface`, `--demo-text`, `--demo-accent` (FAIL, reject gate), `--demo-pass`, `--demo-font`, `--demo-font-mono`, `--demo-radius` and a few more, listed at the top of `src/demo.css`. There are no global resets.
- Every number in the "How it works" drawer is read from CSVs in `results/corrected/` at build time (`src/data.ts`); the drawer lists them in its footnote.

## Deploy

1. Upload the six ONNX files to Hugging Face, keeping the file names.
2. Build:
   ```sh
   VITE_MODEL_BASE_URL="https://huggingface.co/<user>/<repo>/resolve/main/" npm run build
   ```
   Add `VITE_BASE_PATH=/<folder>/` (older name: `BASE_PATH`) if the site is not served from the root of its domain.
3. Upload `dist/` to a static host with HTTPS.
4. Open the site and load each dataset once. Loading from Hugging Face has not been tested.

Check on the host:

- **Headers:** multi-threaded WebAssembly needs `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. `public/_headers` sets them on hosts that read that file. Without them the demo runs on one thread.
- **File size:** the WebGPU build of ONNX Runtime has a `.wasm` file of about 29 MB, above the per-file limit of some hosts.
- **Licences:** the build contains the sample images. KSDD2 is CC BY-NC-SA 4.0 (non-commercial). The NEU database page states no licence.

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
