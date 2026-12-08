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

OpenCV's internal fixed-point rounding is not reproduced here, so compare detector outputs with a tolerance.

## Parity testing

- The reference code gives the same bytes as Pillow 13.0.0 when both start from the same decoded pixels. Other Pillow versions were not compared.
- A browser's JPEG decoder may not return the same pixels as Pillow or OpenCV. This has not been measured. Decode with `createImageBitmap(blob, { colorSpaceConversion: "none" })`, and compare probabilities and boxes with a tolerance.
- Fixtures record the model file names and SHA-256 hashes; check them before comparing outputs.
