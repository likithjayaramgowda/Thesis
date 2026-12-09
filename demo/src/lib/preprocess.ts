// Ports of the preprocessing in tools/make_demo_fixtures.py. Images are RGBA, tensors are NCHW with N = 1.

export interface Rgba { data: Uint8Array | Uint8ClampedArray; width: number; height: number }

export const DET_SIZE = 640;
export const PAD_VALUE = 114;
export const CLS_SIZE = 224;

export function toRgb({ data, width, height }: Rgba): Uint8Array {
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; j < rgb.length; i += 4, j += 3) {
    rgb[j] = data[i]!;
    rgb[j + 1] = data[i + 1]!;
    rgb[j + 2] = data[i + 2]!;
  }
  return rgb;
}

// ---- classifier: Pillow's antialiased bilinear resize (reference code in demo/README.md) ----

const PRECISION = 22;

function coefficients(inSize: number, outSize: number) {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = filterScale;
  const table: { first: number; fixed: number[] }[] = [];
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const first = Math.max(Math.trunc(center - support + 0.5), 0);
    const end = Math.min(Math.trunc(center + support + 0.5), inSize);
    const weights: number[] = [];
    let sum = 0;
    for (let x = first; x < end; x++) {
      const t = Math.abs((x - center + 0.5) * (1 / filterScale));
      const w = t < 1 ? 1 - t : 0;
      weights.push(w);
      sum += w;
    }
    table.push({ first, fixed: weights.map((w) => Math.trunc(0.5 + (sum ? w / sum : w) * (1 << PRECISION))) });
  }
  return table;
}

/** Resamples one axis of an RGB image. alongX = true changes the width, false the height. */
function pass(src: Uint8Array, width: number, height: number, outSize: number, alongX: boolean): Uint8Array {
  const inSize = alongX ? width : height;
  if (inSize === outSize) return src;
  const table = coefficients(inSize, outSize);
  const outW = alongX ? outSize : width;
  const outH = alongX ? height : outSize;
  const step = alongX ? 3 : width * 3;
  const out = new Uint8Array(outW * outH * 3);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const { first, fixed } = table[alongX ? x : y]!;
      const start = alongX ? (y * width + first) * 3 : (first * width + x) * 3;
      for (let c = 0; c < 3; c++) {
        let acc = 1 << (PRECISION - 1);
        for (let k = 0; k < fixed.length; k++) acc += src[start + k * step + c]! * fixed[k]!;
        out[(y * outW + x) * 3 + c] = Math.min(Math.max(acc >> PRECISION, 0), 255);
      }
    }
  }
  return out;
}

export function resizeBilinearAA(rgb: Uint8Array, width: number, height: number, outW: number, outH: number) {
  // Pillow's pass order
  const verticalFirst = height - outH > 0 && height - outH > (width - outW) * 2;
  if (verticalFirst) return pass(pass(rgb, width, height, outH, false), width, outH, outW, true);
  return pass(pass(rgb, width, height, outW, true), outW, height, outH, false);
}

export function classifierInput(image: Rgba): Float32Array {
  const mean = [0.485, 0.456, 0.406].map(Math.fround);
  const std = [0.229, 0.224, 0.225].map(Math.fround);
  const small = resizeBilinearAA(toRgb(image), image.width, image.height, CLS_SIZE, CLS_SIZE);
  const area = CLS_SIZE * CLS_SIZE;
  const out = new Float32Array(3 * area);
  for (let p = 0; p < area; p++) {
    for (let c = 0; c < 3; c++) {
      const unit = Math.fround(small[p * 3 + c]! / 255);
      out[c * area + p] = Math.fround(unit - mean[c]!) / std[c]!;
    }
  }
  return out;
}

// ---- detector: Ultralytics letterbox with cv2.INTER_LINEAR (no antialias) ----

/** Python's round(): halves go to the even neighbour. */
export function roundHalfEven(v: number): number {
  const floor = Math.floor(v);
  const diff = v - floor;
  if (diff !== 0.5) return diff < 0.5 ? floor : floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}

const COEF = 2048; // OpenCV: INTER_RESIZE_COEF_SCALE

function linearTable(inSize: number, outSize: number, clampWeights: boolean) {
  const scale = 1 / (outSize / inSize);
  const i0 = new Int32Array(outSize);
  const i1 = new Int32Array(outSize);
  const w0 = new Int32Array(outSize);
  const w1 = new Int32Array(outSize);
  for (let d = 0; d < outSize; d++) {
    let f = Math.fround((d + 0.5) * scale - 0.5);
    let s = Math.floor(f);
    f = Math.fround(f - s);
    // OpenCV zeroes the weight at the borders horizontally; vertically it only clamps the row index.
    if (clampWeights && s < 0) { s = 0; f = 0; }
    if (clampWeights && s >= inSize - 1) { s = inSize - 1; f = 0; }
    i0[d] = Math.min(Math.max(s, 0), inSize - 1);
    i1[d] = Math.min(Math.max(s + 1, 0), inSize - 1);
    w0[d] = roundHalfEven((1 - f) * COEF);
    w1[d] = roundHalfEven(f * COEF);
  }
  return { i0, i1, w0, w1 };
}

/** cv2.resize(..., interpolation=cv2.INTER_LINEAR) for 8-bit RGB, in OpenCV's fixed-point arithmetic. */
export function resizeLinear(rgb: Uint8Array, width: number, height: number, outW: number, outH: number) {
  const xs = linearTable(width, outW, true);
  const ys = linearTable(height, outH, false);
  const out = new Uint8Array(outW * outH * 3);
  const rowLength = outW * 3;
  const horizontal = (y: number, row: Int32Array) => {
    const base = y * width * 3;
    for (let x = 0; x < outW; x++) {
      const a = base + xs.i0[x]! * 3;
      const b = base + xs.i1[x]! * 3;
      for (let c = 0; c < 3; c++) row[x * 3 + c] = rgb[a + c]! * xs.w0[x]! + rgb[b + c]! * xs.w1[x]!;
    }
  };
  const top = new Int32Array(rowLength);
  const bottom = new Int32Array(rowLength);
  for (let y = 0; y < outH; y++) {
    horizontal(ys.i0[y]!, top);
    horizontal(ys.i1[y]!, bottom);
    const b0 = ys.w0[y]!;
    const b1 = ys.w1[y]!;
    for (let k = 0; k < rowLength; k++) {
      out[y * rowLength + k] = (((b0 * (top[k]! >> 4)) >> 16) + ((b1 * (bottom[k]! >> 4)) >> 16) + 2) >> 2;
    }
  }
  return out;
}

export interface Letterbox { scale: number; left: number; top: number; newW: number; newH: number }

export function letterboxGeometry(width: number, height: number): Letterbox {
  const scale = Math.min(DET_SIZE / height, DET_SIZE / width);
  const newW = roundHalfEven(width * scale);
  const newH = roundHalfEven(height * scale);
  return {
    scale, newW, newH,
    left: roundHalfEven((DET_SIZE - newW) / 2 - 0.1),
    top: roundHalfEven((DET_SIZE - newH) / 2 - 0.1),
  };
}

export function detectorInput(image: Rgba): { tensor: Float32Array } & Letterbox {
  const box = letterboxGeometry(image.width, image.height);
  let rgb = toRgb(image);
  if (box.newW !== image.width || box.newH !== image.height) {
    rgb = resizeLinear(rgb, image.width, image.height, box.newW, box.newH);
  }
  const area = DET_SIZE * DET_SIZE;
  const tensor = new Float32Array(3 * area).fill(PAD_VALUE / 255);
  for (let y = 0; y < box.newH; y++) {
    for (let x = 0; x < box.newW; x++) {
      const src = (y * box.newW + x) * 3;
      const dst = (y + box.top) * DET_SIZE + x + box.left;
      for (let c = 0; c < 3; c++) tensor[c * area + dst] = rgb[src + c]! / 255;
    }
  }
  return { tensor, ...box };
}
