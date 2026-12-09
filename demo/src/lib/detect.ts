// Decoding and NMS as in tools/make_demo_fixtures.py.
import type { Letterbox } from './preprocess';

export const IOU_THRESHOLD = 0.45;
export const DEFAULT_CONF = 0.25;
export const MIN_CONF = 0.05;
export const MAX_CONF = 0.9;

export type Box = [x1: number, y1: number, x2: number, y2: number];
export interface Detection { classId: number; className: string; confidence: number; box: Box }

export function iou(a: Box, b: Box): number {
  const w = Math.max(Math.min(a[2], b[2]) - Math.max(a[0], b[0]), 0);
  const h = Math.max(Math.min(a[3], b[3]) - Math.max(a[1], b[1]), 0);
  const inter = w * h;
  const area = (r: Box) => (r[2] - r[0]) * (r[3] - r[1]);
  return inter / (area(a) + area(b) - inter + 1e-9);
}

/** Greedy NMS. Returns the indices kept, highest score first; ties keep their input order. */
export function nms(boxes: Box[], scores: number[], threshold = IOU_THRESHOLD): number[] {
  let order = scores.map((_, i) => i).sort((a, b) => scores[b]! - scores[a]!);
  const keep: number[] = [];
  while (order.length) {
    const best = order[0]!;
    keep.push(best);
    order = order.slice(1).filter((i) => iou(boxes[best]!, boxes[i]!) <= threshold);
  }
  return keep;
}

/**
 * Raw YOLOv8 output [1, 4 + classes, anchors] to boxes in original pixels, highest confidence first.
 * Running this at a low threshold and filtering later gives the same set as running it at the higher
 * threshold, because greedy NMS only lets a box be suppressed by a higher-scoring one.
 */
export function decode(
  output: Float32Array, classes: string[], box: Letterbox, width: number, height: number, minConf = MIN_CONF,
): Detection[] {
  const rows = 4 + classes.length;
  const anchors = output.length / rows;
  if (!Number.isInteger(anchors)) throw new Error(`unexpected detector output length ${output.length}`);
  const perClass = classes.map(() => ({ boxes: [] as Box[], scores: [] as number[] }));
  for (let i = 0; i < anchors; i++) {
    let classId = 0;
    let score = output[4 * anchors + i]!;
    for (let c = 1; c < classes.length; c++) {
      const s = output[(4 + c) * anchors + i]!;
      if (s > score) { score = s; classId = c; }
    }
    if (!(score >= minConf)) continue;
    const cx = output[i]!;
    const cy = output[anchors + i]!;
    const w = output[2 * anchors + i]!;
    const h = output[3 * anchors + i]!;
    perClass[classId]!.boxes.push([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]);
    perClass[classId]!.scores.push(score);
  }
  const clip = (v: number, max: number) => Math.min(Math.max(v, 0), max);
  const found: Detection[] = [];
  perClass.forEach(({ boxes, scores }, classId) => {
    for (const i of nms(boxes, scores)) {
      const [x1, y1, x2, y2] = boxes[i]!;
      found.push({
        classId, className: classes[classId]!, confidence: scores[i]!,
        box: [
          clip((x1 - box.left) / box.scale, width), clip((y1 - box.top) / box.scale, height),
          clip((x2 - box.left) / box.scale, width), clip((y2 - box.top) / box.scale, height),
        ],
      });
    }
  });
  return found.sort((a, b) => b.confidence - a.confidence);
}

export function softmax(logits: ArrayLike<number>): number[] {
  const values = Array.from(logits);
  const max = Math.max(...values);
  const exp = values.map((v) => Math.exp(v - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map((v) => v / sum);
}
