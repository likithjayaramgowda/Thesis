import type { InferenceSession, Tensor } from 'onnxruntime-web';
import type { DatasetModels } from '../config';
import { decode, softmax } from '../lib/detect';
import { CLS_SIZE, DET_SIZE, classifierInput, detectorInput, type Rgba } from '../lib/preprocess';
import type { Result } from '../protocol';

export interface Runtime {
  Tensor: typeof Tensor;
  detector: InferenceSession;
  classifier: InferenceSession;
}

async function run(rt: Runtime, session: InferenceSession, data: Float32Array, size: number) {
  const input = new rt.Tensor('float32', data, [1, 3, size, size]);
  const outputs = await session.run({ [session.inputNames[0]!]: input });
  const output = outputs[session.outputNames[0]!]!;
  const values = (await output.getData()) as Float32Array;
  output.dispose();
  return values;
}

function cropImage(image: Rgba, [x1, y1, x2, y2]: number[]): Rgba | null {
  // Integer slicing without padding, as the NEU-DET crops in notebook 01.
  const left = Math.trunc(x1!), top = Math.trunc(y1!);
  const width = Math.trunc(x2!) - left, height = Math.trunc(y2!) - top;
  if (width < 1 || height < 1) return null;
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const start = ((top + y) * image.width + left) * 4;
    data.set(image.data.subarray(start, start + width * 4), y * width * 4);
  }
  return { data, width, height };
}

function classification(classes: string[], logits: Float32Array) {
  const probs = softmax(logits);
  const classId = probs.indexOf(Math.max(...probs));
  return {
    classId,
    className: classes[classId]!,
    probabilities: Object.fromEntries(classes.map((c, i) => [c, probs[i]!])),
  };
}

export async function inspect(
  rt: Runtime, models: DatasetModels, image: Rgba, cropThreshold: number | null,
): Promise<Result> {
  const t0 = performance.now();
  const det = detectorInput(image);
  const cls = classifierInput(image);
  const t1 = performance.now();
  const raw = await run(rt, rt.detector, det.tensor, DET_SIZE);
  const t2 = performance.now();
  const detections: Result['detections'] = decode(raw, models.detClasses, det, image.width, image.height);
  const t3 = performance.now();
  const whole = classification(models.clsClasses, await run(rt, rt.classifier, cls, CLS_SIZE));
  if (cropThreshold !== null) {
    for (const d of detections) {
      if (d.confidence < cropThreshold) continue;
      const crop = cropImage(image, d.box);
      if (!crop) continue;
      const c = classification(models.clsClasses, await run(rt, rt.classifier, classifierInput(crop), CLS_SIZE));
      d.crop = { label: c.className, probability: c.probabilities[c.className]! };
    }
  }
  const t4 = performance.now();
  return {
    width: image.width,
    height: image.height,
    detections,
    classification: whole,
    timings: { preprocess: t1 - t0, yolo: t2 - t1, nms: t3 - t2, classifier: t4 - t3, total: t4 - t0 },
  };
}
