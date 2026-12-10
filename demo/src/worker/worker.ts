import { MODELS, modelUrl, type Dataset, type Task } from '../config';
import { CLS_SIZE, DET_SIZE, type Rgba } from '../lib/preprocess';
import type { FromWorker, Source, ToWorker } from '../protocol';
import { fetchModel } from './models';
import { inspect, type Runtime } from './pipeline';

const post = (message: FromWorker) => self.postMessage(message);

let dataset: Dataset | null = null;
let runtime: Runtime | null = null;
/** Sample images are decoded to RGBA once and reused. Uploads are not kept. */
const decoded = new Map<string, Rgba>();

async function decodeImage({ blob, url }: Source): Promise<Rgba> {
  const known = url ? decoded.get(url) : undefined;
  if (known) return known;
  if (!blob) {
    const response = await fetch(url!);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    blob = await response.blob();
  }
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d', { willReadFrequently: true })!;
  context.drawImage(bitmap, 0, 0); // 1:1 copy to read the pixels; never used for scaling
  const { data, width, height } = context.getImageData(0, 0, bitmap.width, bitmap.height);
  bitmap.close();
  const image = { data, width, height };
  if (url) decoded.set(url, image);
  return image;
}

/**
 * Imported on demand so that it stays in its own file. ONNX Runtime starts its threads by loading the file it is
 * in; bundled into this worker, every thread would run this worker's code instead and loading would hang.
 */
const loadOrt = () => import('onnxruntime-web/wasm');

async function createRuntime(files: Uint8Array<ArrayBuffer>[], threads: number): Promise<Runtime> {
  const ort = await loadOrt();
  ort.env.wasm.numThreads = threads;
  const sessions: Runtime['detector'][] = [];
  try {
    for (const bytes of files) {
      sessions.push(await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], logSeverityLevel: 3 }));
    }
    const rt = { Tensor: ort.Tensor, detector: sessions[0]!, classifier: sessions[1]! };
    // One warm-up run each, so the first timed result does not include one-off setup.
    for (const [session, size] of [[rt.detector, DET_SIZE], [rt.classifier, CLS_SIZE]] as const) {
      const input = new ort.Tensor('float32', new Float32Array(3 * size * size), [1, 3, size, size]);
      await session.run({ [session.inputNames[0]!]: input });
    }
    return rt;
  } catch (error) {
    await Promise.all(sessions.map((s) => s.release().catch(() => {})));
    throw error;
  }
}

async function load(message: Extract<ToWorker, { type: 'load' }>) {
  const { id, baseUrl } = message;
  await Promise.all([runtime?.detector.release(), runtime?.classifier.release()]);
  runtime = null;
  dataset = message.dataset;
  const models = MODELS[dataset];
  const files = await Promise.all((['detector', 'classifier'] as Task[]).map((task) => {
    const expected = models[task];
    let reported = 0;
    return fetchModel(modelUrl(message.dataset, task, baseUrl), expected, (loaded, cached) => {
      if (loaded < expected.bytes && loaded - reported < expected.bytes / 100) return;
      reported = loaded;
      post({ type: 'progress', id, task, loaded, total: expected.bytes, cached });
    });
  }));

  // WebAssembly threads need a cross-origin isolated page.
  const threads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 1, 4) : 1;
  runtime = await createRuntime(files, threads);
  post({ type: 'ready', id, threads });
}

async function handle(message: ToWorker) {
  if (message.type === 'load') return load(message);
  if (!runtime || !dataset) throw new Error('no models loaded');
  const image = await decodeImage(message.source);
  const result = await inspect(runtime, MODELS[dataset], image, message.cropThreshold);
  post({ type: 'result', id: message.id, result });
}

// One message at a time: a session cannot run twice at once.
let queue = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  queue = queue
    .then(() => handle(data))
    .catch((error) => post({ type: 'error', id: data.id, message: String(error?.message ?? error) }));
};
