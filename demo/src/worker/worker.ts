import { MODELS, modelUrl, type Dataset, type Task } from '../config';
import { CLS_SIZE, DET_SIZE, type Rgba } from '../lib/preprocess';
import type { FromWorker, Provider, Source, ToWorker } from '../protocol';
import { fetchModel } from './models';
import { inspect, type Runtime } from './pipeline';
import { TOLERANCE, classifierScores, detectorScores, disagreement } from './selfcheck';

const post = (message: FromWorker) => self.postMessage(message);

let dataset: Dataset | null = null;
let runtime: Runtime | null = null;
/** Sample images are decoded to RGBA once and reused. Uploads are not kept. */
const decoded = new Map<string, Rgba>();
/** A worker loads one build of ONNX Runtime. The WebGPU build also contains the WebAssembly provider. */
let build: Promise<typeof import('onnxruntime-web')> | undefined;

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

async function webgpuProblem(): Promise<string> {
  if (!navigator.gpu) return 'this browser has no WebGPU';
  const adapter = await navigator.gpu.requestAdapter().catch(() => null);
  if (!adapter) return 'no WebGPU adapter';
  // A software adapter emulates the GPU on the CPU and is far slower than WebAssembly.
  return adapter.info?.isFallbackAdapter ? 'only a software WebGPU adapter' : '';
}

// The default WebGPU settings (NHWC layout, basic validation) gave wrong outputs on an Intel Iris Xe GPU.
// These two options gave correct ones there.
const WEBGPU = { name: 'webgpu', preferredLayout: 'NCHW', validationMode: 'full' } as const;

async function createRuntime(
  provider: Provider, files: Uint8Array<ArrayBuffer>[], threads: number, detClasses: number, selfCheck: boolean,
): Promise<Runtime> {
  // Only the build that is needed gets downloaded.
  build ??= provider === 'webgpu' ? import('onnxruntime-web/webgpu') : import('onnxruntime-web/wasm');
  const ort = await build;
  ort.env.wasm.numThreads = threads;
  const sessions = [];
  try {
    for (const bytes of files) {
      const executionProviders = [provider === 'webgpu' ? WEBGPU : provider];
      sessions.push(await ort.InferenceSession.create(bytes, { executionProviders, logSeverityLevel: 3 }));
    }
    const rt = { Tensor: ort.Tensor, detector: sessions[0]!, classifier: sessions[1]! };
    // One warm-up run each, so the first timed result does not include shader compilation.
    for (const [session, size] of [[rt.detector, DET_SIZE], [rt.classifier, CLS_SIZE]] as const) {
      const input = new ort.Tensor('float32', new Float32Array(3 * size * size), [1, 3, size, size]);
      await session.run({ [session.inputNames[0]!]: input });
    }
    if (provider === 'webgpu' && selfCheck) {
      for (const [i, size, scores, name] of [
        [0, DET_SIZE, detectorScores(detClasses), 'detector'], [1, CLS_SIZE, classifierScores, 'classifier'],
      ] as const) {
        const reference = await ort.InferenceSession.create(files[i]!, { executionProviders: ['wasm'], logSeverityLevel: 3 });
        const worst = await disagreement(ort.Tensor, sessions[i]!, reference, size, scores).finally(() => reference.release());
        if (worst > TOLERANCE) throw new Error(`self-check: the ${name} disagrees with WebAssembly by ${worst.toFixed(2)}`);
      }
    }
    return rt;
  } catch (error) {
    await Promise.all(sessions.map((s) => s.release().catch(() => {})));
    throw error;
  }
}

async function load(message: Extract<ToWorker, { type: 'load' }>) {
  const { id, baseUrl, forced } = message;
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
  let provider: Provider = message.provider;
  let note = forced ? 'forced by ?ep=' : provider === 'webgpu' ? 'experimental' : '';
  // ?ep=webgpu skips the self-check, so that the parity test sees what the GPU really returns.
  const selfCheck = !forced;
  if (forced && provider === 'webgpu') note += ', self-check skipped';
  if (provider === 'webgpu') {
    const problem = await webgpuProblem();
    // ?ep=webgpu may still use a software adapter, for debugging.
    if (problem && forced && !navigator.gpu) throw new Error(`WebGPU not available: ${problem}`);
    if (problem && !forced) { provider = 'wasm'; note = `WebGPU not used: ${problem}`; }
  }
  try {
    runtime = await createRuntime(provider, files, threads, models.detClasses.length, selfCheck);
  } catch (error) {
    if (provider !== 'webgpu' || forced) throw error;
    note = `WebGPU not used: ${error instanceof Error ? error.message : error}`;
    provider = 'wasm';
    runtime = await createRuntime(provider, files, threads, models.detClasses.length, selfCheck);
  }
  post({ type: 'ready', id, provider, threads, note });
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
