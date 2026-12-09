import './style.css';
import { Inference } from './client';
import { DATASETS, MODELS, type Dataset } from './config';
import { DEFAULT_CONF, type Box } from './lib/detect';
import { lineCounts, percentile, verdict, type LineRecord } from './lib/verdict';
import type { Provider, Result, Source } from './protocol';

interface Truth { class: string; x1: number; y1: number; x2: number; y2: number }
interface Sample { file: string; boxes: Truth[] }
interface Shown { result: Result; picture: ImageBitmap; truth: Truth[] | null; cropThreshold: number | null }

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('canvas');
const conf = $<HTMLInputElement>('conf');
const rate = $<HTMLInputElement>('rate');
const crops = $<HTMLInputElement>('crops');
const showTruth = $<HTMLInputElement>('truth');
const runButton = $<HTMLButtonElement>('run');
const threshold = () => Number(conf.value);

const forced = new URLSearchParams(location.search).get('ep');
const forceProvider: Provider | undefined = forced === 'webgpu' || forced === 'wasm' ? forced : undefined;
const gpuToggle = $<HTMLInputElement>('gpu');
/** WebAssembly unless the visitor opts in (or ?ep= says otherwise). */
const wantedProvider = (): Provider => forceProvider ?? (gpuToggle.checked ? 'webgpu' : 'wasm');

const inference = new Inference();
let dataset: Dataset | null = null;
let samples: Sample[] = [];
let ready = false;
/** Bumped on every dataset change; late replies for an older one are dropped. */
let generation = 0;
/** Bumped on every request to show an image; only the newest one is shown. */
let latest = 0;
let shown: Shown | null = null;
let line: { records: LineRecord[]; done: number[]; running: boolean } = { records: [], done: [], running: false };

const sampleUrl = (ds: Dataset, file: string) =>
  new URL(`${import.meta.env.BASE_URL}samples/${ds}/${file}`, location.href).href;
const status = (text: string) => { $('status').textContent = text; };
const fail = (error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  if (message !== 'cancelled') status(`Error: ${message}`);
};

// ---- dataset ----

async function selectDataset(next: Dataset) {
  const mine = ++generation;
  stopLine();
  dataset = next;
  ready = false;
  shown = null;
  runButton.disabled = true;
  resetLine();
  renderResult();
  for (const button of $('datasets').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.textContent === next));
  }
  $('crops-field').hidden = next !== 'NEU-DET';
  crops.checked = false;
  $('count-note').textContent = next === 'NEU-DET'
    ? 'NEU-DET has no defect-free images: an image is flagged when a box passes the threshold, and missed when none does.'
    : 'Per image: flagged means FAIL; missed means a defective image that passed; a false alarm is a good image that failed.';
  $('samples').replaceChildren();

  const bars = new Map<string, HTMLProgressElement>();
  $('progress').replaceChildren(...(['detector', 'classifier'] as const).map((task) => {
    const label = document.createElement('div');
    const bar = Object.assign(document.createElement('progress'), { max: MODELS[next][task].bytes, value: 0 });
    bars.set(task, bar);
    label.append(bar, `${MODELS[next][task].file} (${(MODELS[next][task].bytes / 1e6).toFixed(1)} MB) `, document.createElement('span'));
    return label;
  }));
  status('Downloading models…');
  $('gpu-note').hidden = true;

  const loading = inference.load(next, (p) => {
    const bar = bars.get(p.task)!;
    bar.value = p.loaded;
    bar.parentElement!.querySelector('span')!.textContent = p.cached ? 'from cache' : `${Math.round((100 * p.loaded) / p.total)}%`;
  }, wantedProvider(), forceProvider !== undefined);

  const response = await fetch(`${import.meta.env.BASE_URL}samples/${next}.json`);
  const json = await response.json();
  if (mine !== generation) return;
  samples = json.images;
  renderStrip(next);

  const info = await loading;
  if (mine !== generation) return;
  ready = true;
  runButton.disabled = false;
  const name = info.provider === 'webgpu' ? 'WebGPU' : `WebAssembly (${info.threads} thread${info.threads === 1 ? '' : 's'})`;
  status(`Ready. Running on ${name}${info.note ? `; ${info.note}` : ''}.`);
  $('status').dataset.provider = info.provider;
  $('gpu-note').hidden = info.provider !== 'webgpu';
}

function renderStrip(ds: Dataset) {
  $('samples').replaceChildren(...samples.map((sample) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.title = sample.file;
    button.append(Object.assign(new Image(72, 72), { src: sampleUrl(ds, sample.file), alt: sample.file }));
    button.onclick = () => { stopLine(); inspectSample(sample.file).catch(fail); };
    return button;
  }));
}

// ---- single image ----

const cropThreshold = () => (dataset === 'NEU-DET' && crops.checked ? threshold() : null);
let lastInput: { source: Source; truth: Truth[] | null } | null = null;

async function inspectImage(source: Source, truth: Truth[] | null): Promise<Result | null> {
  if (!ready) { status('Pick a dataset first and wait for its models.'); return null; }
  const mine = ++latest;
  const forGeneration = generation;
  const cropsAt = cropThreshold();
  const blob = source.blob ?? await (await fetch(source.url!)).blob();
  const [result, picture] = await Promise.all([inference.run(source, cropsAt), createImageBitmap(blob)]);
  if (mine !== latest || forGeneration !== generation) { picture.close(); return result; }
  lastInput = { source, truth };
  shown?.picture.close();
  shown = { result, picture, truth, cropThreshold: cropsAt };
  renderResult();
  return result;
}

function inspectSample(file: string) {
  const sample = samples.find((s) => s.file === file);
  if (!sample || !dataset) throw new Error(`unknown sample ${file}`);
  return inspectImage({ url: sampleUrl(dataset, file) }, sample.boxes);
}

function drawBox(ctx: CanvasRenderingContext2D, [x1, y1, x2, y2]: Box, k: number, color: string, label: string, dashed = false) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.setLineDash(dashed ? [8, 5] : []);
  ctx.strokeRect(x1 * k, y1 * k, (x2 - x1) * k, (y2 - y1) * k);
  if (!label) return;
  ctx.font = '14px system-ui, sans-serif';
  const width = ctx.measureText(label).width + 8;
  const x = Math.min(x1 * k, ctx.canvas.width - width);
  const y = Math.max(y1 * k - 18, 0);
  ctx.fillStyle = color;
  ctx.fillRect(x, y, width, 18);
  ctx.fillStyle = '#000';
  ctx.fillText(label, x + 4, y + 13);
}

function renderResult() {
  const ctx = canvas.getContext('2d')!;
  const lamp = $('lamp');
  if (!shown || !dataset) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    lamp.className = 'lamp';
    $('gate').textContent = 'Reject gate: idle';
    $('verdict').textContent = '–';
    $('reason').textContent = $('crop-note').textContent = '';
    $('latency').replaceChildren();
    return;
  }
  const { result, picture, truth } = shown;
  const k = 640 / Math.max(result.width, result.height);
  canvas.width = Math.round(result.width * k);
  canvas.height = Math.round(result.height * k);
  ctx.drawImage(picture, 0, 0, canvas.width, canvas.height); // display only

  if (showTruth.checked && truth) {
    for (const t of truth) drawBox(ctx, [t.x1, t.y1, t.x2, t.y2], k, '#22d3ee', '', true);
  }
  const visible = result.detections.filter((d) => d.confidence >= threshold());
  for (const d of visible) {
    const crop = d.crop && crops.checked ? ` | crop: ${d.crop.label} ${d.crop.probability.toFixed(2)}` : '';
    drawBox(ctx, d.box, k, '#facc15', `${d.className} ${d.confidence.toFixed(2)}${crop}`);
  }

  const v = verdict(dataset, { boxScores: result.detections.map((d) => d.confidence), clsName: result.classification.className }, threshold());
  lamp.className = `lamp ${v.flagged ? 'reject' : 'pass'}`;
  $('gate').textContent = `Reject gate: ${v.flagged ? 'REJECT' : 'open'}`;
  $('verdict').textContent = v.label;
  const p = result.classification.probabilities[result.classification.className]!;
  let truthText = '';
  if (showTruth.checked) {
    truthText = truth === null ? ' No ground truth for uploads.'
      : truth.length ? ` Ground truth: ${truth.length} box(es), ${[...new Set(truth.map((t) => t.class))].join(', ')}.`
        : ' Ground truth: no defect.';
  }
  $('reason').textContent = `${v.reason} (probability ${p.toFixed(2)}).${truthText}`;

  const unclassified = crops.checked && visible.some((d) => !d.crop);
  $('crop-note').textContent = unclassified ? 'Some boxes have no crop label: pick the image again to classify them.' : '';

  const t = result.timings;
  const rows: [string, number][] = [['Preprocess', t.preprocess], ['YOLO', t.yolo], ['NMS', t.nms],
    [shown.cropThreshold === null ? 'Classifier' : 'Classifier (image + crops)', t.classifier], ['Total', t.total]];
  $('latency').replaceChildren(...rows.map(([name, ms]) => {
    const tr = document.createElement('tr');
    tr.append(...[name, ms.toFixed(1)].map((text) => Object.assign(document.createElement('td'), { textContent: text })));
    return tr;
  }));
}

// ---- run line ----

function resetLine() {
  line = { records: [], done: [], running: false };
  renderLine();
}

function stopLine() {
  line.running = false;
  runButton.textContent = 'Run line';
}

function achievedRate(done: number[]) {
  // Over the last 5 s, or the last two images when slower than that.
  const now = done.at(-1)!;
  let first = done.findIndex((t) => now - t <= 5000);
  first = Math.min(first, done.length - 2);
  return done.length < 2 ? NaN : ((done.length - 1 - first) * 1000) / (now - done[first]!);
}

function renderLine() {
  if (!dataset) return;
  const counts = lineCounts(dataset, line.records, threshold());
  const totals = line.records.map((r) => r.totalMs);
  const fps = line.done.length > 1 ? achievedRate(line.done) : NaN;
  const show = (id: string, value: number, digits = 0) => { $(id).textContent = Number.isFinite(value) ? value.toFixed(digits) : '–'; };
  show('s-fps', fps, 1);
  show('s-p50', percentile(totals, 50), 1);
  show('s-p95', percentile(totals, 95), 1);
  show('s-inspected', counts.inspected);
  show('s-flagged', counts.flagged);
  show('s-missed', counts.missed);
  show('s-false', counts.falseAlarms);
  const target = Number(rate.value);
  $('keep-up').textContent = line.done.length > 3 && fps < target * 0.95
    ? `This device does not keep up: ${fps.toFixed(1)} of ${target} images/s achieved.` : '';
}

async function runLine() {
  resetLine();
  const mine = line;
  mine.running = true;
  runButton.textContent = 'Stop';
  let due = performance.now();
  for (let i = 0; mine.running; i++) {
    const sample = samples[i % samples.length]!;
    const result = await inspectSample(sample.file);
    if (!mine.running || !result) break;
    mine.records.push({
      boxScores: result.detections.map((d) => d.confidence),
      clsName: result.classification.className,
      totalMs: result.timings.total,
      truthDefective: sample.boxes.length > 0,
    });
    mine.done.push(performance.now());
    renderLine();
    // One image in flight at a time. A slow device starts the next one at once; nothing is queued.
    due = Math.max(due + 1000 / Number(rate.value), performance.now());
    await new Promise((resolve) => setTimeout(resolve, due - performance.now()));
  }
}

// ---- wiring ----

gpuToggle.checked = forceProvider === 'webgpu';
gpuToggle.disabled = forceProvider !== undefined;
gpuToggle.onchange = () => { if (dataset) selectDataset(dataset).catch(fail); };

$('datasets').append(...DATASETS.map((ds) => {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = ds;
  button.setAttribute('aria-pressed', 'false');
  button.onclick = () => selectDataset(ds).catch(fail);
  return button;
}));

conf.value = String(DEFAULT_CONF);
conf.oninput = () => {
  $('conf-value').textContent = threshold().toFixed(2);
  renderResult(); // re-filters the stored result; the models are not run
  renderLine();
};
rate.oninput = () => { $('rate-value').textContent = rate.value; line.done = []; };
showTruth.onchange = renderResult;
crops.onchange = () => {
  if (!crops.checked) renderResult();
  else if (lastInput && shown && !line.running) inspectImage(lastInput.source, lastInput.truth).catch(fail);
};
runButton.onclick = () => {
  if (line.running) stopLine();
  else runLine().catch((error) => { stopLine(); fail(error); });
};
// Browsers throttle hidden tabs, which would distort the rate and latency.
document.addEventListener('visibilitychange', () => { if (document.hidden) stopLine(); });

function upload(file: File | undefined) {
  if (!file) return;
  stopLine();
  inspectImage({ blob: file }, null).catch(fail);
}
const drop = $('drop');
const input = $<HTMLInputElement>('file');
input.onchange = () => { upload(input.files?.[0]); input.value = ''; };
// Dropping outside the box must not navigate away from the page.
for (const type of ['dragover', 'drop']) addEventListener(type, (e) => e.preventDefault());
drop.addEventListener('dragover', () => drop.classList.add('over'));
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { drop.classList.remove('over'); upload(e.dataTransfer?.files[0]); });

// Used by the Playwright parity test.
Object.assign(window, { demo: { selectDataset, inspectSample, isReady: () => ready } });
