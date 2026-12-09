// The whole demo as one mountable component: mountDemo(el, { modelBaseUrl, basePath, theme }).
import './demo.css';
import { Inference } from './client';
import { DATASETS, MODEL_BASE_URL, MODELS, type Dataset } from './config';
import { figures, SOURCES } from './data';
import { DEFAULT_CONF, type Box } from './lib/detect';
import { lineCounts, percentile, verdict, type LineRecord } from './lib/verdict';
import { DEFAULT_LINKS, mountGuide, type GuideLinks } from './guide';
import type { Provider, Result, Source } from './protocol';

export interface DemoOptions {
  /** Where the ONNX files are fetched from. Default: the build's MODEL_BASE_URL. */
  modelBaseUrl?: string;
  /** Where samples/ is served from. Default: the Vite base path. */
  basePath?: string;
  /** 'dark' (default), 'light', or CSS custom properties such as { '--demo-accent': '#f90' }. */
  theme?: 'dark' | 'light' | Record<string, string>;
  /** Targets of the thesis, repository and ERRATA links in the guide. */
  links?: Partial<GuideLinks>;
}

export interface DemoHandle { destroy(): void }

interface Truth { class: string; x1: number; y1: number; x2: number; y2: number }
interface Sample { file: string; boxes: Truth[] }
interface Shown { result: Result; picture: ImageBitmap; truth: Truth[] | null; cropThreshold: number | null; name: string }

const CARD_TEXT: Record<Dataset, { what: string; defects: string }> = {
  'NEU-DET': { what: 'Steel surface', defects: 'crazing, inclusion, patches, pitted surface, rolled-in scale' },
  'DAGM': { what: 'Synthetic textures', defects: 'defect or none' },
  'KSDD2': { what: 'Electrical commutators', defects: 'defect or none' },
};

const STAGES = [
  ['Preprocess', 'preprocess'], ['YOLO', 'yolo'], ['NMS', 'nms'], ['Classifier', 'classifier'],
] as const;

const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
/** The scan line stays visible at least this long, so a 10 ms inference is still seen. */
const SCAN_MIN_MS = 450;

export function mountDemo(el: HTMLElement, options: DemoOptions = {}): DemoHandle {
  const modelBase = options.modelBaseUrl ?? MODEL_BASE_URL;
  const basePath = (options.basePath ?? import.meta.env.BASE_URL).replace(/\/?$/, '/');
  const links = { ...DEFAULT_LINKS, ...options.links };
  const stats = figures();

  el.innerHTML = template(stats.datasets['NEU-DET'].classes);
  const root = el.querySelector<HTMLElement>('.sdi-demo')!;
  const theme = options.theme ?? 'dark';
  if (typeof theme === 'string') root.dataset.theme = theme;
  else for (const [name, value] of Object.entries(theme)) root.style.setProperty(name, value);

  const $ = <T extends HTMLElement = HTMLElement>(id: string) => root.querySelector<T>(`#${id}`)!;
  const canvas = $<HTMLCanvasElement>('canvas');
  const conf = $<HTMLInputElement>('conf');
  const rate = $<HTMLInputElement>('rate');
  const crops = $<HTMLInputElement>('crops');
  const showTruth = $<HTMLInputElement>('truth');
  const runButton = $<HTMLButtonElement>('run');
  const gpuToggle = $<HTMLInputElement>('gpu');
  const track = $('samples');
  const viewport = $('viewport');
  const threshold = () => Number(conf.value);
  const cleanups: (() => void)[] = [mountGuide($('guide'), links)];
  const listen = <K extends keyof DocumentEventMap>(target: Document | HTMLElement, type: K, fn: (e: DocumentEventMap[K]) => void) => {
    target.addEventListener(type, fn as EventListener);
    cleanups.push(() => target.removeEventListener(type, fn as EventListener));
  };

  const forced = new URLSearchParams(location.search).get('ep');
  const forceProvider: Provider | undefined = forced === 'webgpu' || forced === 'wasm' ? forced : undefined;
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
  let destroyed = false;
  let line: { records: LineRecord[]; done: number[]; running: boolean; byFile: Map<string, LineRecord> } =
    { records: [], done: [], running: false, byFile: new Map() };

  const sampleUrl = (ds: Dataset, file: string) => new URL(`${basePath}samples/${ds}/${file}`, location.href).href;
  const status = (text: string) => { $('status').textContent = text; };
  const fail = (error: unknown) => {
    const message = error instanceof Error ? error.message : String(error);
    if (message !== 'cancelled') status(`Error: ${message}`);
  };

  // ---- scan line ----

  let scanSince = 0;
  let scanTimer: number | undefined;
  const scanStart = () => {
    clearTimeout(scanTimer);
    scanSince = performance.now();
    viewport.dataset.busy = 'true';
  };
  const scanStop = () => {
    clearTimeout(scanTimer);
    scanTimer = window.setTimeout(() => { viewport.dataset.busy = 'false'; }, Math.max(0, SCAN_MIN_MS - (performance.now() - scanSince)));
  };

  // ---- dataset ----

  async function selectDataset(next: Dataset) {
    const mine = ++generation;
    stopLine();
    dataset = next;
    ready = false;
    shown = null;
    scanStop();
    runButton.disabled = true;
    resetLine();
    renderResult();
    for (const button of $('datasets').querySelectorAll<HTMLButtonElement>('button')) {
      button.setAttribute('aria-pressed', String(button.dataset.ds === next));
    }
    $('crops-field').hidden = next !== 'NEU-DET';
    crops.checked = false;
    $('count-note').textContent = next === 'NEU-DET'
      ? 'NEU-DET has no defect-free images: an image is flagged when a box passes the threshold, and missed when none does.'
      : 'Per image: flagged means FAIL; missed means a defective image that passed; a false alarm is a good image that failed.';
    track.replaceChildren();
    root.dataset.dataset = next;

    const bars = new Map<string, HTMLProgressElement>();
    $('progress').replaceChildren(...(['detector', 'classifier'] as const).map((task) => {
      const label = document.createElement('div');
      label.className = 'sdi-load-row';
      const bar = Object.assign(document.createElement('progress'), { max: MODELS[next][task].bytes, value: 0 });
      bar.setAttribute('aria-label', `Download ${MODELS[next][task].file}`);
      bars.set(task, bar);
      const text = document.createElement('span');
      label.append(bar, `${MODELS[next][task].file} (${(MODELS[next][task].bytes / 1e6).toFixed(1)} MB) `, text);
      return label;
    }));
    status('Downloading models…');
    $('gpu-note').hidden = true;

    const loading = inference.load(next, (p) => {
      const bar = bars.get(p.task)!;
      bar.value = p.loaded;
      bar.parentElement!.querySelector('span')!.textContent = p.cached ? 'from cache' : `${Math.round((100 * p.loaded) / p.total)}%`;
    }, wantedProvider(), forceProvider !== undefined, modelBase);

    const response = await fetch(`${basePath}samples/${next}.json`);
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
    track.replaceChildren(...samples.map((sample) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'sdi-part';
      button.title = sample.file;
      button.dataset.file = sample.file;
      const stamp = document.createElement('span');
      stamp.className = 'sdi-part-stamp';
      button.append(Object.assign(new Image(72, 72), { src: sampleUrl(ds, sample.file), alt: sample.file }), stamp);
      button.onclick = () => { stopLine(); inspectSample(sample.file).catch(fail); };
      return button;
    }));
    markCurrent(shown?.name ?? null);
  }

  const part = (file: string) => track.querySelector<HTMLElement>(`[data-file="${CSS.escape(file)}"]`);
  function markCurrent(file: string | null) {
    for (const p of track.querySelectorAll('.sdi-part')) p.toggleAttribute('data-current', (p as HTMLElement).dataset.file === file);
  }
  function centerOnGate(file: string) {
    const p = part(file);
    if (!p) return;
    track.scrollTo({ left: p.offsetLeft + p.offsetWidth / 2 - track.clientWidth / 2, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }
  /** Stamps come from the line's records, so moving the threshold re-stamps them. */
  function renderStamps() {
    for (const p of track.querySelectorAll<HTMLElement>('.sdi-part')) {
      const record = line.byFile.get(p.dataset.file!);
      const stamp = p.querySelector<HTMLElement>('.sdi-part-stamp')!;
      if (!record || !dataset) { stamp.textContent = ''; delete p.dataset.stamp; continue; }
      const flagged = verdict(dataset, record, threshold()).flagged;
      stamp.textContent = flagged ? 'FAIL' : 'PASS';
      p.dataset.stamp = flagged ? 'fail' : 'pass';
    }
  }

  // ---- single image ----

  const cropThreshold = () => (dataset === 'NEU-DET' && crops.checked ? threshold() : null);
  let lastInput: { source: Source; truth: Truth[] | null; name: string } | null = null;

  async function inspectImage(source: Source, truth: Truth[] | null, name: string): Promise<Result | null> {
    if (!ready) { status('Pick a dataset first and wait for its models.'); return null; }
    const mine = ++latest;
    const forGeneration = generation;
    const cropsAt = cropThreshold();
    scanStart();
    try {
      const blob = source.blob ?? await (await fetch(source.url!)).blob();
      const [result, picture] = await Promise.all([inference.run(source, cropsAt), createImageBitmap(blob)]);
      if (mine !== latest || forGeneration !== generation) { picture.close(); return result; }
      lastInput = { source, truth, name };
      shown?.picture.close();
      shown = { result, picture, truth, cropThreshold: cropsAt, name };
      renderResult();
      return result;
    } finally {
      if (mine === latest) scanStop();
    }
  }

  function inspectSample(file: string) {
    const sample = samples.find((s) => s.file === file);
    if (!sample || !dataset) throw new Error(`unknown sample ${file}`);
    return inspectImage({ url: sampleUrl(dataset, file) }, sample.boxes, file);
  }

  const css = (name: string, fallback: string) => getComputedStyle(root).getPropertyValue(name).trim() || fallback;

  function drawBox(ctx: CanvasRenderingContext2D, [x1, y1, x2, y2]: Box, k: number, color: string, label: string, dashed = false) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dashed ? [8, 5] : []);
    ctx.strokeRect(x1 * k, y1 * k, (x2 - x1) * k, (y2 - y1) * k);
    if (!label) return;
    ctx.font = `600 13px ${css('--demo-font-mono', 'monospace')}`;
    const width = ctx.measureText(label).width + 8;
    const x = Math.min(x1 * k, ctx.canvas.width - width);
    const y = Math.max(y1 * k - 18, 0);
    ctx.fillStyle = color;
    ctx.fillRect(x, y, width, 18);
    ctx.fillStyle = css('--demo-on-accent', '#14110a');
    ctx.fillText(label, x + 4, y + 13);
  }

  function renderLatency(t: Result['timings'], classifierLabel: string) {
    const rows: [string, number, boolean][] = [
      ...STAGES.map(([name, key]): [string, number, boolean] => [key === 'classifier' ? classifierLabel : name, t[key], true]),
      ['Total', t.total, false],
    ];
    const slowest = Math.max(...rows.filter((r) => r[2]).map((r) => r[1]));
    $('latency').replaceChildren(...rows.map(([name, ms, isStage]) => {
      const tr = document.createElement('tr');
      if (!isStage) tr.className = 'sdi-total';
      const th = Object.assign(document.createElement('th'), { textContent: name, scope: 'row' });
      const bar = document.createElement('td');
      bar.className = 'sdi-bar-cell';
      if (isStage) {
        const fill = document.createElement('div');
        fill.className = 'sdi-bar';
        if (ms === slowest) fill.dataset.slowest = '';
        fill.style.width = `${Math.max((ms / t.total) * 100, ms > 0 ? 1 : 0)}%`;
        bar.append(fill);
      }
      const value = Object.assign(document.createElement('td'), { textContent: ms.toFixed(1), className: 'sdi-ms' });
      tr.append(th, bar, value);
      return tr;
    }));
  }

  function renderResult() {
    const ctx = canvas.getContext('2d')!;
    const lamp = $('lamp');
    const stamp = $('stamp');
    if (!shown || !dataset) {
      canvas.width = canvas.height = 640; // resets the pixels as well
      canvas.setAttribute('aria-label', 'No image yet');
      $('empty').hidden = false;
      $('empty-text').textContent = dataset ? 'Click a part on the conveyor, or drop an image.' : 'Choose a dataset to load its models.';
      lamp.className = 'sdi-lamp';
      $('gate').textContent = 'Reject gate: idle';
      $('verdict').textContent = '–';
      $('verdict').dataset.state = 'idle';
      stamp.textContent = '';
      delete stamp.dataset.state;
      $('reason').textContent = $('crop-note').textContent = '';
      $('latency').replaceChildren();
      markCurrent(null);
      return;
    }
    const { result, picture, truth } = shown;
    const k = 640 / Math.max(result.width, result.height);
    $('empty').hidden = true;
    canvas.width = Math.round(result.width * k);
    canvas.height = Math.round(result.height * k);
    ctx.drawImage(picture, 0, 0, canvas.width, canvas.height); // display only

    if (showTruth.checked && truth) {
      for (const t of truth) drawBox(ctx, [t.x1, t.y1, t.x2, t.y2], k, css('--demo-truth', '#e8eef5'), '', true);
    }
    const visible = result.detections.filter((d) => d.confidence >= threshold());
    for (const d of visible) {
      const crop = d.crop && crops.checked ? ` | crop: ${d.crop.label} ${d.crop.probability.toFixed(2)}` : '';
      drawBox(ctx, d.box, k, css('--demo-accent', '#ffb000'), `${d.className} ${d.confidence.toFixed(2)}${crop}`);
    }

    const v = verdict(dataset, { boxScores: result.detections.map((d) => d.confidence), clsName: result.classification.className }, threshold());
    const state = v.flagged ? 'fail' : 'pass';
    lamp.className = `sdi-lamp ${v.flagged ? 'reject' : 'pass'}`;
    $('gate').textContent = `Reject gate: ${v.flagged ? 'REJECT' : 'open'}`;
    $('verdict').textContent = v.label;
    $('verdict').dataset.state = state;
    stamp.textContent = v.flagged ? 'FAIL' : 'PASS';
    stamp.dataset.state = state;
    const p = result.classification.probabilities[result.classification.className]!;
    let truthText = '';
    if (showTruth.checked) {
      truthText = truth === null ? ' No ground truth for uploads.'
        : truth.length ? ` Ground truth: ${truth.length} box(es), ${[...new Set(truth.map((t) => t.class))].join(', ')}.`
          : ' Ground truth: no defect.';
    }
    $('reason').textContent = `${v.reason} (probability ${p.toFixed(2)}).${truthText}`;
    canvas.setAttribute('aria-label', `${dataset} image ${shown.name} with ${visible.length} predicted box${visible.length === 1 ? '' : 'es'} at or above ${threshold().toFixed(2)}. Verdict: ${v.flagged ? 'FAIL' : 'PASS'}.`);

    const unclassified = crops.checked && visible.some((d) => !d.crop);
    $('crop-note').textContent = unclassified ? 'Some boxes have no crop label: pick the image again to classify them.' : '';
    renderLatency(result.timings, shown.cropThreshold === null ? 'Classifier' : 'Classifier (image + crops)');
    markCurrent(shown.name);
  }

  // ---- run line ----

  function resetLine() {
    line = { records: [], done: [], running: false, byFile: new Map() };
    root.dataset.line = 'idle';
    renderLine();
  }

  function stopLine() {
    line.running = false;
    runButton.textContent = 'Run line';
    root.dataset.line = 'idle';
  }

  function achievedRate(done: number[]) {
    // Over the last 5 s, or the last two images when slower than that.
    const now = done.at(-1)!;
    let first = done.findIndex((t) => now - t <= 5000);
    first = Math.min(first, done.length - 2);
    return done.length < 2 ? NaN : ((done.length - 1 - first) * 1000) / (now - done[first]!);
  }

  function renderLine() {
    renderStamps();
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
    root.dataset.line = 'running';
    runButton.textContent = 'Stop';
    let due = performance.now();
    for (let i = 0; mine.running; i++) {
      const sample = samples[i % samples.length]!;
      if (i > 0 && i % samples.length === 0) { mine.byFile.clear(); renderStamps(); } // a new lap: the belt is clear again
      centerOnGate(sample.file);
      const result = await inspectSample(sample.file);
      if (!mine.running || !result) break;
      const record: LineRecord = {
        boxScores: result.detections.map((d) => d.confidence),
        clsName: result.classification.className,
        totalMs: result.timings.total,
        truthDefective: sample.boxes.length > 0,
      };
      mine.records.push(record);
      mine.byFile.set(sample.file, record);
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

  const counts = stats.datasets;
  $('datasets').append(...DATASETS.map((ds) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'sdi-card';
    button.dataset.ds = ds;
    button.setAttribute('aria-pressed', 'false');
    // The accessible name is the dataset name alone; the rest is the description.
    button.setAttribute('aria-labelledby', `card-${ds}-name`);
    button.setAttribute('aria-describedby', `card-${ds}-info`);
    const c = counts[ds];
    const images = c.crops !== c.images ? `${c.images} images · ${c.crops} crops` : `${c.images} images`;
    button.innerHTML = `
      <span class="sdi-card-name" id="card-${ds}-name">${ds}</span>
      <span class="sdi-card-info" id="card-${ds}-info">
        <span class="sdi-card-what">${CARD_TEXT[ds].what}</span>
        <span class="sdi-card-defects">${CARD_TEXT[ds].defects}</span>
      </span>
      <span class="sdi-card-count" aria-hidden="true">${images}<small>${c.evaluationSet}</small></span>`;
    button.onclick = () => selectDataset(ds).catch(fail);
    return button;
  }));
  $('count-source').textContent = `Counts: ${SOURCES.counts.replace('corrected/', 'corrected/\u200b')}`;

  conf.value = String(DEFAULT_CONF);
  const syncConf = () => { conf.style.setProperty('--fill', `${((threshold() - 0.05) / 0.85) * 100}%`); };
  syncConf();
  conf.oninput = () => {
    $('conf-value').textContent = threshold().toFixed(2);
    syncConf();
    renderResult(); // re-filters the stored result; the models are not run
    renderLine();
  };
  rate.oninput = () => { $('rate-value').textContent = rate.value; line.done = []; };
  showTruth.onchange = renderResult;
  crops.onchange = () => {
    if (!crops.checked) renderResult();
    else if (lastInput && shown && !line.running) inspectImage(lastInput.source, lastInput.truth, lastInput.name).catch(fail);
  };
  runButton.onclick = () => {
    if (line.running) stopLine();
    else runLine().catch((error) => { stopLine(); fail(error); });
  };
  // Browsers throttle hidden tabs, which would distort the rate and latency.
  listen(document, 'visibilitychange', () => { if (document.hidden) stopLine(); });

  function upload(file: File | undefined) {
    if (!file) return;
    stopLine();
    inspectImage({ blob: file }, null, file.name || 'uploaded image').catch(fail);
  }
  const stage = $('stage');
  const input = $<HTMLInputElement>('file');
  input.onchange = () => { upload(input.files?.[0]); input.value = ''; };
  const over = (on: boolean) => stage.classList.toggle('over', on);
  listen(stage, 'dragover', (e) => { e.preventDefault(); over(true); });
  listen(stage, 'dragleave', () => over(false));
  listen(stage, 'drop', (e) => { e.preventDefault(); over(false); upload((e as DragEvent).dataTransfer?.files[0]); });

  renderResult();

  // Used by the Playwright parity test.
  Object.assign(window, { demo: { selectDataset, inspectSample, isReady: () => ready } });

  return {
    destroy() {
      if (destroyed) return;
      destroyed = true;
      stopLine();
      clearTimeout(scanTimer);
      generation++;
      shown?.picture.close();
      // The client has no dispose(); end its worker directly rather than change the inference layer.
      (inference as unknown as { worker: Worker }).worker.terminate();
      for (const fn of cleanups) fn();
      el.replaceChildren();
    },
  };
}

const template = (neuClasses: number) => `
<div class="sdi-demo" data-theme="dark" data-line="idle">
  <header class="sdi-top">
    <div>
      <h1>Surface defect inspection</h1>
      <p>YOLOv8n and MobileNetV3-L from a master thesis, running in your browser.</p>
    </div>
    <p class="sdi-privacy"><span class="sdi-dot" aria-hidden="true"></span><span><strong>Images never leave the browser:</strong> there is no server that receives them.</span></p>
  </header>

  <section class="sdi-guide" id="guide" aria-label="Guide"></section>

  <main class="sdi-console">
    <section class="sdi-rail sdi-left" aria-labelledby="h-dataset">
      <h2 id="h-dataset" class="sdi-h">Dataset</h2>
      <div id="datasets" class="sdi-cards"></div>
      <p class="sdi-small sdi-dim" id="count-source"></p>
      <div class="sdi-loader">
        <div id="progress"></div>
        <p id="status" role="status" class="sdi-status">Pick a dataset to download its two models.</p>
        <label class="sdi-check"><input id="gpu" type="checkbox" /> <span>WebGPU: experimental (may be wrong on some GPUs)</span></label>
        <p id="gpu-note" class="sdi-warning" hidden>Some GPU drivers return wrong numbers now and then, which the
          start-up check against WebAssembly can miss. If results look odd, untick the WebGPU box.</p>
      </div>
    </section>

    <section class="sdi-stage" id="stage" aria-label="Inspection stage">
      <div class="sdi-viewport" id="viewport" data-busy="false">
        <div class="sdi-frame">
          <canvas id="canvas" width="640" height="640" role="img" aria-label="No image yet"></canvas>
          <div class="sdi-empty" id="empty"><p id="empty-text">Choose a dataset to load its models.</p></div>
          <div class="sdi-scan" aria-hidden="true"><span class="sdi-scan-bar"></span><span class="sdi-scan-label">SCANNING</span></div>
          <i class="sdi-corner tl"></i><i class="sdi-corner tr"></i><i class="sdi-corner bl"></i><i class="sdi-corner br"></i>
          <div class="sdi-stamp" id="stamp" aria-hidden="true"></div>
        </div>
      </div>
      <label id="drop" class="sdi-drop">Drop an image here, or click to choose one. It stays on this device.
        <input id="file" type="file" accept="image/*" />
      </label>
    </section>

    <aside class="sdi-rail sdi-right" aria-labelledby="h-result">
      <h2 id="h-result" class="sdi-h">Verdict</h2>
      <div class="sdi-gate"><span id="lamp" class="sdi-lamp" aria-hidden="true"></span><span id="gate">Reject gate: idle</span></div>
      <p id="verdict" class="sdi-verdict" data-state="idle" aria-live="polite">–</p>
      <p id="reason" class="sdi-small sdi-dim"></p>
      <label class="sdi-field">
        <span class="sdi-field-head">Confidence threshold <output id="conf-value" class="sdi-mono">0.25</output></span>
        <input id="conf" class="sdi-range" type="range" min="0.05" max="0.9" step="0.01" value="0.25" />
      </label>
      <label class="sdi-check"><input id="truth" type="checkbox" /> <span>Show ground truth (dashed)</span></label>
      <label id="crops-field" class="sdi-check" hidden><input id="crops" type="checkbox" /> <span>Classify crops</span></label>
      <p id="crop-note" class="sdi-small sdi-dim"></p>
      <table class="sdi-latency">
        <caption>Latency of this image (ms)</caption>
        <tbody id="latency"></tbody>
      </table>
      <p class="sdi-small sdi-dim">Measured on this device with performance.now(). Image decoding is not included.</p>
    </aside>

    <section class="sdi-belt" aria-labelledby="h-line">
      <div class="sdi-belt-head">
        <h2 id="h-line" class="sdi-h">Conveyor</h2>
        <div class="sdi-belt-controls">
          <label class="sdi-field sdi-rate">
            <span class="sdi-field-head">Target <output id="rate-value" class="sdi-mono">5</output> images/s</span>
            <input id="rate" class="sdi-range" type="range" min="1" max="15" step="1" value="5" />
          </label>
          <button id="run" class="sdi-run" type="button" disabled>Run line</button>
        </div>
        <dl class="sdi-live">
          <div><dt>Live images/s</dt><dd id="s-fps" class="sdi-mono">–</dd></div>
          <div><dt>p95 latency (ms)</dt><dd id="s-p95" class="sdi-mono">–</dd></div>
        </dl>
      </div>
      <div class="sdi-belt-wrap">
        <div class="sdi-gate-mark" aria-hidden="true"><span>GATE</span></div>
        <div id="samples" class="sdi-track"></div>
      </div>
      <dl class="sdi-stats">
        <div><dt>p50 latency (ms)</dt><dd id="s-p50" class="sdi-mono">–</dd></div>
        <div><dt>Inspected</dt><dd id="s-inspected" class="sdi-mono">0</dd></div>
        <div><dt>Flagged</dt><dd id="s-flagged" class="sdi-mono">0</dd></div>
        <div><dt>Missed defects</dt><dd id="s-missed" class="sdi-mono">0</dd></div>
        <div><dt>False alarms</dt><dd id="s-false" class="sdi-mono">0</dd></div>
      </dl>
      <p id="keep-up" class="sdi-warning" role="status"></p>
      <p id="count-note" class="sdi-small sdi-dim"></p>
    </section>
  </main>

  <section class="sdi-notes" aria-labelledby="h-limits">
    <h2 id="h-limits" class="sdi-h">Known limits</h2>
    <ul>
      <li>NEU-DET covers ${neuClasses} classes. Scratches was dropped in preprocessing, so the models cannot find it.</li>
      <li>DAGM and KSDD2 boxes come from segmentation masks.</li>
      <li>Nothing was tested on a production line. "Run line" replays still images.</li>
      <li>The samples are a small class-balanced selection from the test splits; counts on them are not an accuracy measurement.</li>
      <li>A browser may decode a JPEG slightly differently from the Python code used in the thesis.</li>
      <li>WebAssembly is the default and the checked path. WebGPU is optional and experimental: it gave wrong outputs on the one hardware GPU it was tested on (Intel Iris Xe, Linux, force-enabled).</li>
    </ul>
    <h3 class="sdi-h">Datasets and licences</h3>
    <ul>
      <li><a href="http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/">NEU surface defect database (NEU-DET)</a>, K. Song and Y. Yan, Northeastern University. Its page states no licence and asks users to cite the authors' work: K. Song and Y. Yan, Applied Surface Science 285 (2013) 858–864; Y. He, K. Song, Q. Meng and Y. Yan, IEEE Trans. Instrum. Meas. 69(4) (2020) 1493–1504.</li>
      <li><a href="https://zenodo.org/records/12750201">DAGM 2007, Weakly Supervised Learning for Industrial Optical Inspection</a>, M. Wieler, T. Hahn and F. A. Hamprecht. <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</li>
      <li><a href="https://www.vicos.si/resources/kolektorsdd2/">KolektorSDD2</a>, J. Božič, D. Tabernik and D. Skočaj, Computers in Industry (2021). <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a> (non-commercial use).</li>
    </ul>
  </section>
  <footer class="sdi-foot">Likith Jayaram Gowda</footer>
</div>`;
