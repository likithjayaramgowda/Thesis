// "How it works" drawer: three tabs, open on first visit, state remembered in localStorage.
import { figures, SOURCES } from './data';

export interface GuideLinks { repo: string; ref: string; thesisPdf: string }

export const DEFAULT_LINKS: GuideLinks = {
  repo: 'https://github.com/likithjayaramgowda/Thesis',
  // ERRATA and results/corrected/ are on this branch until it is merged.
  ref: 'portfolio',
  thesisPdf: 'Computer Vision and Deep Learning for Real time Inspection (3121844).pdf',
};

const STORAGE_KEY = 'sdi-demo:guide-open';

const readOpen = (): boolean => {
  try { return localStorage.getItem(STORAGE_KEY) !== '0'; } catch { return true; }
};
const writeOpen = (open: boolean) => {
  try { localStorage.setItem(STORAGE_KEY, open ? '1' : '0'); } catch { /* storage blocked: not remembered */ }
};

const TABS = [
  { id: 'use', label: 'How to use' },
  { id: 'does', label: 'What it does' },
  { id: 'works', label: 'How it works' },
] as const;

function blob(links: GuideLinks, path: string) {
  return `${links.repo}/blob/${links.ref}/${path.split('/').map(encodeURIComponent).join('/')}`;
}

function panels(links: GuideLinks): Record<(typeof TABS)[number]['id'], string> {
  const f = figures();
  const { 'NEU-DET': neu, DAGM: dagm, KSDD2: ksdd2 } = f.datasets;
  const score = (d: typeof neu) => `${d.classifierAccuracy} <span class="sdi-dim">(${d.classifierN})</span>`;
  const map = (d: typeof neu) => `${d.detectorMap50} <span class="sdi-dim">(${d.detectorN})</span>`;
  const csv = (path: string) => `<a href="${blob(links, path)}"><code>${path}</code></a>`;
  const stage = (name: string, sub: string, kind = '') =>
    `<li class="sdi-flow-step ${kind}"><b>${name}</b><span>${sub}</span></li>`;

  return {
    use: `
      <ol class="sdi-steps">
        <li><span><b>Pick a dataset</b> in the left rail. Its two models download once and are kept on this device.</span></li>
        <li><span><b>Click a part</b> on the conveyor, or <b>drop your own image</b> on the stage. It is processed here and not uploaded.</span></li>
        <li><span><b>Read the verdict.</b> The verdict, the reject-gate lamp, the boxes on the image and the per-stage latency bars all describe this one image.</span></li>
        <li><span><b>Try Run line.</b> The belt feeds each sample through once and stops by itself. It stamps each part <span class="sdi-when-none">PASS or FAIL (REJECT or OPEN on NEU-DET)</span><span class="sdi-when-neu">REJECT or OPEN</span><span class="sdi-when-other">PASS or FAIL</span>, with a live rate and p95 latency, then shows a summary.</span></li>
        <li><span><b>Move the confidence threshold.</b> Boxes below it disappear and the verdict and line counts update. The models are not run again.</span></li>
      </ol>`,
    does: `
      <div class="sdi-cols">
        <div>
          <h4>The three datasets</h4>
          <dl class="sdi-defs">
            <dt>NEU-DET</dt>
            <dd>Defects on steel surfaces, ${neu.crops} test crops from ${neu.images} images. The models cover ${neu.classes} of its classes: crazing, inclusion, patches, pitted surface and rolled-in scale. Scratches were dropped in preprocessing, so the demo cannot find them.</dd>
            <dt>DAGM</dt>
            <dd>Synthetic textures with or without a defect, ${dagm.images} test images.</dd>
            <dt>KSDD2</dt>
            <dd>Electrical commutators with or without a surface defect. Scored on a clean subset of ${ksdd2.images} images (see the limits on the next tab).</dd>
          </dl>
        </div>
        <div>
          <h4>Who decides what</h4>
          <dl class="sdi-defs">
            <dt>YOLOv8n</dt>
            <dd>Finds <em>where</em>: boxes with a class and a confidence. Anything at or above the threshold counts.</dd>
            <dt>MobileNetV3-L</dt>
            <dd>Judges the <em>whole image</em>: the defect type on NEU-DET, defective or not on DAGM and KSDD2.</dd>
            <dt>Reject gate</dt>
            <dd>On a line, a gate pushes a failed part off the belt. Here the lamp turns amber when a box reaches the threshold, or on DAGM and KSDD2 when the classifier says defective. NEU-DET has no defect-free images, so its gate follows the boxes only. Nothing is actuated.</dd>
          </dl>
        </div>
      </div>
      <table class="sdi-facts">
        <caption>Offline scores of the ONNX files this page runs (images scored in brackets)</caption>
        <thead><tr><th scope="col">Dataset</th><th scope="col">Test set</th><th scope="col">MobileNetV3-L accuracy</th><th scope="col">YOLOv8n mAP@50</th></tr></thead>
        <tbody>
          <tr><th scope="row">NEU-DET</th><td>${neu.evaluationSet}</td><td>${score(neu)}</td><td>${map(neu)}</td></tr>
          <tr><th scope="row">DAGM</th><td>${dagm.evaluationSet}</td><td>${score(dagm)}</td><td>${map(dagm)}</td></tr>
          <tr><th scope="row">KSDD2</th><td>${ksdd2.evaluationSet}</td><td>${score(ksdd2)}</td><td>${map(ksdd2)}</td></tr>
        </tbody>
      </table>
      <p class="sdi-why"><b>Why NEU-DET leads with the defect type.</b> Every NEU-DET image contains a defect, and the classifier is the stronger model there (MobileNetV3-L accuracy ${neu.testAccuracy}, ${csv(SOURCES.counts)}), so the verdict panel shows its defect type and no PASS or FAIL. YOLOv8n is weaker there (mAP@50 ${neu.detectorMap50}, ${csv(SOURCES.detector)}), probably because these defects are diffuse textures with no clear edges, so its boxes are shown only as an approximate location.</p>`,
    works: `
      <figure class="sdi-flow-figure">
        <ol class="sdi-flow" aria-label="Pipeline">
          ${stage('Image', 'decoded once')}
          <li class="sdi-flow-group" aria-label="Runs in a Web Worker with ONNX Runtime Web">
            <span class="sdi-flow-tag">Web Worker · ONNX Runtime Web</span>
            <ol>
              ${stage('Preprocess', 'letterbox · resize')}
              ${stage('YOLOv8n', 'ONNX · boxes')}
              ${stage('NMS', 'merge overlaps')}
              ${stage('MobileNetV3-L', 'ONNX · class')}
            </ol>
          </li>
          ${stage('Verdict', 'PASS / FAIL · gate', 'sdi-flow-end')}
        </ol>
        <figcaption>The main thread only draws. The models run in a worker, on WebAssembly by default.</figcaption>
      </figure>
      <div class="sdi-cols">
        <div>
          <h4>Why it runs on your device</h4>
          <p>There is no server to receive images, so nothing you drop here leaves the browser. The latency bars are your own hardware, measured with <code>performance.now()</code> after one warm-up run, without image decoding. After the first visit the models come from the browser cache.</p>
        </div>
        <div>
          <h4>Honest limits</h4>
          <ul class="sdi-limits">
            <li><b>KSDD2 was re-scored.</b> ${f.ksdd2.leakedTestImages} of ${f.ksdd2.testImages} of its test images had leaked into YOLO training, so only the ${f.ksdd2.cleanImages} clean images are used for scores and for the demo samples.</li>
            <li><b>Not tested on a real line.</b> Run line replays ${f.parity.images} still images per dataset in a loop.</li>
            <li><b>Browser matches Python</b> on those ${f.parity.images} images per dataset on WebAssembly (${f.parity.failures} failures in Chromium). WebGPU is optional and experimental: it had ${f.parity.webgpuFailures} failures on ${f.parity.webgpuFailedOn.join(', ') || 'no dataset'} on the one GPU tried.</li>
            <li><b>NEU-DET has ${neu.classes} classes.</b> The scratches class was lost; see the ERRATA.</li>
          </ul>
        </div>
      </div>
      <p class="sdi-links">
        <a href="${links.repo}/blob/${links.ref}/${encodeURIComponent(links.thesisPdf)}">Thesis PDF</a>
        <a href="${links.repo}/tree/${links.ref}/demo">Repository</a>
        <a href="${blob(links, 'docs/ERRATA.md')}">ERRATA</a>
      </p>`,
  };
}

export function mountGuide(host: HTMLElement, toggle: HTMLButtonElement, shell: HTMLElement, links: GuideLinks = DEFAULT_LINKS): () => void {
  const html = panels(links);
  const footnote = [SOURCES.counts, SOURCES.classifier, SOURCES.detector, SOURCES.leakage, SOURCES.parity, SOURCES.parityWebgpu];
  host.innerHTML = `
    <div class="sdi-scrim" data-close></div>
    <aside class="sdi-drawer" role="dialog" aria-modal="true" aria-labelledby="guide-title">
      <div class="sdi-drawer-head">
        <h2 id="guide-title">How it works</h2>
        <button type="button" class="sdi-close" id="guide-close" aria-label="Close guide">&times;</button>
      </div>
      <div class="sdi-drawer-scroll">
        <div class="sdi-tabs" role="tablist" aria-label="Guide sections">
          ${TABS.map((t, i) => `<button type="button" role="tab" class="sdi-tab" id="guide-tab-${t.id}" aria-controls="guide-panel-${t.id}" aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}">${t.label}</button>`).join('')}
        </div>
        ${TABS.map((t, i) => `<div role="tabpanel" class="sdi-tabpanel" id="guide-panel-${t.id}" aria-labelledby="guide-tab-${t.id}" ${i === 0 ? '' : 'hidden'}>${html[t.id]}</div>`).join('')}
        <p class="sdi-footnote">Numbers in this panel are read from <span>${footnote.map((p) => `<a href="${blob(links, p)}"><code>${p}</code></a>`).join(', ')}</span>.</p>
      </div>
    </aside>`;

  const drawer = host.querySelector<HTMLElement>('.sdi-drawer')!;
  const closeButton = host.querySelector<HTMLButtonElement>('#guide-close')!;
  let isOpen = false;
  let returnTo: HTMLElement | null = null;

  const focusable = () => [...drawer.querySelectorAll<HTMLElement>('button, a[href], [tabindex]:not([tabindex="-1"])')]
    .filter((el) => !el.closest('[hidden]') && !(el as HTMLButtonElement).disabled);

  // Esc closes; Tab and Shift+Tab stay inside the drawer.
  const onKey = (event: KeyboardEvent) => {
    if (event.key === 'Escape') { event.preventDefault(); setOpen(false); return; }
    if (event.key !== 'Tab') return;
    const items = focusable();
    const first = items[0]!;
    const last = items.at(-1)!;
    const active = document.activeElement as HTMLElement | null;
    if (!active || !drawer.contains(active)) { event.preventDefault(); first.focus(); }
    else if (event.shiftKey && active === first) { event.preventDefault(); last.focus(); }
    else if (!event.shiftKey && active === last) { event.preventDefault(); first.focus(); }
  };

  function setOpen(open: boolean, remember = true) {
    if (open === isOpen) return;
    isOpen = open;
    host.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    shell.inert = open; // nothing behind the drawer can be reached or read while it is open
    if (open) {
      returnTo = document.activeElement as HTMLElement | null;
      document.addEventListener('keydown', onKey);
      closeButton.focus();
    } else {
      document.removeEventListener('keydown', onKey);
      (returnTo && returnTo !== document.body && document.contains(returnTo) ? returnTo : toggle).focus();
    }
    if (remember) writeOpen(open);
  }

  toggle.onclick = () => setOpen(!isOpen);
  closeButton.onclick = () => setOpen(false);
  host.querySelector<HTMLElement>('[data-close]')!.onclick = () => setOpen(false);
  if (readOpen()) setOpen(true, false); // first visit, or last left open

  const tabs = [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
  const select = (index: number, focus = false) => {
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', String(i === index));
      tab.tabIndex = i === index ? 0 : -1;
      host.querySelector<HTMLElement>(`#${tab.getAttribute('aria-controls')}`)!.hidden = i !== index;
    });
    if (focus) tabs[index]!.focus();
  };
  tabs.forEach((tab, i) => {
    tab.onclick = () => select(i);
    tab.onkeydown = (event) => {
      const last = tabs.length - 1;
      const next = event.key === 'ArrowRight' ? (i === last ? 0 : i + 1)
        : event.key === 'ArrowLeft' ? (i === 0 ? last : i - 1)
          : event.key === 'Home' ? 0 : event.key === 'End' ? last : -1;
      if (next < 0) return;
      event.preventDefault();
      select(next, true);
    };
  });
  return () => {
    document.removeEventListener('keydown', onKey);
    shell.inert = false;
    host.replaceChildren();
  };
}
