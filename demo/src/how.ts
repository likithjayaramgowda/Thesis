// Pipeline page: docs/img/pipeline.svg made interactive. Every number is read from a CSV at build time.
import './standalone.css';
import './demo.css';
import './how.css';
import diagram from '../../docs/img/pipeline.svg?raw';
import accuracyCsv from '../../results/corrected/accuracy_classification.csv?raw';
import benchCsv from '../../results/corrected/bench_v2.csv?raw';
import mapCsv from '../../results/corrected/bench_v2_yolo_map.csv?raw';
import parityCsv from '../../results/corrected/demo_browser_parity.csv?raw';
import tensorCsv from '../../results/corrected/demo_preprocessing_parity.csv?raw';
import failuresCsv from '../../results/corrected/failure_counts.csv?raw';
import leakageCsv from '../../results/corrected/ksdd2_leakage_counts.csv?raw';
import splitsCsv from '../../results/corrected/model_split_sizes.csv?raw';
import onnxCsv from '../../results/corrected/yolo_onnx_validation.csv?raw';
import { parseCsv } from './data';
import { DEFAULT_LINKS } from './guide';

function row(csv: string, where: Record<string, string>) {
  const hit = parseCsv(csv).find((r) => Object.entries(where).every(([k, v]) => r[k] === v));
  if (!hit) throw new Error(`no row ${JSON.stringify(where)} in CSV`);
  return hit;
}

interface Stage { id: string; name: string; what: string; files: string[]; figure: string; csv: string }

const tests = (dataset: string) => row(splitsCsv, { model_kind: 'classifier', dataset }).test;
const leak = row(leakageCsv, { source: 'datasets/KSDD2/labels/train.cache' });
const accuracy = row(accuracyCsv, { dataset: 'NEU-DET', model: 'mobilenet_v3_large' });
const map640 = row(mapCsv, { dataset: 'NEU-DET', model: 'yolov8n', format: 'tflite_fp32' });
const speed = row(benchCsv, { dataset: 'NEU-DET', model: 'yolov8n', format: 'onnx_fp32', scope: 'end_to_end', threads: '4' });
const parity = row(parityCsv, { dataset: 'NEU-DET', provider: 'wasm' });
const tensors = parseCsv(tensorCsv).filter((r) => r.images === 'samples');
const neu = row(failuresCsv, { dataset: 'NEU-DET', subset: 'full_test' });
const dagm = row(failuresCsv, { dataset: 'DAGM', subset: 'full_test' });
const onnx = row(onnxCsv, { dataset: 'NEU-DET', model: 'yolov8n' });

const LANES: { name: string; stages: Stage[] }[] = [
  {
    name: 'Offline (thesis)',
    stages: [
      {
        id: 'datasets', name: 'Datasets',
        what: 'Three public sets of surface images: steel strip (NEU-DET), synthetic textures (DAGM) and industrial parts (KSDD2). Each gets its own detector and classifier.',
        files: ['colab_notebooks/01_data_download_and_preprocessing.ipynb'],
        figure: `Classifier test samples: ${tests('NEU-DET')} on NEU-DET, ${tests('DAGM')} on DAGM, ${tests('KSDD2')} on KSDD2.`,
        csv: 'results/corrected/model_split_sizes.csv',
      },
      {
        id: 'split', name: 'Split + leakage check',
        what: 'Images are split into train, validation and test. I added the duplicate check in my audit, after training, and it found KSDD2 test images in the training data.',
        files: ['scripts/check_splits.py'],
        figure: `${leak.full_test_images_found} of ${leak.full_test_images} KSDD2 test images were in the detector's training list.`,
        csv: 'results/corrected/ksdd2_leakage_counts.csv',
      },
      {
        id: 'train', name: 'Train',
        what: 'YOLOv8n and YOLOv8s learn to draw boxes around defects. ResNet-50, EfficientNet-B0 and MobileNetV3-Large learn to classify images.',
        files: ['colab_notebooks/02_yolo_detection_training.ipynb', 'colab_notebooks/03_cnn_classification_training.ipynb'],
        figure: `MobileNetV3-Large reaches ${accuracy.test_accuracy} accuracy on ${accuracy.n_samples} NEU-DET test samples.`,
        csv: 'results/corrected/accuracy_classification.csv',
      },
      {
        id: 'export', name: 'Export',
        what: 'The trained models are converted to ONNX and TFLite so they can run without PyTorch.',
        files: ['colab_notebooks/04_model_optimization.ipynb'],
        figure: `NEU-DET YOLOv8n at 640×640 scores mAP@50 ${map640.map50} as TFLite, a difference of ${Math.abs(Number(map640.map50_minus_pytorch))} from PyTorch.`,
        csv: 'results/corrected/bench_v2_yolo_map.csv',
      },
      {
        id: 'audit', name: 'Benchmark + audit',
        what: 'I re-timed every format under the same conditions and checked the thesis results. Corrections are kept next to the original files.',
        files: ['scripts/bench_v2.py', 'docs/ERRATA.md'],
        figure: `NEU-DET YOLOv8n in ONNX takes a median ${speed.median_ms} ms per image, end to end on ${speed.threads} CPU threads (native, not in a browser).`,
        csv: 'results/corrected/bench_v2.csv',
      },
    ],
  },
  {
    name: 'Live demo (browser)',
    stages: [
      {
        id: 'image', name: 'Image',
        what: 'You pick a sample or drop your own file. It is decoded in the page and never uploaded.',
        files: ['demo/src/mount.ts'],
        figure: `The browser is tested against Python on ${parity.n_images} sample images per dataset.`,
        csv: 'results/corrected/demo_browser_parity.csv',
      },
      {
        id: 'preprocess', name: 'Preprocess',
        what: 'The image is prepared twice: letterboxed to 640×640 for the detector, and resized with antialiasing to 224×224 for the classifier.',
        files: ['demo/src/lib/preprocess.ts'],
        figure: `Largest difference from the Python input tensors on ${tensors[0]!.n_images} samples: ${Math.max(...tensors.map((r) => Number(r.max_abs_difference)))}.`,
        csv: 'results/corrected/demo_preprocessing_parity.csv',
      },
      {
        id: 'runtime', name: 'ONNX Runtime Web',
        what: 'Both models run on WebAssembly inside a Web Worker, so the page stays responsive.',
        files: ['demo/src/worker/worker.ts', 'demo/src/worker/pipeline.ts'],
        figure: `On the NEU-DET samples, box confidences differ from Python by at most ${parity.max_confidence_diff}.`,
        csv: 'results/corrected/demo_browser_parity.csv',
      },
      {
        id: 'nms', name: 'NMS',
        what: 'The detector proposes many overlapping boxes. Non-maximum suppression keeps the strongest of each group.',
        files: ['demo/src/lib/detect.ts'],
        figure: `${parity.n_matched_boxes} of ${parity.n_expected_boxes} expected NEU-DET boxes are matched in the browser.`,
        csv: 'results/corrected/demo_browser_parity.csv',
      },
      {
        id: 'outputs', name: 'Boxes + class',
        what: 'YOLOv8n says where the defects are. MobileNetV3-Large judges the whole image.',
        files: ['demo/src/worker/pipeline.ts'],
        figure: `On NEU-DET the detector misses ${neu.gt_boxes_missed} of ${neu.gt_boxes} labelled boxes, while the classifier is wrong on ${neu.classifier_errors} of ${neu.classifier_test_samples} samples.`,
        csv: 'results/corrected/failure_counts.csv',
      },
      {
        id: 'verdict', name: 'Verdict',
        what: 'DAGM and KSDD2 fail an image if there is a box or the classifier says defective. NEU-DET shows the defect type.',
        files: ['demo/src/lib/verdict.ts'],
        figure: `On DAGM the classifier on its own called ${dagm.classifier_defective_called_ok} of ${dagm.n_defective} defective images OK.`,
        csv: 'results/corrected/failure_counts.csv',
      },
      {
        id: 'models', name: 'Models from Hugging Face',
        what: 'The browser downloads two ONNX files per dataset, checks their SHA-256 and caches them.',
        files: ['demo/src/config.ts', 'demo/src/worker/models.ts'],
        figure: `The NEU-DET detector file scores mAP@50 ${onnx.onnx_fp32_map50}; its PyTorch weights score ${onnx.pytorch_map50} in the same run.`,
        csv: 'results/corrected/yolo_onnx_validation.csv',
      },
    ],
  },
];

const stages = LANES.flatMap((lane) => lane.stages);
const base = import.meta.env.BASE_URL;
const link = (path: string) => `<a href="${DEFAULT_LINKS.repo}/blob/${DEFAULT_LINKS.ref}/${path}"><code>${path}</code></a>`;

const app = document.getElementById('app')!;
app.innerHTML = `
<div class="sdi-demo sdi-how" data-theme="dark">
  <div class="sdi-bg" aria-hidden="true"><div class="sdi-bg-grid"></div><div class="sdi-bg-band"></div><div class="sdi-bg-glow"></div></div>
  <div class="sdi-shell">
  <header class="sdi-top">
    <div>
      <h1>The pipeline</h1>
      <p>From three datasets to a verdict in your browser. Pick a stage to see what it does.</p>
    </div>
    <a class="sdi-guide-btn" href="${base}">Back to the demo</a>
  </header>
  <main>
    <div class="sdi-how-diagram">${diagram}</div>
    <div class="sdi-how-list">${LANES.map((lane) => `
      <h2 class="sdi-h">${lane.name}</h2>
      <ol>${lane.stages.map((s) => `<li><button type="button" data-stage="${s.id}" aria-pressed="false">${s.name}</button></li>`).join('')}</ol>`).join('')}
    </div>
    <section class="sdi-how-panel sdi-notes" id="panel" aria-live="polite"></section>
  </main>
  <footer class="sdi-foot">Likith Jayaram Gowda</footer>
  </div>
</div>`;

const svg = app.querySelector<SVGSVGElement>('.sdi-how-diagram svg')!;
// In the README it is one picture; here each stage is a button.
svg.setAttribute('role', 'group');
svg.setAttribute('aria-label', 'Pipeline stages');
const nodes = [...svg.querySelectorAll<SVGGElement>('[data-stage]')];
for (const node of nodes) {
  node.setAttribute('role', 'button');
  node.setAttribute('tabindex', '0');
  node.setAttribute('aria-label', stages.find((s) => s.id === node.dataset.stage)!.name);
}
const buttons = [...app.querySelectorAll<HTMLButtonElement>('.sdi-how-list button')];
const panel = document.getElementById('panel')!;
const main = app.querySelector('main')!;
const narrow = matchMedia('(max-width: 760px)');
let current = stages[0]!.id;

function select(id: string) {
  current = id;
  const s = stages.find((x) => x.id === id)!;
  for (const el of [...nodes, ...buttons]) el.setAttribute('aria-pressed', String(el.dataset.stage === id));
  panel.innerHTML = `
    <h2>${s.name}</h2>
    <p>${s.what}</p>
    <dl>
      <dt>In the repository</dt><dd>${s.files.map(link).join('<br>')}</dd>
      <dt>What it produced</dt><dd>${s.figure}<br>Source: ${link(s.csv)}</dd>
    </dl>`;
  // On a narrow screen the explanation opens right under the chosen stage.
  if (narrow.matches) buttons.find((b) => b.dataset.stage === id)!.after(panel);
  else main.append(panel);
}

for (const node of nodes) {
  const pick = () => select(node.dataset.stage!);
  node.addEventListener('pointerenter', pick);
  node.addEventListener('focus', pick);
  node.addEventListener('click', pick);
  node.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); }
  });
}
for (const button of buttons) button.addEventListener('click', () => select(button.dataset.stage!));
narrow.addEventListener('change', () => select(current));
select(current);
