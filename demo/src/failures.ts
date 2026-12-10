// "Where it fails" page. Images and captions come from public/gallery/<ds>/index.json, totals from
// results/corrected/failure_counts.csv; both are written by tools/make_failure_gallery.py.
import './standalone.css';
import './demo.css';
import './failures.css';
import countsCsv from '../../results/corrected/failure_counts.csv?raw';
import { DATASETS, type Dataset } from './config';
import { parseCsv } from './data';
import { DEFAULT_LINKS } from './guide';

interface Item { kind: 'miss' | 'false_alarm'; rank: number; image: string; caption: string }

const base = import.meta.env.BASE_URL;
const rows = parseCsv(countsCsv);
const counts = (dataset: Dataset, subset = 'full_test') => {
  const row = rows.find((r) => r.dataset === dataset && r.subset === subset);
  if (!row) throw new Error(`no ${dataset} ${subset} row in failure_counts.csv`);
  return row;
};
const source = (path: string) => `<a href="${DEFAULT_LINKS.repo}/blob/${DEFAULT_LINKS.ref}/${path}"><code>${path}</code></a>`;
const { confidence, match_iou: matchIou } = counts('DAGM');

function totals(ds: Dataset): string[] {
  const c = counts(ds);
  const boxes = `Detector: ${c.gt_boxes_missed} of ${c.gt_boxes} labelled defect boxes missed; ${c.false_alarm_boxes} of ${c.pred_boxes_scored} predicted boxes matched nothing.`;
  if (ds === 'NEU-DET') {
    return [
      `${c.n_images} test images, all with a defect, so there is no "good image called defective" here.`,
      boxes,
      `Classifier: wrong defect type on ${c.classifier_errors} of ${c.classifier_test_samples} test samples (full images and crops).`,
    ];
  }
  const lines = [
    `${c.n_images} test images: ${c.n_defective} defective, ${c.n_good} good.`,
    `Classifier: ${c.classifier_defective_called_ok} of ${c.n_defective} defective images called OK; ${c.classifier_good_called_defective} of ${c.n_good} good images called defective.`,
    `${boxes} It drew a box on ${c.good_images_with_box} good images.`,
  ];
  if (ds === 'KSDD2') {
    const clean = counts(ds, 'clean');
    lines.push(
      `${c.n_defective_without_box_label} defective images have no box label, so the box counts leave them out.`,
      `Part of this test split leaked into training. On the ${clean.n_images} clean images alone: ${clean.classifier_defective_called_ok} of ${clean.n_defective} defective called OK, ${clean.classifier_good_called_defective} of ${clean.n_good} good called defective, ${clean.gt_boxes_missed} of ${clean.gt_boxes} boxes missed. Examples that were also in training say so.`,
    );
  }
  return lines;
}

function figure(ds: Dataset, item: Item): string {
  const src = `${base}gallery/${ds}/${item.image}`;
  const title = `${ds} ${item.kind === 'miss' ? 'miss' : 'false alarm'} ${item.rank}`;
  return `<figure><a href="${src}"><img src="${src}" width="1112" height="416" loading="lazy" alt="${title}: ground truth, prediction and Grad-CAM side by side" /></a><figcaption>${item.caption}</figcaption></figure>`;
}

const app = document.getElementById('app')!;
app.innerHTML = `
<div class="sdi-demo sdi-fails" data-theme="dark">
  <div class="sdi-shell">
  <header class="sdi-top">
    <div>
      <h1>Where it fails</h1>
      <p>The worst mistakes of YOLOv8n and MobileNetV3-L on each test split.</p>
    </div>
    <a class="sdi-guide-btn" href="${base}">Back to the demo</a>
  </header>
  <main>
    <section class="sdi-notes">
      <h2 class="sdi-h">How to read this</h2>
      <ul>
        <li><b>Miss:</b> a labelled defect with no predicted box of the same class at IoU ${matchIou} or more, or a defective image the classifier calls OK. The detector runs at confidence ${confidence}.</li>
        <li><b>False alarm:</b> a predicted box that matches no labelled defect, or a good image the classifier calls defective.</li>
        <li><b>Worst first:</b> misses by both models rank above misses by one, then by how sure the classifier was. False alarms on good images rank first, then boxes far from any defect, then by score.</li>
        <li><b>Grad-CAM</b> shows which areas raised the classifier's score: for "defective" on DAGM and KSDD2, for the predicted type on NEU-DET. Each map is scaled to its own maximum, so a bright spot can still be weak evidence. It says nothing about the detector.</li>
        <li>These are hand-picked extremes by that rule, not typical results.</li>
      </ul>
      <p class="sdi-small sdi-dim">Totals are read from ${source('results/corrected/failure_counts.csv')}; the examples are listed in ${source('results/corrected/failure_cases.csv')}.</p>
    </section>
    <nav class="sdi-fails-nav" aria-label="Datasets">${DATASETS.map((ds) => `<a href="#${ds}">${ds}</a>`).join('')}</nav>
    ${DATASETS.map((ds) => `
    <section id="${ds}" class="sdi-fails-set" aria-labelledby="h-${ds}">
      <h2 id="h-${ds}">${ds}</h2>
      <ul class="sdi-small sdi-dim">${totals(ds).map((line) => `<li>${line}</li>`).join('')}</ul>
      <h3 class="sdi-h">Worst misses</h3>
      <div class="sdi-fails-list" data-kind="miss"><p class="sdi-dim">Loading…</p></div>
      <h3 class="sdi-h">Worst false alarms</h3>
      <div class="sdi-fails-list" data-kind="false_alarm"><p class="sdi-dim">Loading…</p></div>
    </section>`).join('')}
  </main>
  <section class="sdi-notes">
    <h2 class="sdi-h">Image credits</h2>
    <ul>
      <li><a href="http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/">NEU-DET</a>, K. Song and Y. Yan, Northeastern University. Its page states no licence.</li>
      <li><a href="https://zenodo.org/records/12750201">DAGM 2007</a>, M. Wieler, T. Hahn and F. A. Hamprecht. <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</li>
      <li><a href="https://www.vicos.si/resources/kolektorsdd2/">KolektorSDD2</a>, J. Božič, D. Tabernik and D. Skočaj. <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a> (non-commercial use). The panels adapted from it carry the same licence.</li>
    </ul>
    <p class="sdi-small sdi-dim">Images are resized, with boxes and heatmaps drawn on them.</p>
    <p class="sdi-small">Images from <a href="http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/">NEU-DET</a>, <a href="https://zenodo.org/records/12750201">DAGM 2007</a> and <a href="https://www.vicos.si/resources/kolektorsdd2/">KSDD2</a> (<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>), shown for non-commercial research and demonstration only.</p>
  </section>
  <footer class="sdi-foot">Likith Jayaram Gowda</footer>
  </div>
</div>`;

async function load(ds: Dataset) {
  const section = document.getElementById(ds)!;
  const lists = [...section.querySelectorAll<HTMLElement>('.sdi-fails-list')];
  try {
    const response = await fetch(`${base}gallery/${ds}/index.json`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const { items } = await response.json() as { items: Item[] };
    for (const list of lists) {
      list.innerHTML = items.filter((i) => i.kind === list.dataset.kind).map((i) => figure(ds, i)).join('')
        || '<p class="sdi-dim">None on this test split.</p>';
    }
  } catch (error) {
    for (const list of lists) list.textContent = `Could not load the examples: ${(error as Error).message}`;
  }
}

// The sections are built by script, so the browser cannot jump to #<dataset> until they are filled.
Promise.all(DATASETS.map(load)).then(() => { if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView(); });
