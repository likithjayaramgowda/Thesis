import type { Dataset } from '../config';

export interface Verdict { label: string; flagged: boolean; reason: string }

export interface Evidence {
  boxScores: number[];
  /** Top-1 class of the whole-image classifier. */
  clsName: string;
}

/**
 * DAGM, KSDD2: FAIL if a box passes the threshold or the classifier says defective.
 * NEU-DET: the classifier's defect type. It has no defect-free images, so only the boxes drive the gate.
 */
export function verdict(dataset: Dataset, e: Evidence, threshold: number): Verdict {
  const boxes = e.boxScores.filter((s) => s >= threshold).length;
  const boxText = `${boxes} box${boxes === 1 ? '' : 'es'} at or above ${threshold.toFixed(2)}`;
  if (dataset === 'NEU-DET') {
    return { label: e.clsName, flagged: boxes > 0, reason: `defect type from the classifier; ${boxText}` };
  }
  const flagged = boxes > 0 || e.clsName === 'defective';
  return { label: flagged ? 'FAIL' : 'PASS', flagged, reason: `${boxText}; classifier says ${e.clsName}` };
}

export interface LineRecord extends Evidence { totalMs: number; truthDefective: boolean }

export function lineCounts(dataset: Dataset, records: LineRecord[], threshold: number) {
  const counts = { inspected: records.length, flagged: 0, missed: 0, falseAlarms: 0 };
  for (const r of records) {
    const { flagged } = verdict(dataset, r, threshold);
    if (flagged) counts.flagged++;
    if (!flagged && r.truthDefective) counts.missed++;
    if (flagged && !r.truthDefective) counts.falseAlarms++;
  }
  return counts;
}

/** Nearest-rank percentile. */
export function percentile(values: number[], p: number): number {
  if (!values.length) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(Math.ceil((p / 100) * sorted.length) - 1, 0)]!;
}
