import type { Dataset, Task } from './config';
import type { Detection } from './lib/detect';

export type Provider = 'webgpu' | 'wasm';

export interface Crop { label: string; probability: number }

export interface Result {
  width: number;
  height: number;
  /** Boxes after NMS down to MIN_CONF; the UI filters them by the slider. */
  detections: (Detection & { crop?: Crop })[];
  classification: { classId: number; className: string; probabilities: Record<string, number> };
  timings: { preprocess: number; yolo: number; nms: number; classifier: number; total: number };
}

export interface Source { blob?: Blob; url?: string }

export type ToWorker =
  | { type: 'load'; id: number; dataset: Dataset; baseUrl: string; provider: Provider; forced: boolean }
  | { type: 'run'; id: number; source: Source; cropThreshold: number | null };

export type FromWorker =
  | { type: 'progress'; id: number; task: Task; loaded: number; total: number; cached: boolean }
  | { type: 'ready'; id: number; provider: Provider; threads: number; note: string }
  | { type: 'result'; id: number; result: Result }
  | { type: 'error'; id: number; message: string };
