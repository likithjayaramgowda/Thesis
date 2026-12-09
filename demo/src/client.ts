// Promise interface to the inference worker.
import { MODEL_BASE_URL, type Dataset } from './config';
import type { FromWorker, Provider, Result, Source, ToWorker } from './protocol';

type Progress = Extract<FromWorker, { type: 'progress' }>;
type Ready = Extract<FromWorker, { type: 'ready' }>;
interface Pending { resolve: (m: any) => void; reject: (e: Error) => void; progress?: (p: Progress) => void }

export class Inference {
  private worker!: Worker;
  private pending = new Map<number, Pending>();
  private nextId = 1;

  constructor() { this.start(); }

  private start() {
    this.worker = new Worker(new URL('./worker/worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
      const request = this.pending.get(data.id);
      if (!request) return;
      if (data.type === 'progress') return request.progress?.(data);
      this.pending.delete(data.id);
      if (data.type === 'error') request.reject(new Error(data.message));
      else request.resolve(data);
    };
    this.worker.onerror = (event) => this.stop(`worker failed: ${event.message}`);
  }

  private stop(reason: string) {
    for (const request of this.pending.values()) request.reject(new Error(reason));
    this.pending.clear();
  }

  private send<T>(message: ToWorker, progress?: (p: Progress) => void): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      this.pending.set(message.id, { resolve, reject, progress });
      this.worker.postMessage(message);
    });
  }

  /** A new worker per dataset: ONNX Runtime cannot switch builds or providers inside one. */
  load(dataset: Dataset, progress: (p: Progress) => void, provider: Provider, forced: boolean, modelBase: string = MODEL_BASE_URL): Promise<Ready> {
    this.stop('cancelled');
    this.worker.terminate();
    this.start();
    const baseUrl = new URL(modelBase, location.href).href.replaceAll('%7B', '{').replaceAll('%7D', '}');
    return this.send<Ready>({ type: 'load', id: this.nextId++, dataset, baseUrl, provider, forced }, progress);
  }

  async run(source: Source, cropThreshold: number | null): Promise<Result> {
    const reply = await this.send<{ result: Result }>({ type: 'run', id: this.nextId++, source, cropThreshold });
    return reply.result;
  }
}
