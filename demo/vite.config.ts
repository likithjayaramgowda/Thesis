import { createReadStream, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig, loadEnv, type Connect, type Plugin } from 'vite';
import { DATASETS, MODELS } from './src/config.ts';

/** Serves /models/<dataset>/<file> from ../models in dev and preview. Only the six demo files; never part of the build. */
function localModels(): Plugin {
  const files = new Map(DATASETS.flatMap((ds) => [
    [`${ds}/${MODELS[ds].detector.file}`, resolve(import.meta.dirname, '../models/yolo/onnx', MODELS[ds].detector.file)],
    [`${ds}/${MODELS[ds].classifier.file}`, resolve(import.meta.dirname, '../models/cnn/onnx', MODELS[ds].classifier.file)],
  ] as [string, string][]));
  const serve: Connect.NextHandleFunction = (req, res, next) => {
    const path = files.get((req.url ?? '').split('?')[0]!.slice(1));
    if (!path) { res.statusCode = 404; res.end('unknown model'); return; }
    try {
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('Content-Length', statSync(path).size);
    } catch { res.statusCode = 404; res.end('model file missing'); return; }
    createReadStream(path).on('error', next).pipe(res);
  };
  return {
    name: 'local-models',
    configureServer: (server) => { server.middlewares.use('/models', serve); },
    configurePreviewServer: (server) => { server.middlewares.use('/models', serve); },
  };
}

// Cross-origin isolation, needed for multi-threaded WebAssembly. Mirrored in public/_headers.
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};

export default defineConfig(({ mode }) => ({
  // VITE_BASE_PATH (also read from .env files); BASE_PATH is the older name.
  base: loadEnv(mode, import.meta.dirname, 'VITE_').VITE_BASE_PATH || process.env.VITE_BASE_PATH || process.env.BASE_PATH || '/',
  plugins: [localModels()],
  server: { headers },
  preview: { headers },
  worker: { format: 'es' },
  build: { rolldownOptions: { input: ['index.html', 'failures.html', 'how.html'].map((f) => resolve(import.meta.dirname, f)) } },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
}));
