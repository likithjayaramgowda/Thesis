// Download with progress, SHA-256 check and the Cache API.
import type { ModelFile } from '../config';

const CACHE = 'models-v1';

async function sha256(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

export async function fetchModel(
  url: string, expected: ModelFile, onProgress: (loaded: number, cached: boolean) => void,
): Promise<Uint8Array<ArrayBuffer>> {
  // The hash is part of the key, so a changed model is downloaded again.
  const key = new URL(url, self.location.href);
  key.searchParams.set('sha256', expected.sha256);
  const cache = await globalThis.caches?.open(CACHE).catch(() => undefined);
  const hit = await cache?.match(key.href);
  if (hit) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    onProgress(bytes.length, true);
    return bytes;
  }

  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`${url}: HTTP ${response.status}`);
  const bytes = new Uint8Array(expected.bytes);
  const reader = response.body.getReader();
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > bytes.length) throw new Error(`${url}: larger than the expected ${bytes.length} bytes`);
    bytes.set(value, loaded);
    loaded += value.length;
    onProgress(loaded, false);
  }
  if (loaded !== bytes.length || (await sha256(bytes)) !== expected.sha256) {
    throw new Error(`${url}: not the expected model file (size or SHA-256 differs)`);
  }
  // A full or unavailable cache must not stop the demo.
  await cache?.put(key.href, new Response(bytes)).catch(() => {});
  return bytes;
}
