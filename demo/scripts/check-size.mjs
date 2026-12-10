// Fails if any file in dist/ is over 24 MiB. Cloudflare Pages rejects files over 25 MiB.
import { readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';

const LIMIT_MIB = 24;
const dist = join(import.meta.dirname, '../dist');
const files = readdirSync(dist, { recursive: true, withFileTypes: true })
  .filter((entry) => entry.isFile())
  .map((entry) => join(entry.parentPath, entry.name))
  .map((path) => ({ path: relative(dist, path), bytes: statSync(path).size }))
  .sort((a, b) => b.bytes - a.bytes);
if (files.length === 0) throw new Error('dist/ is empty; run npm run build first');

const mib = (bytes) => `${(bytes / 2 ** 20).toFixed(2)} MiB`;
const tooBig = files.filter((f) => f.bytes > LIMIT_MIB * 2 ** 20);
for (const f of tooBig) console.error(`over ${LIMIT_MIB} MiB: dist/${f.path} (${mib(f.bytes)})`);
if (tooBig.length) process.exit(1);
console.log(`${files.length} files in dist/, largest dist/${files[0].path} (${mib(files[0].bytes)}); limit ${LIMIT_MIB} MiB`);
