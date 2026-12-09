// Standalone page: mounts the demo into #app. The same demo mounts into any element with mountDemo().
import './standalone.css';
import { MODEL_BASE_URL } from './config';
import { mountDemo } from './mount';

// Dropping a file outside the drop zone must not navigate away from the page.
for (const type of ['dragover', 'drop']) addEventListener(type, (e) => e.preventDefault());

mountDemo(document.getElementById('app')!, { modelBaseUrl: MODEL_BASE_URL, basePath: import.meta.env.BASE_URL });
export { mountDemo };
