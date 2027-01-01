// A page's script names the modules it needs only once it has arrived, so each level of imports costs a phone another round trip.
// After the build, every page lists all of them in its head and the browser fetches them together.
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const IMPORT = /(?:\bfrom|\bimport)\s*\(?\s*["'`]([^"'`]+\.js)["'`]/g; // both import … from and import()
const named = (code, base) => [...code.matchAll(IMPORT)].map(([, path]) => new URL(path, base).pathname);

export default function preloadModules() {
  return {
    name: 'preload-modules',
    hooks: {
      'astro:build:done': async ({ dir }) => {
        const read = (path) => readFile(new URL(`.${path}`, dir), 'utf8');
        const site = 'https://site.invalid';
        const pages = (await readdir(fileURLToPath(dir), { recursive: true })).filter((file) => file.endsWith('.html'));
        for (const page of pages) {
          const html = await read(`/${page}`);
          const entries = [...html.matchAll(/<script type="module"(?: src="([^"]+)")?>(.*?)<\/script>/gs)];
          const found = new Set();
          const queue = entries.flatMap(([, src, code]) => (src ? [src] : named(code, site)));
          for (const path of queue) {
            if (found.has(path)) continue;
            found.add(path);
            queue.push(...named(await read(path), site + path));
          }
          const sources = new Set(entries.map(([, src]) => src));
          const links = [...found].filter((path) => !sources.has(path)).map((path) => `<link rel="modulepreload" href="${path}">`);
          if (links.length) await writeFile(new URL(page, dir), html.replace('</head>', () => `${links.join('')}</head>`));
        }
      },
    },
  };
}
