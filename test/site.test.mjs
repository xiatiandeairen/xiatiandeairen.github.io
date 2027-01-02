// Runs against the built site: `pnpm build && pnpm test`.
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';

const DIST = new URL('../dist/', import.meta.url).pathname;
const SITE = 'https://xiatiandeairen.github.io';
const files = readdirSync(DIST, { recursive: true }).filter((f) => statSync(join(DIST, f)).isFile());
const read = (f) => readFileSync(join(DIST, f), 'utf8');

/** The file GitHub Pages serves for a path, or undefined for a 404. */
const served = (path) =>
  [path, join(path, 'index.html')].map((p) => decodeURI(p).replace(/^\//, '')).find((p) => files.includes(p));

test('the nine notes of April 2026 keep their addresses and say how old they are', () => {
  for (const slug of [
    'ai-agent-operating-system', 'sprint-ai-pipeline', 'know-ai-memory', 'diagnose-ai-debugging', 'decay-code-health',
    'skill-design-patterns', 'long-sprint-practice', 'github-workflow-tips', 'github-advanced-tips',
  ]) {
    const page = served(`/notes/${slug}/`);
    assert.ok(page, `/notes/${slug}/ is gone`);
    assert.match(read(page), /写于 2026-04/, `${slug} does not show its date`);
  }
});

test('retired addresses fall through to a 404 page that leads home', () => {
  for (const path of ['/library/', '/search/', '/tags/', '/topics/', '/series/', '/subscribe/'])
    assert.equal(served(path), undefined, `${path} is still published`);
  assert.match(read('404.html'), /<a[^>]+href="\/"/);
});

test('every internal link, image, share card and anchor resolves', () => {
  const broken = [];
  for (const file of files.filter((f) => f.endsWith('.html'))) {
    const html = read(file);
    const from = new URL(file.replace(/index\.html$/, ''), `${SITE}/`);
    for (const [, raw] of html.matchAll(/\s(?:href|src|srcset|content)="((?:https?:|mailto:|\/|#(?!\w{6}"))[^"]*)"/g)) {
      const url = new URL(raw.replaceAll('&amp;', '&'), from);
      if (url.origin !== SITE) continue;
      const target = served(url.pathname);
      const id = decodeURIComponent(url.hash.slice(1));
      if (!target || (id && !read(target).includes(`id="${id}"`))) broken.push(`${file} → ${raw}`);
    }
  }
  assert.deepEqual(broken, []);
});

test('every tool page exists in both languages, points to its twin and has its own share card', () => {
  for (const path of ['', 'film/', 'products/agent-quay/', 'products/agent-build/', 'products/agent-verify/', 'products/agent-verify/report/']) {
    for (const prefix of ['', 'en/']) {
      const html = read(`${prefix}${path}index.html`);
      for (const twin of [`/${path}`, `/en/${path}`]) assert.ok(html.includes(`hreflang="${twin.startsWith('/en/') ? 'en' : 'zh'}" href="${SITE}${twin}"`), `${prefix}${path} does not name ${twin}`);
      const tool = path.match(/agent-\w+/)?.[0];
      if (tool) assert.match(html, new RegExp(`og:image" content="[^"]*/cards/${tool}${prefix ? '-en' : ''}\\.png"`), `${prefix}${path} shares another card`);
    }
  }
});

test('the feed lists every article with a link that works', () => {
  const links = [...read('rss.xml').matchAll(/<item>.*?<link>(.*?)<\/link>/gs)].map((m) => m[1]);
  const articles = files.filter((f) => /^posts\/[^/]+\/index\.html$/.test(f));
  assert.equal(links.length, articles.length);
  for (const link of links) assert.ok(served(new URL(link).pathname), `${link} is a dead link`);
});

test('drafts stay off the site', () => {
  const posts = new URL('../src/content/posts/', import.meta.url).pathname;
  const drafts = readdirSync(posts).filter((f) => /^draft: true$/m.test(readFileSync(join(posts, f), 'utf8')));
  const pages = files.filter((f) => /\.(html|xml)$/.test(f)).map(read).join('');
  for (const id of drafts.map((f) => f.replace(/\.mdx$/, ''))) {
    assert.equal(served(`/posts/${id}/`), undefined, `${id} is published`);
    assert.ok(!pages.includes(`/posts/${id}/`), `${id} is linked`);
  }
});

test('nothing private or left over from development is published', () => {
  const leaks = { 'debug hook': /window\.__/, 'home directory': /\/Users\/\w/, 'device id': /\b[0-9A-F]{8}-[0-9A-F]{16}\b/ };
  for (const file of files.filter((f) => /\.(html|js|css|json|xml|svg|txt)$/.test(f)))
    for (const [what, pattern] of Object.entries(leaks)) assert.doesNotMatch(read(file), pattern, `${what} in ${file}`);
});

test('the pages with the scene fetch its script together with the page', () => {
  for (const page of ['index.html', 'en/index.html', 'film/index.html', 'en/film/index.html']) {
    const preloaded = [...read(page).matchAll(/<link rel="modulepreload" href="([^"]+)"/g)].map(([, path]) => path.slice(1));
    assert.ok(preloaded.some((path) => read(path).includes('transformFeedbackVaryings')), `${page} finds out about the scene one round trip late`);
  }
});

test('search engines and share cards get plain text', () => {
  for (const file of files.filter((f) => f.endsWith('.html')))
    for (const [tag] of read(file).matchAll(/<title>[^<]*|<meta (?:name|property)="[^"]*(?:title|description)"[^>]*>/g))
      assert.doesNotMatch(tag, /[\u200b-\u200d\u2060\ufeff]/, `invisible character in ${file}: ${tag}`);
});
