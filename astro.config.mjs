import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { defineConfig } from 'astro/config';
import preloadModules from './scripts/preload-modules.mjs';

export default defineConfig({
  site: 'https://xiatiandeairen.github.io',
  trailingSlash: 'always',
  integrations: [mdx(), sitemap({ filter: (page) => !page.includes('/404') }), preloadModules()],
  markdown: { shikiConfig: { theme: 'github-dark' } },
});
