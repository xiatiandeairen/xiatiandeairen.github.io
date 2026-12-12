import { getCollection } from 'astro:content';

/** Published articles, newest first. Drafts only show up in `pnpm dev`. */
export const getPosts = async () =>
  (await getCollection('posts', ({ data }) => import.meta.env.DEV || !data.draft)).sort((a, b) => +b.data.date - +a.data.date);
