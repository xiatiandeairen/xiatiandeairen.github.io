import rss from '@astrojs/rss';
import { getCollection } from 'astro:content';
import { SITE } from '../data/site.js';

export async function GET({ site }) {
  const posts = await getCollection('posts');
  return rss({
    title: SITE.zh.name,
    description: '给 AI agent 造工具时的实测和取舍。写得少，每篇都带能自己动手的实验。',
    site,
    items: posts
      .sort((a, b) => +b.data.date - +a.data.date)
      .map(({ id, data }) => ({ title: data.title, description: data.summary, pubDate: data.date, link: `/posts/${id}/` })),
  });
}
