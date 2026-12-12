import rss from '@astrojs/rss';
import { SITE } from '../data/site.js';
import { getPosts } from '../lib/posts.js';

export async function GET({ site }) {
  const posts = await getPosts();
  return rss({
    title: SITE.zh.name,
    description: '给 AI agent 造工具时的实测和取舍。写得少，每篇都带能自己动手的实验。',
    site,
    items: posts.map(({ id, data }) => ({ title: data.title, description: data.summary, pubDate: data.date, link: `/posts/${id}/` })),
  });
}
