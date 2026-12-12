import { glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { defineCollection } from 'astro:content';

export const collections = {
  // Articles: few, each with something the reader can try.
  posts: defineCollection({
    loader: glob({ pattern: '*.mdx', base: './src/content/posts' }),
    schema: z.object({
      title: z.string(),
      summary: z.string(),
      date: z.coerce.date(),
      /** Image for link previews, 1200×630, in public/cards/. */
      card: z.string().default('/cards/home.png'),
      /** Left out of the published site: no page, no feed entry, nothing on the home page. */
      draft: z.boolean().default(false),
    }),
  }),
  // Retired notes, kept at their old addresses. The file name is the address.
  notes: defineCollection({
    loader: glob({ pattern: '*.md', base: './src/content/notes' }),
    schema: z.object({
      title: z.string(),
      date: z.coerce.date(),
      /** What became of the project the note describes. */
      fate: z.string().optional(),
    }),
  }),
};
