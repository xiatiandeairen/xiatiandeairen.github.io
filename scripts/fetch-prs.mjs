// Refreshes src/data/prs.json before a build. Any doubt about the answer is an error: the build stops and the
// published site, which still has the previous list, stays up.
import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const ME = 'xiatiandeairen';
const QUERY = `author:${ME} is:pr is:merged is:public -user:${ME}`;

export function mergedPrs(answer) {
  if (!answer.items?.length) throw new Error(`GitHub returned no merged PRs: ${answer.message ?? 'empty list'}`);
  if (answer.incomplete_results || answer.total_count > answer.items.length)
    throw new Error(`GitHub returned a partial list: ${answer.items.length} of ${answer.total_count}`);
  return answer.items
    .map((pr) => ({
      repo: pr.repository_url.replace('https://api.github.com/repos/', ''),
      number: pr.number,
      title: pr.title,
      url: pr.html_url,
      mergedAt: pr.pull_request?.merged_at,
    }))
    .filter((pr) => pr.mergedAt && !pr.repo.startsWith(`${ME}/`))
    .sort((a, b) => b.mergedAt.localeCompare(a.mergedAt));
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { GITHUB_TOKEN } = process.env;
  const response = await fetch(`https://api.github.com/search/issues?per_page=100&q=${encodeURIComponent(QUERY)}`, {
    headers: GITHUB_TOKEN ? { authorization: `Bearer ${GITHUB_TOKEN}` } : {},
  });
  const prs = mergedPrs(await response.json());
  writeFileSync(new URL('../src/data/prs.json', import.meta.url), `${JSON.stringify(prs, null, 2)}\n`);
  console.log(`${prs.length} merged PRs in ${new Set(prs.map((pr) => pr.repo)).size} projects`);
}
