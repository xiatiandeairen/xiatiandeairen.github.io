import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mergedPrs } from '../scripts/fetch-prs.mjs';

const pr = (repo, number, over = {}) => ({
  repository_url: `https://api.github.com/repos/${repo}`,
  number,
  title: `PR ${number}`,
  html_url: `https://github.com/${repo}/pull/${number}`,
  pull_request: { merged_at: '2026-11-19T14:36:13Z' },
  ...over,
});
const answer = (items, over = {}) => ({ total_count: items.length, incomplete_results: false, items, ...over });

test('an empty or partial answer is refused, so it cannot replace good data', () => {
  assert.throws(() => mergedPrs(answer([])), /no merged PRs/);
  assert.throws(() => mergedPrs(answer([pr('a/b', 1)], { incomplete_results: true })), /partial/);
  assert.throws(() => mergedPrs(answer([pr('a/b', 1)], { total_count: 2 })), /partial/);
  assert.throws(() => mergedPrs({ message: 'rate limited' }), /no merged PRs/);
});

test('only merged PRs in other people’s repositories count, newest first', () => {
  const older = pr('mozilla/uniffi-rs', 1, { pull_request: { merged_at: '2025-01-01T00:00:00Z' } });
  const closed = pr('mozilla/uniffi-rs', 2, { pull_request: { merged_at: null } });
  const own = pr('xiatiandeairen/agent-build', 3);
  const list = mergedPrs(answer([older, closed, own, pr('callstack/agent-device', 4)]));
  assert.deepEqual(list.map((p) => `${p.repo}#${p.number}`), ['callstack/agent-device#4', 'mozilla/uniffi-rs#1']);
});
