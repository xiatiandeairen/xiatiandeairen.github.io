import data from '../data/builds.json';

/** Seconds until each agent had its build, by number of agents building at once. The only copy of these numbers. */
export const { plain, shared, cores, measured } = data;

export const MAX = 6;
export const LONGEST = Math.max(plain[MAX], ...shared[MAX]);
export const average = (n) => shared[n].reduce((sum, s) => sum + s, 0) / n;
export const seconds = (s) => s.toFixed(1);

/** Bars as percentages of the longest build. Plain builds run together; shared ones start when the last one ends. */
export const plainBars = (n) => Array.from({ length: n }, () => ({ start: 0, width: (plain[n] / LONGEST) * 100 }));
export const sharedBars = (n) =>
  shared[n].map((end, i) => {
    const start = i ? shared[n][i - 1] : 0;
    return { start: (start / LONGEST) * 100, width: ((end - start) / LONGEST) * 100 };
  });
