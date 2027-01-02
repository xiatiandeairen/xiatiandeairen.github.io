// Every public tool, in the order the home page shows them. To add one, add a line to `more`: the counts on every page follow.
import { LINKS } from './site.js';

/** Tools with a page of their own. `robot` is where its robot stands in the opening scene. */
export const main = [
  { id: 'quay', name: 'agent-quay', robot: -58 },
  { id: 'build', name: 'agent-build', robot: -36 },
  { id: 'verify', name: 'agent-verify', robot: 13 },
];

/** The rest, which link to GitHub. */
export const more = [
  { name: 'agent-yield', zh: 'agent 要用鼠标先问你，你一碰就停', en: 'Agents ask before taking your mouse. Touch it and they stop.' },
  { name: 'agent-deputy', zh: '大改动先等你批准，做完如实说', en: 'Checks the plan with you, then reports what really got done.' },
  { name: 'agent-sign', zh: '每次改动一份记录，动手前批、做完对', en: 'One record per change: approved before, checked after.' },
  { name: 'agent-context', zh: '维护 agent 动手前要读的文档', en: 'Keeps project docs current, so agents decide from facts.' },
  { name: 'agent-operate', zh: '网页、iPhone、Mac 上的操作一次做完', en: 'Finishes a whole UI task on the web, an iPhone or a Mac.' },
  { name: 'ui-spec', zh: '你说哪里难受，它画几种让你挑', en: 'Say what feels wrong. It draws options for you to pick.' },
  { name: 'agent-craft', zh: '从 agent 做砸的那次会话出发，改 skill', en: 'Repairs a skill, using the session where it failed.' },
  { name: 'pass-the-ball', zh: '在共享文档里和同事派事，轮到谁提醒谁', en: 'Assigns tasks to colleagues in a shared doc and reminds them.' },
];

export const TOTAL = main.length + more.length;
export const gh = (name) => `${LINKS.github}/${name}`;
