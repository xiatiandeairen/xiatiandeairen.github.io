export const SITE = {
  zh: { name: '夏天的爱人', home: '/' },
  en: { name: 'Theo Xia', home: '/en/' },
};

export const LINKS = {
  mail: 'xiatian_672@163.com',
  github: 'https://github.com/xiatiandeairen',
  x: 'https://x.com/tao56350',
  linkedin: 'https://www.linkedin.com/in/theo-xia/',
  juejin: 'https://juejin.cn/user/1478207347111613',
  source: 'https://github.com/xiatiandeairen/xiatiandeairen.github.io',
};

const PAGES = {
  home: '/',
  film: '/film/',
  quay: '/products/agent-quay/',
  build: '/products/agent-build/',
  verify: '/products/agent-verify/',
  report: '/products/agent-verify/report/',
};
/** Where a page lives in a language. */
export const address = (page, lang = 'zh') => (lang === 'en' ? '/en' : '') + PAGES[page];
/** The same page in both languages, for `translations` on Base. */
export const both = (page) => ({ zh: address(page), en: address(page, 'en') });
