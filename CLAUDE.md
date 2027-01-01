# xiatiandeairen.github.io

首页、三个工具页、短片和少量文章（中文在 `/`，英文在 `/en/` 下同样的路径）。结构和运行方式见 [README.zh-CN.md](README.zh-CN.md)。

## 完成标准

`pnpm build && pnpm test` 通过；改了 `src/story/`、首页或 `src/products/` 的样式，另在浏览器里看过桌面和手机宽度、深色和浅色。

## 内容

- 文章少而精，只写开源项目，每篇有一手证据和一个能动手的组件。放 `src/content/posts/<地址>.mdx`，只写中文。
- 文章没定稿时写 `draft: true`：只在 `pnpm dev` 里能看到。首页现在没有文章入口，发布第一篇前先加上。
- `src/content/notes/` 是 2026 年 4 月的旧文，原样保留，地址不变。
- 首页文案都在 `src/copy/home.js`，中英两份各自写，不逐句翻译。语气是机器人的短对白，干、自嘲，每屏一两句。
- 加一个工具：在 `src/data/tools.js` 的 `more` 加一行，各页的“全部几个”跟着变。
- 工具页的文案写在各自的组件里，`t('中文', 'English')` 两句并排；页面地址只写在 `src/data/site.js`。
- 工具页上的数字都来自真实运行，测法写在同一页的点开处；换数字时两处一起换。
- 编译耗时只改 `src/data/builds.json`；上游 PR 列表由 `pnpm prs` 生成，不手改。没测过的数字不写。

## 硬约束

- 没有 JS 或 WebGL2、开了减弱动态效果时，首页仍能读完。无检查，改 `src/story/`、`Story.astro`、`Home.astro` 时手动验。
- 改了五幕的画面，要重截 `src/assets/stills/`、`public/scene/` 的静态图和 `public/cards/home*.png`；改了工具页第一屏，要重截 `public/cards/agent-*.png`。
- 不加搜索、标签、评论、订阅页，不引图形库和动画库。

## 坑

- `src/products/page.css` 是四个工具页共用的，短类名会互相影响：改完四页都看一遍。手机样式在最后引入的 `phone.css`。
- `public/products/agent-verify/report/original/` 是 `av` 生成的原件，不改；英文报告逐句查 `report-en.json`，缺一句构建就失败。
- 着色器里自己比较深度，不用 `sampler2DShadow`：iOS 模拟器的 Safari 上它让整片地面变成阴影。
- 公开仓库 60 天没有活动，GitHub 会停掉每周的定时构建，要在 Actions 页面手动启用。网站不受影响。
