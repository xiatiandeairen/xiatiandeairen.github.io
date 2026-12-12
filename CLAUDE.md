# xiatiandeairen.github.io

一页作品站（中文在 `/`，英文在 `/en/`）加少量文章。结构和运行方式见 [README.zh-CN.md](README.zh-CN.md)。

## 完成标准

`pnpm build && pnpm test` 通过；改了 `src/story/` 或首页样式，另在浏览器里看过桌面和手机宽度、深色和浅色。

## 内容

- 文章少而精，只写开源项目，每篇有一手证据和一个能动手的组件。放 `src/content/posts/<地址>.mdx`，只写中文。
- 文章没定稿时写 `draft: true`：只在 `pnpm dev` 里能看到。一篇都没发布时，首页的文章一屏和导航入口自动不显示。
- `src/content/notes/` 是 2026 年 4 月的旧文，原样保留，地址不变。
- 首页文案都在 `src/copy/home.js`，中英两份各自写，不逐句翻译。语气是机器人的短对白，干、自嘲，每屏一两句。
- 编译耗时只改 `src/data/builds.json`；上游 PR 列表由 `pnpm prs` 生成，不手改。没测过的数字不写。

## 硬约束

- 没有 JS 或 WebGL2、开了减弱动态效果时，首页仍能读完。无检查，改 `src/story/`、`Story.astro` 时手动验。
- 改了五幕的画面，要重截 `src/assets/stills/` 的静态图和 `public/cards/` 的分享图。
- 不加搜索、标签、评论、订阅页，不引图形库和动画库。

## 坑

- 着色器里自己比较深度，不用 `sampler2DShadow`：iOS 模拟器的 Safari 上它让整片地面变成阴影。
- 公开仓库 60 天没有活动，GitHub 会停掉每周的定时构建，要在 Actions 页面手动启用。网站不受影响。
