# xiatiandeairen.github.io

[English](./README.md)

[xiatiandeairen.github.io](https://xiatiandeairen.github.io/) 的源码：一页作品站，开场是一段用体素搭成的短片，另有少量能动手玩的文章。

## 短片

桌面约 11 万个方块，手机约 3 万个，直接用 WebGL2 写，没用图形库和动画库。

| 文件 | 负责什么 |
| --- | --- |
| [`src/story/stage.js`](src/story/stage.js) | 五幕的内容：模型、机位、谁在什么时候说话 |
| [`src/story/voxels.js`](src/story/voxels.js) | 把像素画、方块和文字（用页面自己的字体）变成体素 |
| [`src/story/shaders.js`](src/story/shaders.js) | 物理和光照。每个体素是一根带阻尼的弹簧，全程在 GPU 上算（transform feedback） |
| [`src/story/engine.js`](src/story/engine.js) | 缓冲区、着色器程序、阴影 |
| [`src/story/index.js`](src/story/index.js) | 滚动位置变成第几幕、演到哪；镜头、对白、鼠标 |

没有短片时，HTML 本身就是完整的：五张带对白的静态图。没有 JavaScript 或 WebGL2、脚本没下载到、系统开了“减弱动态效果”、显卡中途出错，都会停在这一版。

编译耗时是实测数据，只存一份：[`src/data/builds.json`](src/data/builds.json)，短片、滑块和文章共用。

## 运行

```sh
pnpm install
pnpm dev
pnpm build && pnpm test   # 测试检查的是 dist/
pnpm prs                  # 更新已合并的上游 PR
```

代码用 [GPL-3.0](LICENSE) 授权；文章和笔记版权归作者。
