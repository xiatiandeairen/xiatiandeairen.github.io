# xiatiandeairen.github.io

[中文](./README.zh-CN.md)

Source of [xiatiandeairen.github.io](https://xiatiandeairen.github.io/): a one-page portfolio whose opening is a short
film made of voxels, and a small shelf of articles you can play with.

## The film

About 110,000 cubes on a desktop, 30,000 on a phone, in plain WebGL2. No graphics or animation library.

| File | What it does |
| --- | --- |
| [`src/story/stage.js`](src/story/stage.js) | The five scenes: models, cameras, who speaks when |
| [`src/story/voxels.js`](src/story/voxels.js) | Turns pixel art, boxes and words (in the page's own font) into voxels |
| [`src/story/shaders.js`](src/story/shaders.js) | Physics and light. Every voxel is a damped spring that lives on the GPU (transform feedback) |
| [`src/story/engine.js`](src/story/engine.js) | Buffers, programs, shadow pass |
| [`src/story/index.js`](src/story/index.js) | Scroll position → scene and progress, camera, speech bubbles, pointer |

The HTML is complete without it: five captioned stills. They stay when JavaScript, WebGL2 or the script file is missing,
when the reader prefers reduced motion, and when the graphics context is lost.

The build-time numbers are measurements. They live once, in [`src/data/builds.json`](src/data/builds.json), and feed the
film, the slider and the article.

## Run it

```sh
pnpm install
pnpm dev
pnpm build && pnpm test   # the tests read dist/
pnpm prs                  # refresh the list of merged upstream PRs
```

Code is under the [GPL-3.0](LICENSE). Articles and notes are © the author.
