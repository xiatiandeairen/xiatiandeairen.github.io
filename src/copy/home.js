// Everything the home page says, in both languages. The English is written, not translated.
// A line is a string, or { boss } when it is not a robot speaking.
import { average, MAX, plain, seconds } from '../lib/builds.js';

const fast = seconds(average(MAX));
const slow = seconds(plain[MAX]);

export const home = {
  zh: {
    title: '夏天的爱人：在一台 Mac 上同时跑多个 AI agent 的开源工具',
    line: '几个 AI agent 挤在一台 Mac 上会打⁠架。每遇到一种，我就做一个工具。',
    nav: { more: (n) => `另外 ${n} 个工具`, upstream: '修过的项目', other: 'EN' },
    tools: {
      quay: { yell: '机器又没轮到我！', text: '编译排队，设备有借有还' },
      build: { yell: '又要从头编？', text: '换 worktree，接着上次编' },
      verify: { yell: '做完了！真的！', text: '拿得出证据，才算做完' },
    },
    more: { link: (n) => `还有 ${n} 个，各管一件 ↓`, heading: '另外几个，各管一件' },
    film: { link: '看短片', title: '短片', description: '短片：一个人、六个 agent 和一台 Mac。', back: '← 回首页', after: '戏里的麻烦，各有一个工具' },
    intro: '我写 iOS 和 Rust，之前在 TikTok。现在给 AI agent 造工具。',
    canvas: '几万个立体方块组成的像素人物和六个机器人，随滚动变换成编译时间轴、三台手机和一道闸门',
    still: (title) => `像素场景：${title}`,
    hud: { voxels: '个体素', renderer: 'WebGL2，没用图形库', cue: '往下滚，开演 ↓', hint: '移动鼠标推开它们，点一下炸开' },
    yells: ['喂！', '别点我', '我在编译！', '又来？', '轻点', '谁干的'],
    scenes: [
      {
        title: ['1 human.', '6 agents.', '0 meetings.'],
        lines: ['早。今天干什么？', '先说好，不开会吧？', { boss: '不开。干活。' }],
        subtitles: [{ from: 0, text: '一个人，六个 AI agent，一台 Mac。' }],
      },
      {
        title: ['谁先编完？'],
        lines: ['我先！', '好了，走了', '快点啊', '怎么还没轮到我', '灰的是原生，全在等', '终于。我没变快，可他们早走了'],
        subtitles: [
          { from: 0, text: '六个 agent 改完代码，同时要编译。' },
          { from: 0.28, text: 'agent-build 让它们轮流用同一个热的构建槽。' },
          { from: 0.66, text: `平均 ${fast} 秒拿到结果，原来是 ${slow} 秒。` },
        ],
      },
      {
        title: ['别抢。'],
        lines: ['真机归我了', '我用这台', '那我这台', '内存满了？行，我等', '我排他后面', '我也不急…'],
        subtitles: [
          { from: 0, text: '三台设备，六个 agent。' },
          { from: 0.42, text: 'agent-quay 管借管还，机器吃紧就让后来的等等。' },
        ],
      },
      {
        title: ['真的？'],
        lines: ['做完了！开门！', { boss: '证据呢？' }, '……谁来看一眼', { boss: '看过了，过吧' }, '走走走'],
        subtitles: [
          { from: 0, text: 'agent 最爱说的一句话，就是“做完了”。' },
          { from: 0.4, text: 'agent-verify 要看到证据，还要独立审视过，才放行。' },
        ],
      },
      {
        title: ['发布！'],
        lines: ['下班！', '明天见'],
        subtitles: [{ from: 0, text: '这一页也是 agent 写的，我只负责挑毛病。' }],
      },
    ],
    lab: {
      agents: '同时编译的 agent',
      plain: '原生 xcodebuild，平均拿到结果',
      shared: 'agent-build，平均拿到结果',
      says: ['就我一个，随便编', '你先还是我先？', '排队，别挤', '我第四，不急', '老实说，我比原来还慢了点', '垫底的又是我'],
    },
    upstream: {
      heading: ['依赖的项目坏了，', '就去修它'],
      lede: (prs, repos) => `${prs} 个 PR 合进了 ${repos} 个上游项目。先看三个，点开看改了什么。`,
      all: (prs) => `全部 ${prs} 个`,
    },
    end: {
      heading: ['不开会。', '写信。'],
      hire: '要做 iPhone App，或者 iOS 上有难题，也写到这里。',
      who: '夏天的爱人 / Theo Xia，迪拜',
      source: '这一页的源码',
      say: '有事写信，会议邀请一律不收',
      juejin: '掘金',
      archive: '旧文归档',
    },
  },

  en: {
    title: 'Theo Xia: tools for running several AI agents on one Mac',
    line: 'AI agents sharing one Mac get in each other’s way. Each time they do, I build a tool.',
    nav: { more: (n) => `${n} more tools`, upstream: 'Upstream', help: 'iOS help', other: '中文' },
    tools: {
      quay: { yell: 'Is it my turn yet?', text: 'Builds queue up. Devices get returned.' },
      build: { yell: 'From scratch? Again?', text: 'New worktree, no rebuild from scratch.' },
      verify: { yell: 'Done! Really!', text: 'Agents prove it works before they say done.' },
    },
    more: { link: (n) => `${n} more, one job each ↓`, heading: 'The rest, one job each' },
    film: { link: 'Watch the film', title: 'Film', description: 'A short film: one human, six agents, one Mac.', back: '← Back', after: 'Each of those fights got a tool' },
    // Only the English page opens with this. A row with a pull request shows its fix; one without starts an email.
    help: {
      heading: ['Stuck on iOS?', 'I can help.'],
      lede: 'I write iOS and Rust. Ex-TikTok, now in Dubai.',
      rows: [
        { what: 'You need an iPhone app', more: 'Tell me what it should do. Plain words are fine.' },
        { what: 'Tests freeze, nobody knows why', more: 'A Swift 6 deadlock. Mozilla merged my fix.', pr: 'mozilla/uniffi-rs/pull/3079' },
        { what: 'A setting is on, but does nothing', more: 'A compiler flag, silently dropped. Swift merged my fix.', pr: 'swiftlang/swift-build/pull/2000' },
      ],
      write: 'Write to me',
      fix: 'The fix',
      say: 'What are you stuck on?',
    },
    intro: 'I write iOS and Rust. Ex-TikTok. Now I build tools for AI agents.',
    canvas: 'A pixel person and six robots made of thousands of cubes, turning into a build timeline, three phones and a gate as you scroll',
    still: (title) => `Voxel scene: ${title}`,
    hud: { voxels: 'voxels', renderer: 'raw WebGL2', cue: 'Scroll to play ↓', hint: 'Move to push them aside, click to blow them up' },
    yells: ['Hey!', 'Hands off', 'I’m compiling!', 'Again?', 'Easy!', 'Who did that?'],
    scenes: [
      {
        title: ['1 human.', '6 agents.', '0 meetings.'],
        lines: ['Morning. What’s on today?', 'No meetings, right?', { boss: 'None. Get to work.' }],
        subtitles: [{ from: 0, text: 'One person, six AI agents, one Mac.' }],
      },
      {
        title: ['Who’s first?'],
        lines: ['Me first!', 'Done. Bye.', 'Hurry up…', 'Is it my turn yet?', 'Gray is plain. All waiting.', 'Finally. I’m no faster, but they left ages ago.'],
        subtitles: [
          { from: 0, text: 'Six agents finish coding, and all of them want to build. Now.' },
          { from: 0.28, text: 'agent-build has them take turns in one warm build slot.' },
          { from: 0.66, text: `They get their result after ${fast} seconds on average. It used to be ${slow}.` },
        ],
      },
      {
        title: ['One each.'],
        lines: ['The iPhone’s mine', 'I’ll take this one', 'Then this one’s mine', 'Out of memory? Fine, I’ll wait.', 'I’m after them', 'No rush. Really.'],
        subtitles: [
          { from: 0, text: 'Three devices, six agents.' },
          { from: 0.42, text: 'agent-quay lends them out and takes them back. When the Mac runs short, latecomers wait.' },
        ],
      },
      {
        title: ['Really?'],
        lines: ['Done! Open up!', { boss: 'Proof?' }, '…anyone want to check?', { boss: 'Checked. Go.' }, 'Go go go'],
        subtitles: [
          { from: 0, text: 'An agent’s favorite word is “done”.' },
          { from: 0.4, text: 'agent-verify wants evidence and an independent review before it opens the door.' },
        ],
      },
      {
        title: ['Ship it!'],
        lines: ['Clocking out!', 'See you tomorrow'],
        subtitles: [{ from: 0, text: 'An agent wrote this page too. I just complain.' }],
      },
    ],
    lab: {
      agents: 'Agents building at once',
      plain: 'plain xcodebuild, average wait',
      shared: 'agent-build, average wait',
      says: ['Just me. Easy.', 'You first, or me?', 'One line, no pushing', 'Fourth. No rush.', 'Honestly, I’m a bit slower than before', 'Last again'],
    },
    upstream: {
      heading: ['When a dependency', 'breaks, I fix it'],
      lede: (prs, repos) => `${prs} pull requests merged into ${repos} upstream projects. Pick one to see the change.`,
      all: (prs) => `All ${prs}`,
    },
    end: {
      heading: ['No meetings.', 'Write to me.'],
      who: 'Theo Xia / 夏天的爱人, Dubai',
      source: 'Source of this page',
      say: 'Email me. Please skip the meeting invites.',
      juejin: 'Juejin',
      archive: 'Old notes',
    },
  },
};
