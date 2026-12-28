// Everything the home page says, in both languages. The English is written, not translated.
// A line is a string, or { boss } when it is not a robot speaking.
import { average, cores, MAX, measured, plain, seconds } from '../lib/builds.js';

const fast = seconds(average(MAX));
const slow = seconds(plain[MAX]);

export const home = {
  zh: {
    title: '夏天的爱人：给 AI agent 造工具',
    description: '我写 iOS 和 Rust，之前在 TikTok，现在给 AI agent 造工具。这一页可以玩：推开方块，派机器人去编译、排队、交付。',
    nav: { tools: '工具', upstream: '上游', writing: '文章', other: 'EN', otherHref: '/en/' },
    intro: '我写 iOS 和 Rust，之前在 TikTok。现在给 AI agent 造工具。',
    canvas: '几万个立体方块组成的像素人物和六个机器人，随滚动变换成编译时间轴、三台手机和一道闸门',
    still: (title) => `像素场景：${title}`,
    hud: { voxels: '个体素', renderer: 'WebGL2，没用图形库', hint: '移动鼠标推开它们，点一下炸开' },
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
    tools: {
      heading: ['别听我说，', '自己试'],
      say: '随便点，坏不了',
      lede: '三个都是开源的 Rust 命令行程序，页面里就能玩。',
      copy: { idle: '复制', done: '已复制', failed: '请手动复制' },
      build: {
        text: '多个 worktree 共用一个热的构建槽，轮流编。大家平均早得多拿到结果，最后一个和原来差不多。',
        note: `${cores} 核 Mac，仓库里的样例工程，每个 worktree 改一行后首次编译，${measured} 实测。大工程还没测。`,
      },
      quay: {
        text: '给 agent 排队，借还模拟器、真机和测试账号。点按钮派几个 agent 过来，看谁先拿到设备。',
        note: '页面里的模拟，借用时间缩短到了几秒。',
        one: '派一个 agent',
        six: '一次派六个',
        devices: ['iPhone 真机', '模拟器 1', '模拟器 2'],
        free: '空闲',
        nobody: '没有人在等',
        waiting: '{n} 个在排队',
        says: { idle: '没活？那我歇会儿', short: '还没好吗？', long: '前面的快点', crowd: '这也太多了吧' },
      },
      verify: {
        text: '把项目规则落成检查。每条都要有结果和证据，再过一次独立审视才能结束。你现在就试试直接结束。',
        states: { pass: '过', skip: '跳过' },
        note: '2026-12-12 对 agent-verify 自己最新提交的一次真实执行，审视由另一个 agent 独立做。',
        start: ['进行中', '四条规则都有结果了，可以结束了吗？', '做完了，放我走吧'],
        refused: ['exit 3', '还没有审视结论，没有结束。先 av review。', '差一点就混过去了'],
        reviewed: ['部分可信', '检查都过了，但没测到这次真正改的 30 个样例。', '……这都被看出来了'],
        ended: ['exit 0', '部分可信｜过 3 跳过 1。审视的话原样写进报告。', '行，回去补测'],
      },
    },
    lab: {
      agents: '同时编译的 agent',
      plain: '原生 xcodebuild，平均拿到结果',
      shared: 'agent-build，平均拿到结果',
      says: ['就我一个，随便编', '你先还是我先？', '排队，别挤', '我第四，不急', '老实说，我比原来还慢了点', '垫底的又是我'],
    },
    upstream: {
      heading: ['依赖的项目坏了，', '就去修它'],
      lede: (prs, repos) => `${prs} 个 PR 合进了 ${repos} 个上游项目。点开看改了什么。`,
      all: (prs) => `全部 ${prs} 个`,
    },
    writing: {
      say: ['真要把这个写出来？', '……行吧，写都写了'],
      note: '写得少，每篇都带能自己动手的实验。',
      archive: '2026 年 4 月的 9 篇旧文，已归档',
    },
    end: {
      heading: ['不开会。', '写信。'],
      who: '夏天的爱人 / Theo Xia，迪拜',
      source: '这一页的源码',
      say: '有事写信，会议邀请一律不收',
      juejin: '掘金',
      archive: '旧文归档',
    },
  },

  en: {
    title: 'Theo Xia: iOS apps and hard iOS fixes',
    description: 'I build iPhone apps and fix hard iOS problems. Ex-TikTok.',
    nav: { tools: 'Tools', upstream: 'Upstream', writing: 'Writing', other: '中文', otherHref: '/' },
    // Only the English page opens with this. A row with a pull request shows its fix; one without starts an email.
    help: {
      heading: ['Stuck on iOS?', 'I can help.'],
      lede: 'I write iOS and Rust. Ex-TikTok, now in Dubai.',
      rows: [
        { what: 'You need an iPhone app', more: 'Tell me what it should do. Plain words are fine.' },
        { what: 'Tests freeze, nobody knows why', more: 'A Swift 6 deadlock. Mozilla merged my fix.', pr: 'mozilla/uniffi-rs/pull/3079' },
        { what: 'A setting is on, but does nothing', more: 'A lost compiler flag. Swift merged my fix.', pr: 'swiftlang/swift-build/pull/2000' },
      ],
      write: 'Write to me',
      fix: 'GitHub',
      say: 'What’s yours?',
    },
    intro: 'I write iOS and Rust. Ex-TikTok. Now I build tools for AI agents.',
    canvas: 'A pixel person and six robots made of thousands of cubes, turning into a build timeline, three phones and a gate as you scroll',
    still: (title) => `Voxel scene: ${title}`,
    hud: { voxels: 'voxels', renderer: 'raw WebGL2', hint: 'Move to push them aside, click to blow them up' },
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
    tools: {
      heading: ['Don’t take my word', 'for it. Try them.'],
      say: 'Click away, you can’t break it',
      lede: 'Three open-source command-line tools in Rust. You can play with them right here.',
      copy: { idle: 'Copy', done: 'Copied', failed: 'Copy by hand' },
      build: {
        text: 'Worktrees share one warm build slot and take turns. On average everyone gets a result much sooner; the last one waits about as long as before.',
        note: `Measured ${measured} on a ${cores}-core Mac with the sample app in the repo: first build after a one-line change in each worktree. Not yet measured on a large project.`,
      },
      quay: {
        text: 'A queue for agents that share simulators, real devices and test accounts. Send a few over and see who gets a device first.',
        note: 'A simulation. Loans are cut to a few seconds.',
        one: 'Send one agent',
        six: 'Send six',
        devices: ['Real iPhone', 'Simulator 1', 'Simulator 2'],
        free: 'free',
        nobody: 'Nobody is waiting',
        waiting: '{n} waiting',
        says: { idle: 'No work? I’ll nap.', short: 'Ready yet?', long: 'Hurry up, front row', crowd: 'OK, this is too many' },
      },
      verify: {
        text: 'Turns project rules into checks. Every rule needs a result and evidence, then an independent review, before the run can end. Go on, try to end it now.',
        states: { pass: 'pass', skip: 'skipped' },
        note: 'A real run from 2026-12-12 on agent-verify’s own latest commit. A second agent did the review.',
        start: ['running', 'All four rules have a result. Can we end it?', 'I’m done. Let me go.'],
        refused: ['exit 3', 'No review yet, so it is not over. Run av review first.', 'So close'],
        reviewed: ['half trusted', 'The checks pass, but none of them touched the 30 samples this commit changed.', '…they noticed'],
        ended: ['exit 0', 'Partly trusted: 3 passed, 1 skipped. The review goes into the report as written.', 'Fine, back to testing'],
      },
    },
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
    writing: {
      say: ['You’re really publishing this?', '…fine, it’s written now'],
      note: 'Few articles, each with something to try. They are in Chinese.',
      archive: 'Nine old notes from April 2026, archived',
    },
    end: {
      heading: ['No meetings.', 'Write to me.'],
      who: 'Theo Xia / 夏天的爱人, Dubai',
      source: 'Source of this page',
      say: 'Mail is fine. Invites bounce.',
      juejin: 'Juejin',
      archive: 'Old notes',
    },
  },
};
