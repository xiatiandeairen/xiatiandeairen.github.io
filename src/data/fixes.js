// Merged upstream changes worth showing, with an excerpt of the real diff. The full list comes from prs.json.
export const FIXES = [
  {
    repo: 'mozilla/uniffi-rs',
    number: 3079,
    file: 'fixtures/futures/tests/bindings/test_futures.swift',
    diff: `-counter.wait()
+// Wait without blocking the main thread. In Swift 6 language mode, top-level code runs on the
+// main actor and the tasks above inherit it, so a blocking \`counter.wait()\` would deadlock.
+await withCheckedContinuation { continuation in
+    counter.notify(queue: .global()) { @Sendable in continuation.resume() }
+}`,
    zh: {
      say: '自己等自己，等到天荒地老',
      why: 'Swift 6 里，顶层代码跑在主 actor 上，前面创建的任务也继承了它。这里一阻塞，任务就永远等不到执行，测试自己把自己锁死。改成不占着主线程等。',
    },
    en: {
      say: 'Waiting for myself. Forever.',
      why: 'In Swift 6, top-level code runs on the main actor, and the tasks it starts inherit that. Blocking here means those tasks never get to run, so the test locks itself up. Now it waits without holding the main thread.',
    },
  },
  {
    repo: 'swiftlang/swift-build',
    number: 2000,
    file: 'Sources/SWBCore/SpecImplementations/Tools/DocumentationCompiler.swift',
    diff: `+// Check if SPI symbols should be included
+if cbc.scope.evaluate(BuiltinMacros.DOCC_EXTRACT_SPI_DOCUMENTATION) {
+    additionalFlags.append("-include-spi-symbols")
+}`,
    zh: {
      say: '开关开了，灯没亮',
      why: '打开了“提取 SPI 文档”的开关，参数却没有传给 swiftc，开关等于没开。补上这一段，再补一条测试。',
    },
    en: {
      say: 'Switch on. Lights off.',
      why: 'You could turn on “extract SPI documentation”, but the flag never reached swiftc, so nothing happened. This passes it on and adds a test.',
    },
  },
  {
    repo: 'callstack/agent-device',
    number: 4698,
    file: 'packages/daemon/src/core/ref-frame.ts',
    diff: `+export function admitRefRead(session: SessionState, refBody: string): RefFrameAdmission {
+  const scope = refFrameScope(session);
+  if (scope !== 'all' && !scope.has(refBody)) return { admitted: false, reason: 'ref_not_issued' };
+  return { admitted: true };
+}`,
    zh: {
      say: '拿错号这种事，我干过',
      why: '局部快照只认得它自己发出去的元素编号。拿别的编号来读，会悄悄读到另一个元素，agent 还以为读对了。所以直接拒绝。',
    },
    en: {
      say: 'Wrong ticket number. Been there.',
      why: 'A partial snapshot only knows the element numbers it handed out. Ask with any other number and you would quietly read a different element, and the agent would believe it. So the read is refused.',
    },
  },
];
