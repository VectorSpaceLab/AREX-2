#!/usr/bin/env node
// Real scoring and session storage; deterministic model/tool events, no network.
import { existsSync, writeFileSync, mkdirSync, unlinkSync } from "node:fs";
import { dirname, join } from "node:path";
import { sdk } from "./sdk.js";
import { createHarness } from "./harness.js";
const interactive = (await import("../pi-interactive-tasks/index.js")).default;

const arg = (name) => process.argv[process.argv.indexOf(name) + 1];
const index = Number(process.env.PI_TREE_JOIN_BRANCH_INDEX);
const cwd = process.cwd();
const manager = sdk.SessionManager.forkFrom(arg("--fork"), cwd, arg("--session-dir"), { id: arg("--session-id") });
const h = createHarness(cwd, { inMemory: () => manager });
for (const tool of sdk.createCodingTools(cwd)) h.tools.set(tool.name, tool);
const service = interactive(h.pi);
await h.emit("session_start");
h.pi.setActiveTools(arg("--tools").split(","));
h.ctx.getSystemPrompt = () => arg("--system-prompt");
manager.appendMessage({ role: "user", timestamp: Date.now(), content: [{ type: "text",
  text: `EARLY_FULL_BRANCH_HISTORY_${index}\n${"Long branch history. ".repeat(900)}\n${process.argv.at(-1)}` }] });
await h.emit("context", { messages: sdk.buildSessionContext(manager.getEntries(), manager.getLeafId()).messages });
const message = { role: "assistant", api: "openai-completions", provider: "tree-test", model: "local-test",
  stopReason: "toolUse", timestamp: Date.now(),
  usage: { input: 4000, output: 50, cacheRead: 0, cacheWrite: 0, totalTokens: 4050,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
  content: [{ type: "text", text: `WINNER_TRACE_OR_LOSER_${index}` },
    { type: "toolCall", id: `grade-${index}`, name: "bash", arguments: { command: `judge_runner "${cwd}/answers/main.cc"` } }] };
manager.appendMessage(message);
process.stdout.write(JSON.stringify({ type: "message_end", message }) + "\n");
// Score-looking output without an observed submission must not count.
process.stdout.write(JSON.stringify({ type: "message_end", message: { role: "toolResult", toolName: "bash",
  toolCallId: "unrelated", content: [{ type: "text", text: "[submit] status=AC score=1 (raw=100/100)" }] } }) + "\n");
if (index < 3 && process.env.PI_TREE_TEST_NO_SCORES !== "1") {
  const waitForSummary = JSON.parse(process.env.PI_TREE_TEST_WAIT_FOR_SUMMARY || "{}")[index];
  while (waitForSummary && !existsSync(join(process.env.PI_TREE_JOIN_RUN_ROOT, `test-summary-request-${waitForSummary}.seen`)))
    await new Promise((done) => setTimeout(done, 20));
  await new Promise((done) => setTimeout(done, index * 120));
  const relativeSource = process.env.PI_TREE_TEST_ALTERNATE_SOURCE === "1" ? "candidates/evaluated.cc" : "answers/main.cc";
  const source = join(cwd, relativeSource);
  mkdirSync(dirname(source), { recursive: true });
  mkdirSync(join(cwd, "tools"), { recursive: true });
  writeFileSync(join(cwd, "tools", "check.sh"), `#!/bin/sh\n# winner helper ${index}\n`, { mode: 0o755 });
  writeFileSync(join(cwd, `branch-${index}-notes.txt`), `notes from branch ${index}\n`);
  // Parent-only files must survive even when a branch removes its own copy.
  try { unlinkSync(join(cwd, "parent-only.txt")); } catch (error) { if (error.code !== "ENOENT") throw error; }
  writeFileSync(source, `evaluated candidate ${index}\n`);
  const input = { command: `judge_runner "${process.env.PI_TREE_JOIN_PARENT_ROOT}/${relativeSource}"` };
  await h.emit("tool_call", { toolName: "bash", input, toolCallId: `grade-${index}` });
  const rawScore = JSON.parse(process.env.PI_TREE_TEST_RAW_SCORES || "{}")[index] ?? (index === 1 ? 40 : 90);
  const content = [{ type: "text", text: `GRADE raw=${rawScore} detail=${index === 1 ? "overflow" : "accepted"}` }];
  await h.emit("tool_result", { toolName: "bash", input, toolCallId: `grade-${index}`, content, isError: false });
  const result = { role: "toolResult", toolName: "bash", toolCallId: `grade-${index}`, content, timestamp: Date.now() };
  manager.appendMessage(result);
  process.stdout.write(JSON.stringify({ type: "message_end", message: result }) + "\n");
  writeFileSync(source, "ungraded later edits\n");
  await h.emit("turn_end", { message });
  if (service.config.value.features.treeJoinFreeExplore && !service.treeChildFinished) {
    const exploration = JSON.parse(process.env.PI_TREE_TEST_EXPLORATION || "{}")[index] ?? {};
    for (const [attempt, score] of (exploration.scores ?? []).entries()) {
      await new Promise((done) => setTimeout(done, 160));
      writeFileSync(source, `explored candidate ${index} attempt ${attempt + 2}\n`);
      const toolCallId = `explore-${index}-${attempt}`;
      const input = { command: `judge_runner "${source}"` };
      const next = { ...message, timestamp: Date.now(), content: [
        { type: "toolCall", id: toolCallId, name: "bash", arguments: input }] };
      manager.appendMessage(next);
      const blocked = await h.emit("tool_call", { toolName: "bash", input, toolCallId });
      if (blocked?.block) throw new Error("Free exploration was stopped after its first score");
      const content = [{ type: "text", text: `GRADE raw=${score} detail=explored` }];
      await h.emit("tool_result", { toolName: "bash", input, toolCallId, content, isError: false });
      manager.appendMessage({ role: "toolResult", toolName: "bash", toolCallId, content, timestamp: Date.now() });
      await h.emit("turn_end", { message: next });
    }
    writeFileSync(source, "ungraded later edits\n");
    if (exploration.keepRunning) {
      setInterval(() => {}, 1000);
      await new Promise(() => {});
    }
    await new Promise((done) => setTimeout(done, exploration.finishDelayMs ?? 0));
    const final = { ...message, stopReason: "stop", timestamp: Date.now(), content: [{ type: "text", text: "Exploration complete." }] };
    manager.appendMessage(final);
    await h.emit("agent_end", { messages: [final] });
    if (h.sent.length) throw new Error("A finished exploration queued an unexpected turn");
    process.exit(0);
  }
  await h.emit("agent_end", { messages: [message] });
  if (h.sent.length) throw new Error("A completed tree child queued another model turn");
  const blocked = await h.emit("tool_call", { toolName: "bash", input: { command: "pwd" }, toolCallId: "after-score" });
  if (!blocked?.terminate) throw new Error("Tree child did not stop after scoring");
  if (process.env.PI_TREE_TEST_REMOVE_SESSION === String(index)) unlinkSync(manager.getSessionFile());
}
setInterval(() => {}, 1000);
