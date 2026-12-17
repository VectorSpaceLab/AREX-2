import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { registerHooks } from "node:module";
import { sdk } from "../test-support/sdk.js";
import { createHarness } from "../test-support/harness.js";
import { registerEvaluator } from "./evaluators.js";
import { submissionConfig } from "../test-support/submission-fixture.js";
import { mergeConfig } from "../pi-small-model-helper/config.js";

// Only branch-summary completions are stubbed. The SDK session tree and schema
// validation are real; tests never contact a model service.
const summaryStubURL = `data:text/javascript,${encodeURIComponent(`
  let handler;
  export function setSummaryHandler(next) { handler = next; }
  export async function complete(...args) {
    if (handler) return handler(...args);
    return { role: "assistant", stopReason: "stop", content: [{type:"text",text:"Failed approach summary: the previous candidate overflowed on large inputs."}], usage: {input:1,output:1,totalTokens:2} };
  }
`)}`;
registerHooks({ resolve(specifier, context, nextResolve) {
  if (specifier === "@earendil-works/pi-ai/compat" && context.parentURL?.includes("pi-interactive-tasks/core.js")) {
    return { shortCircuit: true, url: summaryStubURL };
  }
  return nextResolve(specifier, context);
} });
const interactive = sdk ? (await import("./index.js")).default : undefined;
const helper = sdk ? (await import("../pi-small-model-helper/index.js")).default : undefined;
const { setSummaryHandler } = await import(summaryStubURL);
const integration = (name, fn) => test(name, { skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT to a Pi checkout" }, fn);

function setup(t, { helperConfig, interactiveConfig, settings, factory = interactive, flags, treeChild = false } = {}) {
  const cwd = mkdtempSync(join(tmpdir(), "pi-extension-integration-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  mkdirSync(join(cwd, ".pi"));
  if (helperConfig) writeFileSync(join(cwd, ".pi", "small-model-helper.json"), JSON.stringify(helperConfig));
  writeFileSync(join(cwd, ".pi", "interactive-tasks.json"), JSON.stringify(mergeConfig(submissionConfig, interactiveConfig ?? {})));
  if (settings) writeFileSync(join(cwd, ".pi", "settings.json"), JSON.stringify(settings));
  const harness = createHarness(cwd, sdk.SessionManager, flags);
  if (treeChild) {
    const runRoot = join(cwd, "tree-run");
    mkdirSync(runRoot);
    for (const [key, value] of Object.entries({ PI_TREE_JOIN_CHILD: "1", PI_TREE_JOIN_BRANCH_ROOT: cwd,
      PI_TREE_JOIN_PARENT_ROOT: join(cwd, "parent"), PI_TREE_JOIN_RUN_ROOT: runRoot, PI_TREE_JOIN_BRANCH_INDEX: "1" })) {
      const previous = process.env[key];
      process.env[key] = value;
      t.after(() => { if (previous === undefined) delete process.env[key]; else process.env[key] = previous; });
    }
  }
  const service = factory(harness.pi);
  return { ...harness, service };
}
const assistant = (stopReason = "stop", content = [{ type: "text", text: "finished" }]) => ({ role: "assistant", stopReason, content, timestamp: Date.now() });

const treeDetection = { invocationMode: "text", invocationRegex: 'judge (?<path>\\S+)', feedbackRegex: 'points=(?<rawScore>\\d+(?:\\.\\d+)?)' };
async function scoreTreeCandidate(h, ordinal, score, beforeTurnEnd) {
  const path = join(h.ctx.cwd, "solution.cpp");
  writeFileSync(path, `candidate ${ordinal}`);
  const input = { command: `judge ${path}` }, toolCallId = `grade-${ordinal}`;
  await h.emit("turn_start", { turnIndex: ordinal });
  const message = assistant("toolUse", [{ type: "toolCall", id: toolCallId, name: "bash", arguments: input }]);
  h.ctx.sessionManager.appendMessage(message);
  assert.equal((await h.emit("tool_call", { toolName: "bash", toolCallId, input }))?.block, undefined);
  const content = [{ type: "text", text: `points=${score}` }];
  await h.emit("tool_result", { toolName: "bash", toolCallId, input, content, isError: false });
  h.ctx.sessionManager.appendMessage({ role: "toolResult", toolCallId, toolName: "bash", content, timestamp: Date.now() });
  await beforeTurnEnd?.();
  await h.emit("turn_end", { message });
}

integration("first-submission children block same-turn tools and all restarts despite policy flag overrides", async (t) => {
  const h = setup(t, { treeChild: true,
    interactiveConfig: { features: { treeJoinFreeExplore: false }, detection: treeDetection },
    flags: { "submit-low-score-max-restarts": "3", "submit-plateau-max-rewinds": "8" } });
  await h.emit("session_start");
  const config = h.entries("harbor-submit-score-plateau-configuration")[0].data;
  assert.equal(config.lowScoreMaxRestarts, 0);
  assert.equal(config.plateauMaxRewinds, 0);
  await scoreTreeCandidate(h, 1, 42.764, async () => {
    const blocked = await h.emit("tool_call", { toolName: "bash", toolCallId: "late", input: { command: "pwd" } });
    assert.equal(blocked.terminate, true);
  });
  await h.emit("agent_end", { messages: [assistant()] });
  await h.emit("session_compact", { reason: "threshold", compactionEntry: { id: "compact" } });
  assert.equal(h.service.treeChildFinished, true);
  assert.equal(h.sent.length, 0);
  const record = JSON.parse(readFileSync(join(h.ctx.cwd, "tree-run", "branch-1-result.json"), "utf8"));
  assert.equal(record.rawScore, 42.764);
  assert.equal(record.code, "candidate 1");
  assert.equal(h.entries("harbor-submit-score-plateau-low-score-restart").length, 0);
  assert.equal(h.entries("harbor-submit-score-plateau-rewind").length, 0);
});

integration("free exploration children run low-score restarts and retain best submissions across restarts", async (t) => {
  const h = setup(t, { treeChild: true,
    interactiveConfig: { detection: treeDetection, policy: { lowScoreMaxRestarts: 1, plateauMaxRewinds: 0 } } });
  await h.emit("session_start");
  await scoreTreeCandidate(h, 1, 40);
  assert.equal(h.service.isWaiting(), false);
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.entries("harbor-submit-score-plateau-low-score-restart").length, 1);
  assert.match(h.sent[0].message, /first principles/);
  h.sent.length = 0;
  await scoreTreeCandidate(h, 2, 20);
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.sent.length, 0, "after the configured restart budget the branch can finish");
  assert.equal(h.service.isWaiting(), false);
  const record = JSON.parse(readFileSync(join(h.ctx.cwd, "tree-run", "branch-1-result.json"), "utf8"));
  assert.equal(record.rawScore, 40);
  assert.equal(record.code, "candidate 1");
});

integration("free exploration children run plateau rewinds without ending the branch", async (t) => {
  const h = setup(t, { treeChild: true,
    interactiveConfig: { detection: treeDetection, policy: { patience: 1 } } });
  await h.emit("session_start");
  await scoreTreeCandidate(h, 1, 80);
  await scoreTreeCandidate(h, 2, 70);
  assert.equal(h.entries("harbor-submit-score-plateau-rewind").length, 1);
  assert.equal(h.service.isWaiting(), false);
  assert.equal(h.sent[0].options.deliverAs, "steer");
  assert.equal(readFileSync(join(h.ctx.cwd, "solution.cpp"), "utf8"), "candidate 1");
  h.sent.length = 0;
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.sent.length, 0);
});

for (const freeExplore of [false, true]) integration(`joined parents retain both restart policies with treeJoinFreeExplore=${freeExplore}`, async (t) => {
  const h = setup(t, { interactiveConfig: { features: { treeJoinFreeExplore: freeExplore },
    detection: treeDetection, policy: { patience: 1 } } });
  await h.emit("session_start");
  await scoreTreeCandidate(h, 1, 42.764);
  h.pi.appendEntry("pi-tree-first-submit-join-state", { phase: "merged" });
  await h.emit("session_tree");
  await scoreTreeCandidate(h, 2, 30);
  assert.equal(h.entries("harbor-submit-score-plateau-rewind").length, 1);
  assert.ok(!h.ctx.sessionManager.getBranch().some((entry) => entry.customType === "pi-tree-first-submit-join-state"));
  h.sent.length = 0;
  await h.emit("session_start");
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.entries("harbor-submit-score-plateau-low-score-restart").length, 1);
  assert.match(h.sent[0].message, /first principles/);
});

integration("both plugins load settings namespaces and evaluation selection preserves all settings", async (t) => {
  const h = setup(t, { settings: {
    defaultModel: "example",
    "small-model-helper": { bashTimeout: { defaultSeconds: 42 } },
    "interactive-tasks": { evaluation: { method: "manual" } },
  } });
  await h.emit("session_start");
  const input = { command: "pwd" };
  await h.emit("tool_call", { toolName: "bash", input, toolCallId: "ordinary" });
  assert.equal(input.timeout, 42);
  assert.ok(h.pi.getActiveTools().includes("submit_artifact"));
  h.setIdle(true);
  await h.commands.get("evaluation-method").handler("regex", h.ctx);
  const saved = JSON.parse(readFileSync(join(h.ctx.cwd, ".pi", "settings.json"), "utf8"));
  assert.equal(saved["interactive-tasks"].evaluation.method, "regex");
  assert.equal(saved["small-model-helper"].bashTimeout.defaultSeconds, 42);
  assert.equal(saved.defaultModel, "example");
});

integration("interactive branch summaries use the helper's configured minimum body length", async (t) => {
  const h = setup(t, { helperConfig: { summaryRetry: { minChars: 60 } } });
  await h.emit("session_start");
  const { summarizeBranchForTraining } = await import("./core.js");
  let calls = 0;
  t.after(() => setSummaryHandler(undefined));
  setSummaryHandler(() => ({ stopReason: "stop", content: [{ type: "text", text: "文".repeat(++calls === 1 ? 59 : 60) }] }));
  const result = await summarizeBranchForTraining(h.pi, h.ctx, h.ctx.sessionManager,
    h.ctx.sessionManager.getLeafId(), "Summarize", "test");
  assert.equal(result.summary.length, 60);
  assert.equal(result.request.outputRetryPolicy.minChars, 60);
  assert.equal(result.request.outputRetries, 1);
});

integration("explicit configuration preserves no-submit prefill, final reminder, and thinking restoration", async (t) => {
  const h = setup(t, { flags: { "submit-require-submit-max-continuations": "2" } });
  await h.emit("session_start");
  assert.deepEqual(h.pi.getActiveTools(), ["bash", "read"]);
  const input = { command: "pwd" };
  await h.emit("tool_call", { toolName: "bash", input, toolCallId: "ordinary" });
  assert.equal(input.timeout, 600);
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.sent.length, 1);
  const first = h.sent.shift().message;
  assert.equal(h.pi.getThinkingLevel(), "off");
  const payload = await h.emit("before_provider_request", { payload: { messages: [{ role: "assistant", content: "done" }, { role: "user", content: first }] } });
  assert.equal(payload.messages[0].content, "done\n<tool_call>");
  await h.emit("turn_end", { message: assistant() });
  assert.equal(h.pi.getThinkingLevel(), "medium");
  await h.emit("agent_end", { messages: [assistant()] });
  assert.match(h.sent.shift().message, /final automatic reminder/);
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.sent.length, 0);
});

integration("loading helper and interactive entries together registers once and compacts once", async (t) => {
  const h = setup(t, { factory: helper });
  interactive({ ...h.pi });
  interactive({ ...h.pi });
  await h.emit("session_start");
  await h.emit("session_compact", { reason: "threshold", willRetry: false, compactionEntry: { id: "compact" } });
  assert.equal(h.sent.length, 1);
  assert.equal(h.entries("harbor-submit-score-plateau-threshold-continuation").length, 1);
  assert.equal(h.entries("compaction-continuation").length, 0);
});

integration("no-submit prefill closes unfinished thinking and records the actual suffix", async (t) => {
  for (const [text, expected] of [["<think>unfinished", "</think>\n<tool_call>"],
    ["<think>finished</think>answer", "<tool_call>"], ["answer", "<tool_call>"]]) {
    const h = setup(t);
    await h.emit("session_start");
    await h.emit("agent_end", { messages: [assistant("stop", [{ type: "text", text }])] });
    const prompt = h.sent.shift().message;
    const original = { messages: [{ role: "assistant", content: text, reasoning_content: "earlier reasoning" }, { role: "user", content: prompt }] };
    const payload = await h.emit("before_provider_request", { payload: original });
    assert.equal(payload.messages[0].content, `${text}\n${expected}`);
    assert.equal(original.messages[0].content, text);
    const record = h.entries("harbor-submit-score-plateau-require-submit-request")[0].data;
    assert.equal(record.assistantPrefill, expected);
    assert.equal(record.closedThinking, expected.startsWith("</think>"));
  }
});

integration("length stops without thinking recovery remain owned by Pi, including after compaction failure", async (t) => {
  const h = setup(t);
  await h.emit("session_start");
  const message = assistant("length", [{ type: "thinking", thinking: "unfinished structured trace" }]);
  await h.emit("agent_end", { messages: [message] });
  await h.emit("session_compact_failed", { reason: "overflow", willRetry: false,
    errorMessage: "Summarization failed: Stream ended without finish_reason" });
  await h.emit("agent_settled");
  assert.equal(h.compacted.length, 0);
  assert.equal(h.sent.length, 0, "no-submit continuation must not bypass native recovery limits");
  assert.equal(h.entries("harbor-submit-score-plateau-require-submit-compaction-request").length, 0);
  assert.equal(message.content[0].type, "thinking");
  assert.equal(h.entries("small-model-helper-thinking-retry").length, 0);
});

integration("non-chat-completions no-submit continuation never adds text prefill tags", async (t) => {
  for (const api of ["openai-codex-responses", "anthropic-messages"]) {
    const h = setup(t);
    await h.emit("session_start");
    h.ctx.model.api = api;
    await h.emit("agent_end", { messages: [assistant()] });
    const prompt = h.sent.shift().message;
    const payload = { messages: [{ role: "assistant", content: "<think>trace" }, { role: "user", content: prompt }] };
    assert.equal(await h.emit("before_provider_request", { payload }), undefined);
    assert.equal(payload.messages.length, 2);
    assert.equal(h.entries("harbor-submit-score-plateau-require-submit-prefill-skipped").length, 1);
  }
});

integration("length never launches manual compaction before or after submission, even with the obsolete flag enabled", async (t) => {
  for (const submitted of [false, true]) {
    const h = setup(t, { interactiveConfig: { features: { compactOnLength: true } } });
    await h.emit("session_start");
    if (submitted) {
      writeFileSync(join(h.ctx.cwd, "solution.cpp"), "int main() {}\n");
      await h.emit("tool_call", { toolName: "bash", toolCallId: "submit",
        input: { command: "bash submit.sh solution.cpp" } });
    }
    await h.emit("agent_end", { messages: [assistant("length")] });
    await h.emit("agent_settled");
    await h.emit("session_compact", { reason: "overflow", willRetry: true, compactionEntry: { id: "native" } });
    await h.emit("agent_settled");
    assert.equal(h.compacted.length, 0);
    assert.equal(h.sent.length, 0);
    assert.equal(h.entries("harbor-submit-score-plateau-require-submit-compaction-start").length, 0);
  }
});

integration("threshold continuation respects helper disabling and Pi's existing retry or queued continuation", async (t) => {
  for (const scenario of ["disabled", "retry", "queued"]) {
    const h = setup(t, { helperConfig: { features: { compaction: scenario !== "disabled" } } });
    await h.emit("session_start");
    await h.emit("agent_end", { messages: [assistant("length")] });
    if (scenario === "queued") h.sent.push({ message: "Already queued" });
    await h.emit("session_compact", { reason: "threshold", willRetry: scenario === "retry", compactionEntry: { id: "threshold" } });
    assert.equal(h.sent.length, scenario === "queued" ? 1 : 0);
    assert.equal(h.entries("compaction-continuation").length, 0);
  }
});

integration("thinking-only length retries preserve serialized context and suppress interactive compaction", async (t) => {
  const h = setup(t, { helperConfig: { features: { thinkingBudget: true }, thinkingBudget: { maxTokens: 16, maxRetries: 1 } } });
  await h.emit("session_start");
  const capped = await h.emit("before_provider_request", { payload: { messages: [], max_tokens: 8192 } });
  assert.equal(capped.max_tokens, 16);
  const message = assistant("length", [{ type: "thinking", thinking: "saved reasoning" }]);
  message.usage = { input: 100, output: 17, totalTokens: 117 };
  await h.emit("message_end", { message });
  await h.emit("turn_end", { message });
  await h.emit("agent_end", { messages: [message] });
  assert.equal(h.compacted.length, 0);
  assert.equal(h.sent.length, 1);
  const control = h.sent.shift();
  assert.equal(h.entries("small-model-helper-thinking-retry")[0].data.outputTokens, 17);
  assert.deepEqual(control.options, { triggerTurn: true, deliverAs: "followUp" });
  assert.equal(control.message.customType, "small-model-helper-thinking-recovery");
  assert.deepEqual(control.message.content, []);
  const history = [message, { role: "custom", ...control.message }];
  const context = await h.emit("context", { messages: history });
  assert.equal(context.messages[0].content[0].type, "text");
  assert.equal(message.content[0].type, "thinking");
  const payload = await h.emit("before_provider_request", { payload: { messages: [{ role: "assistant", content: context.messages[0].content.map((part) => part.text).join("") }], max_tokens: 8192 } });
  assert.equal(payload.messages.length, 1);
  assert.equal(payload.messages[0].content, "<think>\nsaved reasoning\n</think>\n");
  assert.equal(payload.max_tokens, 8192);
  assert.equal(payload.chat_template_kwargs.enable_thinking, false);
  await h.emit("turn_end", { message: assistant() });
  assert.equal(h.pi.getThinkingLevel(), "medium");
  await h.emit("message_end", { message });
  assert.equal(h.sent.length, 0, "retry count is bounded");
});

integration("context-limited thinking is left to Pi without spending a helper recovery retry", async (t) => {
  // Actual length stops from the 20260914-215559 run, followed by boundary and
  // missing/invalid usage cases. Input/cache/total must never count as output.
  for (const [input, output] of [[258074, 1], [257033, 1054], [249866, 8198], [257285, 778],
    [200000, 65535], [200000, 65536], [200000, 0], [200000, undefined], [200000, null],
    [200000, "65537"], [200000, NaN], [200000, Infinity]]) {
    const h = setup(t, { helperConfig: {
      features: { thinkingBudget: true }, thinkingBudget: { maxTokens: 65536, maxRetries: 1 },
    } });
    await h.emit("session_start");
    const message = { ...assistant("length", [{ type: "thinking", thinking: "context-limited reasoning" }]),
      usage: { input, output, cacheRead: 200000, totalTokens: 300000 } };
    await h.emit("message_end", { message });
    await h.emit("turn_end", { message });
    assert.equal(h.sent.length, 0);
    assert.equal(h.entries("small-model-helper-thinking-retry").length, 0);
    assert.equal(h.pi.getThinkingLevel(), "medium");
    await h.emit("agent_end", { messages: [message] });
    await h.emit("agent_settled");
    assert.equal(h.compacted.length, 0, `output=${output} must not launch extension compaction`);
    assert.equal(h.sent.length, 0);
    await h.emit("session_compact", { reason: "overflow", willRetry: true, compactionEntry: { id: "compact" } });
    assert.equal(h.sent.length, 0, "Pi already owns the post-compaction retry");
    // A later genuine budget stop still has its entire retry allowance.
    await h.emit("message_end", { message: { ...message, usage: { output: 65537 } } });
    assert.equal(h.entries("small-model-helper-thinking-retry")[0].data.retry, 1);
    assert.equal(h.sent[0].message.customType, "small-model-helper-thinking-recovery");
  }
});

integration("missing usage never triggers thinking recovery, and high output still needs unfinished length thinking", async (t) => {
  const h = setup(t, { factory: helper, helperConfig: {
    features: { thinkingBudget: true }, thinkingBudget: { maxTokens: 16, maxRetries: 1 },
  } });
  await h.emit("session_start");
  for (const message of [
    assistant("length", [{ type: "thinking", thinking: "no reported usage" }]),
    { ...assistant("stop", [{ type: "thinking", thinking: "finished" }]), usage: { output: 17 } },
    { ...assistant("length", [{ type: "thinking", thinking: "finished" }, { type: "text", text: "answer" }]), usage: { output: 17 } },
    { ...assistant("length", [{ type: "text", text: "<think>done</think>answer" }]), usage: { output: 17 } },
  ]) await h.emit("message_end", { message });
  assert.equal(h.sent.length, 0);
  await h.emit("message_end", { message: {
    ...assistant("length", [{ type: "text", text: "<think>unfinished" }]), usage: { output: 17 },
  } });
  assert.equal(h.sent[0].message.customType, "small-model-helper-thinking-recovery");
});

integration("text calls validate with the real SDK, repair args, and pass through timeout hooks", async (t) => {
  const h = setup(t, { factory: helper, helperConfig: { features: { textToolRecovery: true, argumentRepair: true } } });
  await h.emit("session_start");
  const message = assistant("stop", [{ type: "text", text: '<tool_call>{"name":"bash","arguments":{"command":"pwd","timeout":"12",}}</tool_call>' }]);
  const result = await h.emit("message_end", { message });
  assert.equal(result.message.stopReason, "toolUse");
  const call = result.message.content[0];
  assert.deepEqual(call.arguments, { command: "pwd", timeout: 12 });
  await h.emit("tool_call", { toolName: call.name, input: call.arguments, toolCallId: call.id });
  assert.equal(call.arguments.timeout, 12);
  const invalid = assistant("stop", [{ type: "text", text: '<tool_call>{"name":"bash","arguments":{"timeout":12}}</tool_call>' }]);
  assert.equal(await h.emit("message_end", { message: invalid }), undefined);
  assert.match(h.sent[0].message, /not executed/);
});

integration("JSON policy wins over environment defaults and explicit flags win over JSON", async (t) => {
  const h = setup(t, { interactiveConfig: { policy: { patience: 8, plateauMaxRewinds: 0 } }, flags: { "submit-plateau-patience": "3" } });
  await h.emit("session_start");
  const config = h.entries("harbor-submit-score-plateau-configuration")[0].data;
  assert.equal(config.patience, 3);
  assert.equal(config.plateauMaxRewinds, 0);
});

integration("manual handoff waits, survives resume, rejects invalid feedback, and records frozen source", async (t) => {
  const options = { interactiveConfig: { evaluation: { method: "manual" }, detection: { feedbackRegex: 'points=(?<rawScore>\\d+)' } } };
  const h = setup(t, options);
  await h.emit("session_start");
  const path = join(h.ctx.cwd, "solution.cpp");
  writeFileSync(path, "original source");
  const artifactTool = h.tools.get("submit_artifact");
  await artifactTool.execute("manual", { path }, undefined, undefined, h.ctx);
  writeFileSync(path, "later edits");
  await h.emit("agent_end", { messages: [assistant()] });
  await h.emit("session_compact", { reason: "threshold", compactionEntry: { id: "compact" } });
  assert.equal(h.sent.length, 0);
  assert.equal((await h.emit("tool_call", { toolName: "bash", input: { command: "pwd" } })).terminate, true);
  await h.emit("session_start");
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.sent.length, 0);
  h.setIdle(true);
  await h.commands.get("submit-feedback").handler("bad output", h.ctx);
  assert.match(h.notices.at(-1).message, /does not match/);
  await h.commands.get("submit-feedback").handler("points=95", h.ctx);
  const record = h.entries("harbor-submit-score-plateau-submission")[0].data;
  assert.equal(record.code, "original source");
  assert.equal(record.rawScore, 95);
  assert.equal(readFileSync(record.snapshotCopy.path, "utf8"), "original source");
  assert.equal(h.sent.length, 1);
  assert.match(h.sent[0].message, /points=95/);
  await h.commands.get("submit-feedback").handler("points=100", h.ctx);
  assert.equal(h.entries("harbor-submit-score-plateau-submission").length, 1);
});

integration("automatic scores retain snapshots and plateau rewind restores the best code at turn_end", async (t) => {
  const h = setup(t, { interactiveConfig: { policy: { patience: 1 }, detection: { invocationMode: "text", invocationRegex: 'judge (?<path>\\S+)', feedbackRegex: 'points=(?<rawScore>\\d+)' } } });
  await h.emit("session_start");
  const saved = { ...assistant("length", [{ type: "thinking", thinking: "retained reasoning" }]), timestamp: 1 };
  h.ctx.sessionManager.appendMessage(saved);
  h.ctx.sessionManager.appendCustomMessageEntry("small-model-helper-thinking-recovery", [], false, { version: 1, sourceTimestamp: 1 });
  h.ctx.sessionManager.appendMessage({ ...assistant("stop", [{ type: "text", text: "retained answer" }]), timestamp: 2 });
  const path = join(h.ctx.cwd, "solution.cpp");
  for (const [index, score, code] of [[0, 80, "best source"], [1, 70, "worse source"]]) {
    writeFileSync(path, code);
    const input = { command: `judge ${path}` };
    const toolCallId = `call-${index}`;
    await h.emit("turn_start", { turnIndex: index });
    const message = assistant("toolUse", [{ type: "toolCall", id: toolCallId, name: "bash", arguments: input }]);
    h.ctx.sessionManager.appendMessage(message);
    await h.emit("tool_call", { toolName: "bash", toolCallId, input });
    const content = [{ type: "text", text: `points=${score}` }];
    await h.emit("tool_result", { toolName: "bash", toolCallId, input, content, isError: false });
    h.ctx.sessionManager.appendMessage({ role: "toolResult", toolCallId, toolName: "bash", content, timestamp: Date.now() });
    await h.emit("turn_end", { message });
  }
  assert.equal(h.entries("harbor-submit-score-plateau-rewind").length, 1);
  assert.equal(readFileSync(path, "utf8"), "best source");
  assert.equal(h.sent[0].options.deliverAs, "steer");
  const branch = h.ctx.sessionManager.getBranch();
  assert.equal(branch.some((entry) => entry.type === "branch_summary" && entry.summary === "Failed approach summary: the previous candidate overflowed on large inputs."), true);
  const context = await h.emit("context", { messages: [] });
  assert.ok(!context.messages.some((message) => message.customType === "small-model-helper-thinking-recovery"));
  const retained = context.messages.filter((message) => message.role === "assistant" &&
    message.content.some((part) => part.text?.includes("retained reasoning")));
  assert.equal(retained.length, 1);
  assert.equal(retained[0].content[0].text, "<think>\nretained reasoning\n</think>\nretained answer");
});

integration("plateau retries only summary generation and leaves code and branch intact until success", async (t) => {
  t.after(() => setSummaryHandler(undefined));
  for (const maxRetries of [0, 1]) {
    const h = setup(t, { interactiveConfig: {
      policy: { patience: 1, branchSummaryMaxRetries: maxRetries },
      detection: { invocationMode: "text", invocationRegex: 'judge (?<path>\\S+)', feedbackRegex: 'points=(?<rawScore>\\d+)' },
    } });
    await h.emit("session_start");
    const path = join(h.ctx.cwd, "solution.cpp");
    let calls = 0;
    let firstContext;
    setSummaryHandler((_model, context) => {
      calls += 1;
      firstContext ??= context;
      assert.equal(context, firstContext);
      assert.equal(readFileSync(path, "utf8"), "worse source");
      assert.equal(h.ctx.sessionManager.getEntries().some((entry) => entry.type === "branch_summary"), false);
      assert.match(context.messages.at(-1).content[0].text, /Do not call tools/);
      return {
        role: "assistant", stopReason: "stop",
        content: [{ type: "text", text: calls === 1 ? "<tool_call>{}</tool_call>" : "Valid branch summary: avoid the earlier overflow and preserve the tested algorithm." }],
        usage: { input: 1, output: 1, totalTokens: 2 },
      };
    });
    for (const [index, score, code] of [[0, 80, "best source"], [1, 70, "worse source"]]) {
      writeFileSync(path, code);
      const input = { command: `judge ${path}` }, toolCallId = `summary-call-${index}`;
      await h.emit("turn_start", { turnIndex: index });
      const message = assistant("toolUse", [{ type: "toolCall", id: toolCallId, name: "bash", arguments: input }]);
      h.ctx.sessionManager.appendMessage(message);
      await h.emit("tool_call", { toolName: "bash", toolCallId, input });
      const content = [{ type: "text", text: `points=${score}` }];
      await h.emit("tool_result", { toolName: "bash", toolCallId, input, content, isError: false });
      h.ctx.sessionManager.appendMessage({ role: "toolResult", toolCallId, toolName: "bash", content, timestamp: Date.now() });
      await h.emit("turn_end", { message });
    }
    assert.equal(calls, maxRetries + 1);
    assert.equal(readFileSync(path, "utf8"), maxRetries ? "best source" : "worse source");
    const summaries = h.ctx.sessionManager.getEntries().filter((entry) => entry.type === "branch_summary");
    assert.equal(summaries.length, maxRetries);
    if (maxRetries) {
      assert.equal(summaries[0].summary, "Valid branch summary: avoid the earlier overflow and preserve the tested algorithm.");
      assert.equal(summaries[0].details.summaryRequest.outputRetries, 1);
      assert.match(summaries[0].details.prompt, /Do not call tools/);
    }
    assert.equal(h.entries("harbor-submit-score-plateau-branch-summary-invalid-output").length, 1);
  }
});

integration("low-score restart remains gated on autonomous stop and preserves source", async (t) => {
  const h = setup(t, { interactiveConfig: { evaluation: { method: "manual" }, detection: { feedbackRegex: 'points=(?<rawScore>\\d+)' } } });
  await h.emit("session_start");
  const path = join(h.ctx.cwd, "solution.cpp");
  writeFileSync(path, "low source");
  await h.tools.get("submit_artifact").execute("manual", { path }, undefined, undefined, h.ctx);
  h.setIdle(true);
  await h.commands.get("submit-feedback").handler("points=20", h.ctx);
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.entries("harbor-submit-score-plateau-low-score-restart").length, 0, "queued feedback must not trigger a restart");
  h.sent.length = 0;
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.entries("harbor-submit-score-plateau-low-score-restart").length, 1);
  assert.equal(readFileSync(path, "utf8"), "low source");
  assert.match(h.sent[0].message, /first principles/);
});

integration("manual plateau rewinds before allowing the next artifact handoff", async (t) => {
  const h = setup(t, { interactiveConfig: { evaluation: { method: "manual" }, policy: { patience: 1 }, detection: { feedbackRegex: 'points=(?<rawScore>\\d+)' } } });
  await h.emit("session_start");
  const path = join(h.ctx.cwd, "solution.cpp");
  h.setIdle(true);
  for (const [score, code] of [[80, "best manual source"], [70, "worse manual source"]]) {
    writeFileSync(path, code);
    await h.tools.get("submit_artifact").execute("manual", { path }, undefined, undefined, h.ctx);
    await h.commands.get("submit-feedback").handler(`points=${score}`, h.ctx);
    h.sent.length = 0;
  }
  assert.equal(h.entries("harbor-submit-score-plateau-rewind").length, 1);
  assert.equal(readFileSync(path, "utf8"), "best manual source");
  assert.equal(h.service.isWaiting(), false);
});

integration("compaction and timeout respect helper settings after live toggles", async (t) => {
  const h = setup(t, { factory: helper });
  const service = helper({ ...h.pi });
  await h.emit("session_start");
  service.config.save({ features: { compaction: false, bashTimeout: false } });
  await h.emit("session_compact", { reason: "threshold", willRetry: false, compactionEntry: { id: "compact" } });
  const input = { command: "pwd" };
  await h.emit("tool_call", { toolName: "bash", input });
  assert.equal(input.timeout, undefined);
  assert.equal(h.sent.length, 0);
});

integration("unsupported thinking providers retain their payload and never enter a retry loop", async (t) => {
  const h = setup(t, { factory: helper, helperConfig: { features: { thinkingBudget: true } } });
  await h.emit("session_start");
  h.ctx.model.api = "anthropic-messages";
  const payload = { messages: [{ role: "user", content: "task" }], max_tokens: 8192 };
  assert.deepEqual(await h.emit("before_provider_request", { payload }), payload);
  await h.emit("message_end", { message: assistant("length", [{ type: "thinking", thinking: "trace" }]) });
  assert.equal(h.sent.length, 0);
  assert.equal(h.pi.getThinkingLevel(), "medium");
  assert.equal(h.entries("small-model-helper-thinking-unsupported").length, 1);
});

integration("manual is a selectable peer evaluator and accepts structured feedback without regex", async (t) => {
  const h = setup(t, { interactiveConfig: { evaluation: { method: "manual" } } });
  await h.emit("session_start");
  const path = join(h.ctx.cwd, "solution.cpp");
  writeFileSync(path, "manual source");
  await h.tools.get("submit_artifact").execute("manual", { path }, undefined, undefined, h.ctx);
  h.setIdle(true);
  await h.commands.get("evaluation-method").handler("regex", h.ctx);
  assert.equal(h.service.config.value.evaluation.method, "manual", "pending submissions prevent interactive switching");
  await h.commands.get("submit-feedback").handler('{"rawScore":95,"status":"AC","detail":"human feedback"}', h.ctx);
  assert.equal(h.entries("harbor-submit-score-plateau-submission")[0].data.rawScore, 95);
  h.sent.length = 0;
  await h.commands.get("evaluation-method").handler("regex", h.ctx);
  assert.equal(h.service.config.value.evaluation.method, "regex");
  assert.equal(h.pi.getActiveTools().includes("submit_artifact"), false);
  await h.commands.get("evaluation-method").handler("missing-judge", h.ctx);
  assert.equal(h.service.config.value.evaluation.method, "regex");
  assert.match(h.notices.at(-1).message, /Unknown evaluator/);
});

integration("custom judge registration requires no policy changes and receives frozen artifact and options", async (t) => {
  const h = setup(t, { interactiveConfig: { evaluation: { method: "llm-judge", options: { rubric: "correctness" } } } });
  const judged = [];
  registerEvaluator(h.pi, {
    id: "llm-judge", label: "LLM judge (test callback)",
    async submit(artifact, { config, ctx }) {
      judged.push({ source: artifact.code, rubric: config.evaluation.options.rubric, signal: ctx.signal });
      artifact.code = "judge must not mutate the recorded source";
      return { status: "completed", results: [{ rawScore: 95, detail: "rubric satisfied" }], output: "Judge: 95/100" };
    },
  });
  await h.emit("session_start");
  const path = join(h.ctx.cwd, "solution.cpp");
  writeFileSync(path, "original judged source");
  const result = await h.tools.get("submit_artifact").execute("judge", { path }, undefined, undefined, h.ctx);
  assert.equal(result.details.awaitingFeedback, false);
  assert.equal(h.service.isWaiting(), false);
  await h.emit("turn_end", { message: assistant() });
  assert.equal(judged[0].source, "original judged source");
  assert.equal(judged[0].rubric, "correctness");
  assert.equal(judged[0].signal, h.ctx.signal);
  const record = h.entries("harbor-submit-score-plateau-submission")[0].data;
  assert.equal(record.code, "original judged source");
  assert.equal(record.rawScore, 95);
  assert.equal(record.submitScriptPath, "llm-judge");
  await h.emit("agent_end", { messages: [assistant()] });
  assert.equal(h.sent.length, 0, "completed evaluations count as submissions");
});

integration("pending feedback routes to its original evaluator even after config reload", async (t) => {
  const h = setup(t, { interactiveConfig: { evaluation: { method: "external-judge" } } });
  let received = 0;
  registerEvaluator(h.pi, {
    id: "external-judge", label: "External asynchronous judge",
    async submit() { return { status: "pending", message: "Waiting for external review" }; },
    async feedback(text) { received++; return { status: "completed", results: [{ rawScore: Number(text) }] }; },
  });
  await h.emit("session_start");
  writeFileSync(join(h.ctx.cwd, "solution.cpp"), "external source");
  await h.tools.get("submit_artifact").execute("external", { path: "solution.cpp" }, undefined, undefined, h.ctx);
  h.service.config.save({ evaluation: { method: "regex" } });
  await h.emit("session_start");
  h.setIdle(true);
  await h.commands.get("submit-feedback").handler("95", h.ctx);
  assert.equal(received, 1);
  assert.equal(h.entries("harbor-submit-score-plateau-submission")[0].data.submitScriptPath, "external-judge");
  assert.equal(h.service.isWaiting(), false);
});

integration("invalid custom judge results never create a scored submission", async (t) => {
  const h = setup(t, { interactiveConfig: { evaluation: { method: "invalid-judge" } } });
  registerEvaluator(h.pi, { id: "invalid-judge", label: "Invalid judge", async submit() {
    return { status: "completed", results: [{ rawScore: "95" }] };
  } });
  await h.emit("session_start");
  writeFileSync(join(h.ctx.cwd, "solution.cpp"), "source");
  await assert.rejects(h.tools.get("submit_artifact").execute("invalid", { path: "solution.cpp" }, undefined, undefined, h.ctx), /must be finite/);
  await h.emit("turn_end", { message: assistant() });
  assert.equal(h.entries("harbor-submit-score-plateau-submission").length, 0);
});

integration("pending evaluator sessions restore frozen artifacts and completed feedback", async (t) => {
  const h = setup(t, { interactiveConfig: { evaluation: { method: "manual" } } });
  const path = join(h.ctx.cwd, "solution.cpp");
  h.pi.appendEntry("harbor-submit-score-plateau-evaluation-pending", { id: "handoff", evaluatorId: "manual", solutionPath: path, code: "frozen source", scriptPath: "manual" });
  await h.emit("session_start");
  assert.equal(h.service.config.value.evaluation.method, "manual");
  h.setIdle(true);
  await h.commands.get("submit-feedback").handler('{"rawScore":95}', h.ctx);
  assert.equal(h.entries("harbor-submit-score-plateau-submission")[0].data.code, "frozen source");
  await h.emit("session_start");
  assert.equal(h.service.isWaiting(), false);
});

integration("an observed evaluator can register before the plugin and use non-bash structured results", async (t) => {
  const h = setup(t, { interactiveConfig: { evaluation: { method: "external-tool" } }, factory: (pi) => {
    registerEvaluator(pi, {
      id: "external-tool", label: "External tool evaluator",
      matchToolCall(event, { ctx }) {
        return event.toolName === "remote_review" ? [{ solutionPath: join(ctx.cwd, event.input.path), scriptPath: "remote_review" }] : [];
      },
      parseToolResult(event) { return [{ rawScore: event.details.points, detail: "structured review" }]; },
    });
    return interactive(pi);
  } });
  await h.emit("session_start");
  assert.equal(h.pi.getActiveTools().includes("submit_artifact"), false);
  writeFileSync(join(h.ctx.cwd, "solution.cpp"), "reviewed source");
  const call = { toolName: "remote_review", toolCallId: "review-1", input: { path: "solution.cpp" } };
  await h.emit("tool_call", call);
  // In-flight observations retain the evaluator that matched the invocation.
  h.service.config.save({ evaluation: { method: "regex" } });
  await h.emit("tool_result", { ...call, details: { points: 95 }, content: [{ type: "text", text: "reviewed" }], isError: false });
  await h.emit("turn_end", { message: assistant() });
  const record = h.entries("harbor-submit-score-plateau-submission")[0].data;
  assert.equal(record.rawScore, 95);
  assert.equal(record.comparisonScore, .95);
  assert.equal(record.code, "reviewed source");
});
