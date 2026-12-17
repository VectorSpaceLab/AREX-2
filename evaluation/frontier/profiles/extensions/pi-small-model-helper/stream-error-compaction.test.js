import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sdk } from "../test-support/sdk.js";
import { createHarness } from "../test-support/harness.js";
import { createHelperConfig, DEFAULTS } from "./defaults.js";

const recovery = sdk ? await import("./stream-error-compaction.js") : undefined;
const options = { skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT" };
const usage = () => ({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } });
const failure = () => ({ role: "assistant", content: [], stopReason: "error",
  errorMessage: "Stream ended without finish_reason", usage: usage(), timestamp: Date.now() });
const tool = () => ({ role: "toolResult", toolCallId: "large-tool", toolName: "read",
  content: [{ type: "text", text: "x".repeat(16384) }], timestamp: Date.now() });

function setup() {
  const h = createHarness("/tmp", sdk.SessionManager);
  const config = structuredClone(DEFAULTS);
  const state = { aborts: 0, continuations: 0, waiting: false, usage: { tokens: 36000, contextWindow: 40000 } };
  h.ctx.getContextUsage = () => state.usage;
  h.ctx.abort = () => { state.aborts++; };
  h.pi.events.on("pi-interactive-tasks:service", (request) => {
    request.service = { isWaiting: () => state.waiting };
  });
  const service = recovery.registerStreamErrorCompaction(h.pi, () => config, {
    continueAfterCompaction: () => { assert.equal(service.isRecovering(), false); state.continuations++; },
  });
  const previous = tool();
  const attempt = async (message = failure(), messages = [previous]) => {
    await h.emit("context", { messages });
    return h.emit("message_end", { message });
  };
  return { ...h, config, state, service, previous, attempt };
}

test("requires empty content, the exact stream error, and explicitly zero usage", options, () => {
  assert.equal(recovery.isEmptyStreamError(failure()), true);
  for (const patch of [
    { content: [{ type: "text", text: "partial" }] },
    { content: [{ type: "thinking", thinking: "reasoning" }] },
    { content: [{ type: "toolCall", name: "bash", arguments: {} }] },
    { content: [{ type: "text", text: " " }] }, { content: undefined },
    { errorMessage: "network timeout" }, { stopReason: "aborted" },
    { usage: undefined }, { usage: {} }, { usage: { ...usage(), input: undefined } },
    ...["input", "output", "cacheRead", "cacheWrite", "totalTokens", "reasoning"].map((key) => ({ usage: { ...usage(), [key]: 1 } })),
    { usage: { ...usage(), output: NaN } }, { usage: { ...usage(), cost: { total: 1 } } },
  ]) assert.equal(recovery.isEmptyStreamError({ ...failure(), ...patch }), false, JSON.stringify(patch));
});

test("second matching failure cancels retries and compacts once when the run settles", options, async () => {
  const h = setup();
  assert.equal(await h.attempt(), undefined);
  assert.equal(h.state.aborts, 0);
  const message = failure();
  const original = structuredClone(message);
  const result = await h.attempt(message, [h.previous, failure()]);
  assert.deepEqual(message, original);
  assert.equal(result.message.stopReason, "aborted");
  assert.equal(result.message.errorMessage, original.errorMessage);
  assert.equal(h.state.aborts, 1);
  assert.equal(h.service.isRecovering(), true);
  assert.equal(h.compacted.length, 0);
  h.setIdle(true);
  const settling = h.emit("agent_settled");
  assert.equal(h.compacted.length, 1);
  await h.emit("agent_settled");
  await h.emit("session_compact", { reason: "manual" });
  assert.equal(h.state.continuations, 0);
  h.compacted[0].onComplete({ tokensBefore: 36000 });
  await settling;
  assert.equal(h.state.continuations, 1);
  assert.equal(h.service.isRecovering(), false);
  assert.equal(h.entries("small-model-helper-stream-error-compaction-request").length, 1);
  await h.attempt();
  await h.attempt();
  await h.emit("agent_settled");
  assert.equal(h.compacted.length, 1, "one compaction per failing tool result without progress");
});

test("requires every condition and respects pause, cancellation, and the feature flag", options, async () => {
  for (const scenario of ["small tool", "low context", "unknown window", "wrong predecessor", "disabled", "waiting", "pending", "aborted"]) {
    const h = setup();
    if (scenario === "small tool") h.previous.content[0].text = "x".repeat(16380);
    if (scenario === "low context") h.state.usage.tokens = 35999;
    if (scenario === "unknown window") h.state.usage.contextWindow = 0;
    if (scenario === "wrong predecessor") h.previous.role = "user";
    if (scenario === "disabled") h.config.features.streamErrorCompaction = false;
    if (scenario === "waiting") h.state.waiting = true;
    if (scenario === "pending") h.sent.push({ message: "new task" });
    if (scenario === "aborted") h.ctx.signal = AbortSignal.abort();
    for (let i = 0; i < 3; i++) assert.equal(await h.attempt(), undefined, scenario);
    assert.equal(h.state.aborts, 0, scenario);
    assert.equal(h.service.isRecovering(), false, scenario);
  }
});

test("threshold is configurable and failure streaks reset after progress or a different tool", options, async () => {
  const h = setup();
  h.config.streamErrorCompaction.errorThreshold = 3;
  await h.attempt();
  await h.attempt();
  await h.attempt({ ...failure(), stopReason: "stop", content: [{ type: "text", text: "OK" }] });
  await h.attempt();
  await h.attempt();
  assert.equal(h.state.aborts, 0);
  h.previous.toolCallId = "another-tool";
  await h.attempt();
  await h.attempt();
  assert.equal(h.state.aborts, 0);
  await h.attempt();
  assert.equal(h.state.aborts, 1);
});

test("failed compaction does not loop or continue; stale completion cannot affect a new session", options, async () => {
  for (const stale of [false, true]) {
    const h = setup();
    await h.attempt();
    await h.attempt();
    h.setIdle(true);
    const settling = h.emit("agent_settled");
    if (stale) {
      await h.emit("session_switch");
      h.compacted[0].onComplete({ tokensBefore: 36000 });
    } else h.compacted[0].onError(new Error("summary failed"));
    await settling;
    assert.equal(h.state.continuations, 0);
    assert.equal(h.service.isRecovering(), false);
    if (!stale) {
      await h.attempt();
      await h.attempt();
      await h.emit("agent_settled");
      assert.equal(h.compacted.length, 1);
      assert.equal(h.entries("small-model-helper-stream-error-compaction-failed").length, 1);
    } else assert.equal(h.entries("small-model-helper-stream-error-compaction-complete").length, 0);
  }
});

test("user input and compaction reset the streak; extension input preserves retries", options, async () => {
  for (const event of ["input", "session_compact", "session_switch", "session_tree", "session_fork", "model_select"]) {
    const h = setup();
    await h.attempt();
    await h.emit(event, { source: "interactive" });
    await h.attempt();
    assert.equal(h.state.aborts, 0, event);
    await h.emit("input", { source: "extension" });
    await h.attempt();
    assert.equal(h.state.aborts, 1, event);
  }
});

test("unknown usage after compaction falls back to estimating the current context", options, async () => {
  const h = setup();
  h.state.usage = { tokens: null, contextWindow: 40000 };
  const messages = [{ role: "user", content: "x".repeat(127616) }, h.previous];
  await h.attempt(failure(), messages);
  await h.attempt(failure(), messages);
  assert.equal(h.state.aborts, 1);
});

test("large output budgets can exhaust the window even below the percentage threshold", options, async () => {
  for (const budget of [65536, 50762, 16384, undefined, NaN]) {
    const h = setup();
    h.state.usage = { tokens: 207286, contextWindow: 262144 };
    for (let i = 0; i < 2; i++) {
      await h.emit("context", { messages: [h.previous] });
      await h.emit("before_provider_request", { payload: { max_tokens: budget } });
      await h.emit("message_end", { message: failure() });
    }
    assert.equal(h.state.aborts, budget >= 50762 ? 1 : 0);
  }
});

test("stream compaction settings validate thresholds and merge older configurations", () => {
  const cwd = mkdtempSync(join(tmpdir(), "pi-stream-config-"));
  const previous = process.env.PI_CODING_AGENT_DIR;
  try {
    process.env.PI_CODING_AGENT_DIR = join(cwd, "global");
    mkdirSync(join(cwd, ".pi"));
    const path = join(cwd, ".pi", "small-model-helper.json");
    writeFileSync(path, JSON.stringify({ features: { thinkingBudget: false } }));
    const config = createHelperConfig();
    config.load(cwd);
    assert.equal(config.value.features.streamErrorCompaction, true);
    assert.equal(config.value.streamErrorCompaction.errorThreshold, 2);
    for (const patch of [{ errorThreshold: 0 }, { errorThreshold: 1.5 }, { minToolResultTokens: -1 },
      { contextThreshold: 0 }, { contextThreshold: 1.01 }, { contextThreshold: "0.9" }]) {
      assert.throws(() => config.save({ streamErrorCompaction: patch }), /streamErrorCompaction/);
    }
    config.save({ streamErrorCompaction: { errorThreshold: 3, contextThreshold: 0.95 } });
    assert.equal(config.value.streamErrorCompaction.errorThreshold, 3);
  } finally {
    if (previous === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = previous;
    rmSync(cwd, { recursive: true, force: true });
  }
});
