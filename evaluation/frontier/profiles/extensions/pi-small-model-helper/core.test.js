import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { applyAssistantPrefill, materializeThinkingContext } from "./continuation.js";
import { repairJson, parseTextToolCalls, normalizeSchema } from "./tool-recovery.js";
import { capThinkingRequest, truncatedThinking, unfinishedThinking } from "./thinking.js";
import { normalizeBashTimeout } from "./bash-timeout.js";
import { createConfigStore } from "./config.js";
import { featureFlagsComponent } from "./settings-ui.js";
import { detectInvocations, detectScores, detectAnswer, compileMatcher } from "../pi-interactive-tasks/detection.js";
import { submissionConfig } from "../test-support/submission-fixture.js";

test("prefill preserves history, content shapes, and existing template options", () => {
  for (const content of ["done", [{ type: "text", text: "done" }], null]) {
    const payload = { messages: [{ role: "assistant", content }, { role: "user", content: "continue" }], chat_template_kwargs: { custom: true } };
    const original = structuredClone(payload);
    const result = applyAssistantPrefill(payload, { prompts: ["continue"], suffix: "<tool_call>" });
    assert.deepEqual(payload, original);
    assert.equal(result.payload.messages.length, 1);
    assert.equal(result.payload.continue_final_message, true);
    assert.deepEqual(result.payload.chat_template_kwargs, { custom: true, enable_thinking: false, preserve_thinking: true });
  }
  assert.match(applyAssistantPrefill({ input: [] }, { prompts: ["continue"], suffix: "x" }).reason, /not the continuation/);
});

test("thinking retry closes and preserves a length-truncated trace exactly once", () => {
  const message = { stopReason: "length", content: [{ type: "thinking", thinking: "unfinished reasoning" }] };
  const trace = truncatedThinking(message);
  const payload = { messages: [{ role: "assistant", content: null, reasoning_content: "unfinished reasoning" }, { role: "user", content: "retry" }] };
  const result = applyAssistantPrefill(payload, { prompts: ["retry"], assistantContent: trace, suffix: "" });
  assert.equal(result.payload.messages[0].content, "<think>\nunfinished reasoning\n</think>\n");
  assert.equal(result.payload.messages[0].reasoning_content, undefined);
  assert.equal(message.content[0].thinking, "unfinished reasoning");
  assert.equal(truncatedThinking({ ...message, stopReason: "aborted" }), undefined);
  assert.equal(truncatedThinking({ ...message, content: [...message.content, { type: "text", text: "answer" }] }), undefined);
  assert.equal(truncatedThinking({ ...message, content: [{ type: "text", text: "<think>unfinished" }] }), "<think>unfinished");
  assert.equal(capThinkingRequest({ max_tokens: 10000 }, 4096).max_tokens, 4096);
  assert.equal(capThinkingRequest({ max_completion_tokens: 200 }, 4096).max_completion_tokens, 200);
});

test("shared prefill closes only open textual thinking and handles multiple blocks and content parts", () => {
  for (const [content, closedThinking] of [
    ["<think>unfinished", true],
    ["<think>done</think>answer", false],
    ["<think>one</think>\n<think>two", true],
    [[{ type: "text", text: "<thi" }, { type: "text", text: "nk>unfinished" }], true],
    [[{ type: "text", text: "<think>done" }, { type: "text", text: "</think>answer" }], false],
    ["answer", false], [null, false],
  ]) {
    const payload = { messages: [{ role: "assistant", content, reasoning_content: "completed reasoning", reasoning: "completed" },
      { role: "user", content: "continue" }] };
    const original = structuredClone(payload);
    const result = applyAssistantPrefill(payload, { prompts: ["continue"], suffix: "<tool_call>" });
    assert.equal(result.closedThinking, closedThinking);
    assert.equal(result.assistantPrefill, closedThinking ? "</think>\n<tool_call>" : "<tool_call>");
    assert.deepEqual(payload, original);
    assert.equal(result.payload.messages[0].reasoning_content, "completed reasoning");
  }
});

test("structured reasoning is materialized only when reasoning-only length truncation proves it is unfinished", () => {
  for (const stopReason of ["stop", "length"]) {
    const previous = { role: "assistant", stopReason, content: [{ type: "thinking", thinking: "trace" }] };
    const messages = [previous, { role: "user", content: "continue" }];
    const copy = structuredClone(messages);
    const result = materializeThinkingContext(messages, { prompts: ["continue"] });
    if (stopReason === "length") {
      assert.equal(result[0].content[0].text, "<think>\ntrace");
      assert.equal(unfinishedThinking(previous), "<think>\ntrace");
    } else {
      assert.equal(result, undefined);
      assert.equal(unfinishedThinking(previous), undefined);
    }
    assert.deepEqual(messages, copy);
    assert.equal(materializeThinkingContext(messages, { prompts: ["different prompt"] }), undefined);
  }
});

test("JSON repair handles fences, nested encoding, and trailing commas without changing strings", () => {
  assert.deepEqual(repairJson('```json\n{"command":"echo ,}","timeout":10,}\n```'), { command: "echo ,}", timeout: 10 });
  assert.deepEqual(repairJson(JSON.stringify('{"command":"pwd"}')), { command: "pwd" });
  assert.throws(() => repairJson('{"command":"unterminated'));
  assert.throws(() => repairJson("{command: process.exit()}"));
});

test("tool recovery accepts whole complete responses, never examples or incomplete calls", () => {
  const call = '<tool_call>{"name":"bash","arguments":{"command":"pwd"}}</tool_call>';
  assert.deepEqual(parseTextToolCalls(call), [{ name: "bash", arguments: { command: "pwd" } }]);
  assert.equal(parseTextToolCalls(`${call}\n${call}`).length, 2);
  assert.deepEqual(parseTextToolCalls(`Example:\n${call}`), []);
  assert.deepEqual(parseTextToolCalls('```xml\n' + call + '\n```'), []);
  assert.deepEqual(parseTextToolCalls('<tool_call>{"name":"bash"'), []);
  assert.deepEqual(parseTextToolCalls('<tool_call><function=bash><parameter=command>pwd</parameter><parameter=timeout>12</parameter></function></tool_call>'), [{ name: "bash", arguments: { command: "pwd", timeout: 12 } }]);
});

test("schema normalization keeps constraints, refs, and example data", () => {
  const schema = { properties: { input: { properties: { value: { type: "number", minimum: 2 } }, required: ["value"], additionalProperties: false }, ref: { $ref: "#/$defs/X" } }, $defs: { X: { type: "string", enum: ["x"] } }, examples: [{ properties: "literal" }] };
  const original = structuredClone(schema);
  const normalized = normalizeSchema(schema);
  assert.deepEqual(schema, original);
  assert.equal(normalized.properties.input.type, "object");
  assert.equal(normalized.properties.input.properties.value.minimum, 2);
  assert.equal(normalized.properties.ref.$ref, "#/$defs/X");
  assert.deepEqual(normalized.examples, original.examples);
});

test("timeout preserves the default, requested values, and one-hour cap", () => {
  for (const [requested, expected] of [[undefined, 600], [0, 600], [-1, 600], [NaN, 600], ["10", 600], [20, 20], [8000, 3600]]) {
    const input = { timeout: requested };
    normalizeBashTimeout(input);
    assert.equal(input.timeout, expected);
  }
});

test("JSON config overrides environment and atomic saves preserve other keys", () => {
  const cwd = mkdtempSync(join(tmpdir(), "pi-helper-config-test-"));
  try {
    mkdirSync(join(cwd, ".pi"));
    writeFileSync(join(cwd, ".pi", "test-config.json"), JSON.stringify({ features: { enabled: false }, extra: 42 }));
    const store = createConfigStore("test-config", { features: { enabled: true }, limit: 2 }, () => {}, { limit: 4 });
    store.load(cwd);
    assert.equal(store.value.features.enabled, false);
    assert.equal(store.value.limit, 4);
    store.save({ features: { enabled: true } });
    assert.deepEqual(JSON.parse(readFileSync(store.path, "utf8")), { features: { enabled: true }, extra: 42 });
    writeFileSync(store.path, "broken JSON");
    assert.throws(() => store.load(cwd), /test-config.json/);
  } finally { rmSync(cwd, { recursive: true, force: true }); }
});

test("settings UI toggles a draft; Escape cancels and Enter returns the draft", () => {
  const features = { a: true, b: false };
  const results = [];
  const make = () => featureFlagsComponent({ title: "flags", features, rows: [["a", "A", "a"], ["b", "B", "b"]],
    tui: { requestRender() {} }, theme: { fg: (_key, value) => value }, done: (value) => results.push(value),
    matchesKey: (input, key) => input === key, truncateToWidth: (value, width) => value.slice(0, width) });
  const cancelled = make();
  cancelled.handleInput("space");
  cancelled.handleInput("escape");
  assert.deepEqual(features, { a: true, b: false });
  assert.equal(results[0], undefined);
  const saved = make();
  saved.handleInput("down"); saved.handleInput("space"); saved.handleInput("return");
  assert.deepEqual(results[1], { a: true, b: true });
  assert.ok(saved.render(80).includes("Enabled: 2/2"));
});

test("explicit submission regexes preserve shell paths and complete score metadata", () => {
  const { detection } = submissionConfig;
  assert.deepEqual(detectInvocations('bash submit.sh solution.cpp', "/app", detection), [{ scriptPath: "submit.sh", argument: "solution.cpp", solutionPath: "/app/solution.cpp" }]);
  assert.deepEqual(detectInvocations('cd /tmp && bash /app/submit.sh "a b.cpp"', "/app", detection), [{ scriptPath: "/app/submit.sh", argument: "a b.cpp", solutionPath: "/tmp/a b.cpp" }]);
  assert.deepEqual(detectInvocations('echo "submit.sh"', "/app", detection), []);
  assert.equal(detectInvocations('bash submit.sh $SOURCE', "/app", detection)[0].solutionPath, undefined);
  const output = "[submit] uuid=one\n[submit] status=AC score=0.75 (raw=75 / 100) code_chars=10\n[submit] detail: fine\n[submit] metrics: time=1\n[submit] unbounded=2";
  assert.deepEqual(detectScores(output, detection), [{ uuid: "one", status: "AC", score: 0.75, rawScore: 75,
    comparisonScore: 0.75, codeChars: 10, detail: "fine", metrics: "time=1", unboundedScore: 2 }]);
});

test("custom invocation, feedback, and answer regexes support named captures and multiple results", () => {
  const detection = {
    invocationRegex: { source: 'judge --source "(?<path>[^"\\n]+)"', flags: "" },
    feedbackRegex: { source: 'result=(?<status>\\w+) points=(?<rawScore>\\d+(?:\\.\\d+)?)', flags: "m" },
    answerRegex: '^Artifact: (?<path>.+)$',
  };
  assert.equal(detectInvocations('judge --source "a b.cpp"', "/app", detection)[0].solutionPath, "/app/a b.cpp");
  assert.deepEqual(detectScores("result=OK points=70\nresult=OK points=85", detection).map((score) => score.comparisonScore), [.7, .85]);
  assert.equal(detectAnswer("Done\nArtifact: solution.cpp", "/app", detection), "/app/solution.cpp");
  assert.throws(() => compileMatcher({ source: "[" }), /regex/);
  assert.deepEqual(detectScores("no feedback", detection), []);
});

test("settings namespaces override standalone files within each scope and preserve unrelated settings", () => {
  const cwd = mkdtempSync(join(tmpdir(), "pi-settings-config-"));
  const previous = process.env.PI_CODING_AGENT_DIR;
  try {
    mkdirSync(join(cwd, ".pi"));
    const globalDir = join(cwd, "global");
    mkdirSync(globalDir);
    process.env.PI_CODING_AGENT_DIR = globalDir;
    const write = (path, value) => writeFileSync(path, JSON.stringify(value));
    write(join(globalDir, "test-config.json"), { a: 1, b: 1, c: 1, d: 1 });
    write(join(globalDir, "settings.json"), { "test-config": { b: 2, c: 2, d: 2 } });
    write(join(cwd, ".pi", "test-config.json"), { c: 3, d: 3 });
    const settingsPath = join(cwd, ".pi", "settings.json");
    write(settingsPath, { defaultModel: "model", "another-plugin": { enabled: true }, "test-config": { d: 4 } });
    const store = createConfigStore("test-config", { a: 0, b: 0, c: 0, d: 0 });
    store.load(cwd);
    assert.deepEqual(store.value, { a: 1, b: 2, c: 3, d: 4 });
    assert.equal(store.path, settingsPath);
    store.save({ d: 5 });
    assert.deepEqual(JSON.parse(readFileSync(settingsPath, "utf8")), {
      defaultModel: "model", "another-plugin": { enabled: true }, "test-config": { d: 5 },
    });
    store.load(cwd);
    assert.equal(store.value.d, 5);
    write(settingsPath, { "test-config": null });
    assert.throws(() => store.load(cwd), /test-config must be a JSON object/);
    assert.equal(store.value.d, 5, "invalid reload retains the last valid configuration");
  } finally {
    if (previous === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = previous;
    rmSync(cwd, { recursive: true, force: true });
  }
});

test("global settings edits save as project overrides without modifying the global file", () => {
  const cwd = mkdtempSync(join(tmpdir(), "pi-global-settings-"));
  const previous = process.env.PI_CODING_AGENT_DIR;
  try {
    const globalDir = join(cwd, "global");
    mkdirSync(globalDir);
    process.env.PI_CODING_AGENT_DIR = globalDir;
    const globalPath = join(globalDir, "settings.json");
    writeFileSync(globalPath, JSON.stringify({ "test-config": { enabled: true } }));
    const original = readFileSync(globalPath, "utf8");
    const store = createConfigStore("test-config", {});
    store.load(cwd);
    store.save({ enabled: false });
    assert.equal(store.path, join(cwd, ".pi", "settings.json"));
    assert.equal(readFileSync(globalPath, "utf8"), original);
    store.load(cwd);
    assert.equal(store.value.enabled, false);
  } finally {
    if (previous === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = previous;
    rmSync(cwd, { recursive: true, force: true });
  }
});
