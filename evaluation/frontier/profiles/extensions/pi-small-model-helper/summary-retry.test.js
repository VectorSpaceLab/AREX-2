import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHelperConfig } from "./defaults.js";
import { inspectSummary, retrySummaryOutput } from "./summary-retry.js";

const response = (text, extra = {}) => ({ content: [{ type: "text", text }], stopReason: "stop", ...extra });

test("summary settings default to 50 characters / three retries and reject invalid values", () => {
  const cwd = mkdtempSync(join(tmpdir(), "summary-config-"));
  const oldDir = process.env.PI_CODING_AGENT_DIR;
  try {
    process.env.PI_CODING_AGENT_DIR = join(cwd, "agent");
    mkdirSync(join(cwd, ".pi"));
    const load = (settings) => {
      writeFileSync(join(cwd, ".pi", "settings.json"), JSON.stringify({ "small-model-helper": settings }));
      return createHelperConfig().load(cwd);
    };
    assert.deepEqual(load({}).summaryRetry, { minChars: 50, maxRetries: 3 });
    assert.deepEqual(load({ summaryRetry: { minChars: 70, maxRetries: 0 } }).summaryRetry, { minChars: 70, maxRetries: 0 });
    for (const key of ["minChars", "maxRetries"]) {
      for (const value of [-1, 1.5, "50", null, ...(key === "minChars" ? [0] : [])]) {
        assert.throws(() => load({ summaryRetry: { [key]: value } }), new RegExp(`summaryRetry.${key}`));
      }
    }
    assert.equal(load({ features: { summaryRetry: false } }).features.summaryRetry, false);
  } finally {
    if (oldDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = oldDir;
    rmSync(cwd, { recursive: true, force: true });
  }
});

test("summary quality counts visible Unicode characters, excluding thinking and edge whitespace", () => {
  for (const size of [0, 49, 50, 51]) {
    const result = inspectSummary(response(`<think>${"reasoning".repeat(100)}</think> \n${"文".repeat(size)} \n`));
    assert.equal(result.bodyChars, size);
    assert.equal(Boolean(result.reason), size < 50);
  }
  assert.equal(inspectSummary(response("😀".repeat(49))).bodyChars, 49);
  assert.ok(inspectSummary(response("<think>unfinished")).reason);
  assert.ok(inspectSummary(response("", { content: [{ type: "thinking", thinking: "x".repeat(1000) }] })).reason);
});

test("tools and incomplete generations are rejected even with enough text", () => {
  const text = "a".repeat(100);
  assert.match(inspectSummary(response(text + "<tool_call>{}</tool_call>")).reason, /tool/);
  assert.match(inspectSummary(response(text, { content: [{ type: "text", text }, { type: "toolCall" }] })).reason, /tool/);
  assert.match(inspectSummary(response(text, { stopReason: "length" })).reason, /incomplete/);
});

test("short output is retried three times without swallowing cancellation or terminal errors", async () => {
  let calls = 0;
  const audits = [];
  await assert.rejects(retrySummaryOutput(async () => { calls++; return response("too short"); },
    { onInvalid: (data) => audits.push(data) }), /exhausted 3 summary retries/);
  assert.equal(calls, 4);
  assert.deepEqual(audits.map((a) => a.willRetry), [true, true, true, false]);
  const controller = new AbortController();
  await assert.rejects(retrySummaryOutput(async () => {
    controller.abort(); return response("aborted", { stopReason: "aborted" });
  }, { signal: controller.signal, onInvalid() { assert.fail("must not use stale extension APIs"); } }), { name: "AbortError" });
  await assert.rejects(retrySummaryOutput(async () => response("", { stopReason: "error", errorMessage: "unauthorized" }),
    { onInvalid() { assert.fail("transport errors are not output retries"); } }), /unauthorized/);
});

test("custom threshold is applied and only visible text is returned", async () => {
  let calls = 0;
  const result = await retrySummaryOutput(async () => response(`<think>internal</think>${"x".repeat(++calls + 50)}`),
    { minChars: 52, maxRetries: 1 });
  assert.equal(result.summary, "x".repeat(52));
  assert.equal(result.outputRetries, 1);
});
