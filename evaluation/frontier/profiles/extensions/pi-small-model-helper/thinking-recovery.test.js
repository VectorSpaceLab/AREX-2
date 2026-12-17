import assert from "node:assert/strict";
import test from "node:test";
import { THINKING_RECOVERY, closeThinking, normalizeThinkingHistory, thinkingRecoveryRequest } from "./thinking-recovery.js";

const source = (timestamp = 1) => ({ role: "assistant", timestamp, stopReason: "length",
  content: [{ type: "thinking", thinking: "saved reasoning" }] });
const control = (timestamp = 1) => ({ role: "custom", customType: THINKING_RECOVERY, content: [], display: false,
  details: { version: 1, sourceTimestamp: timestamp } });
const reply = (content = [{ type: "text", text: "answer" }]) => ({ role: "assistant", timestamp: 2, stopReason: "stop", content });

test("durable recovery normalization joins text without a new assistant boundary, and is replayable and immutable", () => {
  const history = [{ role: "user", content: "task" }, source(), control(), reply(), { role: "user", content: "next task" }];
  const original = structuredClone(history);
  const normalized = normalizeThinkingHistory(history);
  assert.equal(normalized.length, 3);
  assert.deepEqual(normalized[1].content, [{ type: "text", text: "<think>\nsaved reasoning\n</think>\nanswer" }]);
  assert.deepEqual(history, original);
  assert.deepEqual(normalizeThinkingHistory(JSON.parse(JSON.stringify(history))), normalized);
  assert.deepEqual(normalizeThinkingHistory(normalized), normalized);
});

test("recovery retains native tool IDs and arguments, and never merges across a tool or user boundary", () => {
  const call = { type: "toolCall", id: "call_1", name: "bash", arguments: { command: "pwd" } };
  const tool = { role: "toolResult", toolCallId: "call_1", content: [{ type: "text", text: "/tmp" }] };
  const normalized = normalizeThinkingHistory([source(), control(), reply([call]), tool, reply()]);
  assert.equal(normalized.length, 3);
  assert.deepEqual(normalized[0].content[1], call);
  assert.equal(normalized[1], tool);
  const interrupted = normalizeThinkingHistory([source(), control(), { role: "user", content: "changed task" }, reply()]);
  assert.equal(interrupted.length, 3);
  assert.equal(interrupted[2].content[0].text, "answer");
});

test("orphaned, mismatched and rolled-back controls never restore removed reasoning or alter another assistant", () => {
  const other = { role: "custom", customType: "another-extension", content: "keep" };
  assert.deepEqual(normalizeThinkingHistory([control(), reply(), other]), [reply(), other]);
  assert.deepEqual(normalizeThinkingHistory([source(3), control(), reply()]), [source(3), reply()]);
  assert.deepEqual(normalizeThinkingHistory([source(), reply()]), [source(), reply()]);
  for (const stopReason of ["error", "aborted"]) {
    const failed = { ...reply(), stopReason };
    const normalized = normalizeThinkingHistory([source(), control(), failed]);
    assert.equal(normalized.length, 2);
    assert.equal(normalized[1], failed);
  }
});

test("separate recoveries retain their own reasoning and close literal think tags only once", () => {
  const history = [source(), control(), reply(), { role: "user", content: "next" }, source(3), control(3), reply()];
  const normalized = normalizeThinkingHistory(history);
  assert.equal(normalized.length, 3);
  assert.equal(normalized[0].content[0].text, normalized[2].content[0].text);
  assert.equal(closeThinking("<think>done</think>"), "<think>done</think>");
  assert.equal(closeThinking("<think>partial"), "<think>partial\n</think>\n");
});

test("recovery request requires the exact saved assistant and preserves existing options", () => {
  const trace = "<think>partial";
  const payload = { messages: [{ role: "assistant", content: closeThinking(trace) }],
    max_tokens: 8192, chat_template_kwargs: { custom: true } };
  const result = thinkingRecoveryRequest(payload, trace);
  assert.equal(result.messages, payload.messages);
  assert.equal(result.max_tokens, 8192);
  assert.deepEqual(result.chat_template_kwargs, { custom: true, enable_thinking: false, preserve_thinking: true });
  assert.equal(result.continue_final_message, true);
  assert.equal(payload.continue_final_message, undefined);
  assert.throws(() => thinkingRecoveryRequest({ messages: [{ role: "user", content: "other" }] }, trace), /saved assistant/);
});
