import assert from "node:assert/strict";
import test from "node:test";
import { streamSimpleCompat } from "./summary-stream.js";

const model = { api: "openai-completions", provider: "test", id: "test" };
const context = { systemPrompt: "Summarize", messages: [] };
const options = { apiKey: "test-key", maxTokens: 1024 };

test("summary streaming prefers the current ModelRegistry API", async () => {
  const expected = { result: async () => ({ stopReason: "stop" }) };
  const registry = {
    streamSimple(receivedModel, receivedContext, receivedOptions) {
      assert.equal(this, registry);
      assert.equal(receivedModel, model);
      assert.equal(receivedContext, context);
      assert.equal(receivedOptions, options);
      return expected;
    },
  };
  const actual = await streamSimpleCompat(registry, model, context, options,
    () => assert.fail("legacy stream must not load when ModelRegistry supports streamSimple"));
  assert.equal(actual, expected);
});

test("summary streaming falls back to the Pi 0.84.3 compat API", async () => {
  const expected = { result: async () => ({ stopReason: "stop" }) };
  let loads = 0;
  const actual = await streamSimpleCompat({}, model, context, options, async () => {
    loads++;
    return { streamSimple(receivedModel, receivedContext, receivedOptions) {
      assert.equal(receivedModel, model);
      assert.equal(receivedContext, context);
      assert.equal(receivedOptions, options);
      return expected;
    } };
  });
  assert.equal(loads, 1);
  assert.equal(actual, expected);
});

test("summary streaming reports an unsupported SDK clearly", async () => {
  await assert.rejects(streamSimpleCompat({}, model, context, options, async () => ({})),
    /neither modelRegistry\.streamSimple nor pi-ai\/compat streamSimple/);
});
