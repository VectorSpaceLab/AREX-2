import assert from "node:assert/strict";
import test from "node:test";
import { createServer } from "node:http";
import { once } from "node:events";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sdk } from "../test-support/sdk.js";
import { THINKING_RECOVERY } from "./thinking-recovery.js";
import { submissionConfig } from "../test-support/submission-fixture.js";

// Install the SDK resolver before importing helper's native summary APIs.
const helper = sdk ? (await import("./index.js")).default : undefined;

test("real Pi session: length-truncated reasoning -> closed think prefill -> recovered native tool execution", {
  skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT to a Pi checkout", timeout: 20000,
}, async (t) => {
  const cwd = mkdtempSync(join(tmpdir(), "pi-helper-session-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  mkdirSync(join(cwd, ".pi"));
  writeFileSync(join(cwd, ".pi", "small-model-helper.json"), JSON.stringify({
    features: { thinkingBudget: true, textToolRecovery: true, argumentRepair: true },
    thinkingBudget: { maxTokens: 16, maxRetries: 1 },
  }));
  const requests = [];
  let forceLength = false;
  let corruptRecovery = false;
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    requests.push(JSON.parse(body));
    const index = requests.length;
    const truncated = index === 1 || forceLength;
    forceLength = false;
    const delta = truncated ? { reasoning_content: "keep this partial reasoning" }
      : index === 2 ? { content: '<tool_call>{"name":"bash","arguments":{"command":"printf helper-e2e"}}</tool_call>' }
        : { content: "finished" };
    res.writeHead(200, { "content-type": "text/event-stream" });
    const chunk = (delta, finish_reason) => ({ id: `chat-${index}`, object: "chat.completion.chunk", created: 1, model: "local-test", choices: [{ index: 0, delta, finish_reason }] });
    res.write(`data: ${JSON.stringify(chunk({ role: "assistant", ...delta }, null))}\n\n`);
    res.write(`data: ${JSON.stringify({ ...chunk({}, truncated ? "length" : "stop"),
      usage: { prompt_tokens: 100, completion_tokens: truncated ? 17 : 5, total_tokens: truncated ? 117 : 105 },
    })}\n\n`);
    res.end("data: [DONE]\n\n");
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => { server.closeAllConnections(); server.close(); });
  const modelRuntime = await sdk.ModelRuntime.create({ modelsPath: null, authPath: join(cwd, "test-auth.json"), refreshOnCreate: false });
  modelRuntime.registerProvider("helper-test", {
    baseUrl: `http://127.0.0.1:${server.address().port}/v1`, api: "openai-completions", apiKey: "local-test",
    models: [{ id: "local-test", name: "Local test", reasoning: true, input: ["text"], contextWindow: 32768, maxTokens: 8192,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
  });
  const settingsManager = sdk.SettingsManager.inMemory({ compaction: { enabled: false }, retry: { enabled: false } });
  const resourceLoader = new sdk.DefaultResourceLoader({ cwd, agentDir: join(cwd, "agent"), settingsManager,
    noExtensions: true, noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
    extensionFactories: [helper, (pi) => {
      pi.on("context", (event) => {
        if (corruptRecovery && event.messages.at(-1)?.role === "assistant") {
          return { messages: event.messages.slice(0, -1) };
        }
      });
    }],
  });
  await resourceLoader.reload();
  const { session, extensionsResult } = await sdk.createAgentSession({ cwd, agentDir: join(cwd, "agent"),
    resourceLoader, modelRuntime, model: modelRuntime.getModel("helper-test", "local-test"),
    sessionManager: sdk.SessionManager.inMemory(cwd), settingsManager, thinkingLevel: "medium", tools: ["bash"],
  });
  t.after(() => session.dispose());
  assert.deepEqual(extensionsResult.errors, []);
  const errors = [];
  await session.bindExtensions({ mode: "print", onError: (error) => errors.push(error) });
  await session.prompt("Use a tool to print helper-e2e, then finish.");
  assert.deepEqual(errors, []);
  assert.equal(requests.length, 3);
  assert.equal(requests[0].max_tokens ?? requests[0].max_completion_tokens, 16);
  const retry = requests[1];
  assert.equal(retry.messages.at(-1).role, "assistant");
  assert.equal(retry.messages.at(-1).content, "<think>\nkeep this partial reasoning\n</think>\n");
  assert.equal(retry.continue_final_message, true);
  assert.equal(retry.chat_template_kwargs.enable_thinking, false);
  assert.notEqual(retry.max_tokens ?? retry.max_completion_tokens, 16);
  const afterTool = requests[2];
  const continued = afterTool.messages.find((message) => message.role === "assistant");
  assert.equal(continued.content, retry.messages.at(-1).content);
  assert.equal(continued.tool_calls.length, 1);
  assert.deepEqual(afterTool.messages.slice(0, retry.messages.length - 1), retry.messages.slice(0, -1));
  assert.equal(afterTool.messages.filter((message) => message.role === "user").length, 1);
  assert.equal(afterTool.continue_final_message, undefined);
  assert.equal(afterTool.chat_template_kwargs.preserve_thinking, true);
  assert.equal(afterTool.max_tokens ?? afterTool.max_completion_tokens, 16);
  await session.prompt("Confirm completion without tools.");
  assert.equal(requests.length, 4);
  assert.deepEqual(requests[3].messages.slice(0, afterTool.messages.length), afterTool.messages);
  assert.equal(requests[3].messages.filter((message) => message.role === "user").length, 2);
  assert.ok(requests.every((request) => !JSON.stringify(request).includes("The reasoning budget was exhausted")));
  const messages = session.sessionManager.getEntries().filter((entry) => entry.type === "message").map((entry) => entry.message);
  assert.equal(messages.filter((message) => message.role === "user").length, 2);
  const controls = session.sessionManager.getEntries().filter((entry) => entry.customType === THINKING_RECOVERY);
  assert.equal(controls.length, 1);
  assert.deepEqual(controls[0].content, []);
  assert.equal(controls[0].display, false);
  assert.ok(messages.some((message) => message.content?.some?.((part) => part.type === "thinking" && part.thinking === "keep this partial reasoning")));
  assert.ok(messages.some((message) => message.role === "toolResult" && message.content.some((part) => part.text?.includes("helper-e2e"))));
  assert.equal(session.thinkingLevel, "medium");

  await t.test("reload with budget disabled retains identical historical request prefix", async () => {
    writeFileSync(join(cwd, ".pi", "small-model-helper.json"), JSON.stringify({ features: { thinkingBudget: false } }));
    await session.reload();
    await session.prompt("Confirm again after reload.");
    assert.deepEqual(errors, []);
    assert.equal(requests.length, 5);
    assert.deepEqual(requests[4].messages.slice(0, requests[3].messages.length), requests[3].messages);
    assert.equal(requests[4].messages.filter((message) => message.role === "user").length, 3);
    assert.equal(requests[4].chat_template_kwargs.preserve_thinking, true);
    assert.notEqual(requests[4].max_tokens ?? requests[4].max_completion_tokens, 16);
  });

  await t.test("a conflicting context hook aborts recovery without sending a fallback request", async () => {
    writeFileSync(join(cwd, ".pi", "small-model-helper.json"), JSON.stringify({
      features: { thinkingBudget: true }, thinkingBudget: { maxTokens: 16, maxRetries: 1 },
    }));
    await session.reload();
    forceLength = true;
    corruptRecovery = true;
    await session.prompt("Start another task.");
    assert.equal(requests.length, 6, "only the truncated request reaches the server; recovery is aborted");
    assert.equal(errors.length, 1);
    assert.match(errors[0].error, /saved assistant prefill/);
    assert.equal(session.thinkingLevel, "medium");
    assert.ok(session.sessionManager.getEntries().some((entry) => entry.customType === "small-model-helper-thinking-prefill-skipped"));
  });
});

test("real Pi session: manual artifact pauses before the next request and human feedback resumes", {
  skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT to a Pi checkout", timeout: 20000,
}, async (t) => {
  const interactive = (await import("../pi-interactive-tasks/index.js")).default;
  const cwd = mkdtempSync(join(tmpdir(), "pi-manual-session-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  mkdirSync(join(cwd, ".pi"));
  writeFileSync(join(cwd, "solution.cpp"), "int main() {}\n");
  writeFileSync(join(cwd, ".pi", "interactive-tasks.json"), JSON.stringify({
    evaluation: { method: "manual" }, detection: { feedbackRegex: "points=(?<rawScore>\\d+)" },
  }));
  const requests = [];
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    requests.push(JSON.parse(body));
    const first = requests.length === 1;
    const delta = first ? { tool_calls: [{ index: 0, id: "call_handoff", type: "function", function: { name: "submit_artifact", arguments: '{"path":"solution.cpp"}' } }] } : { content: "Completed with the human's judge feedback." };
    res.writeHead(200, { "content-type": "text/event-stream" });
    for (const [part, finish] of [[{ role: "assistant", ...delta }, null], [{}, first ? "tool_calls" : "stop"]]) {
      res.write(`data: ${JSON.stringify({ id: "chat-manual", object: "chat.completion.chunk", created: 1, model: "local-test", choices: [{ index: 0, delta: part, finish_reason: finish }] })}\n\n`);
    }
    res.end("data: [DONE]\n\n");
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => { server.closeAllConnections(); server.close(); });
  const modelRuntime = await sdk.ModelRuntime.create({ modelsPath: null, authPath: join(cwd, "test-auth.json"), refreshOnCreate: false });
  modelRuntime.registerProvider("manual-test", {
    baseUrl: `http://127.0.0.1:${server.address().port}/v1`, api: "openai-completions", apiKey: "local-test",
    models: [{ id: "local-test", name: "Local test", reasoning: false, input: ["text"], contextWindow: 32768, maxTokens: 8192,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
  });
  const settingsManager = sdk.SettingsManager.inMemory({ compaction: { enabled: false }, retry: { enabled: false } });
  const resourceLoader = new sdk.DefaultResourceLoader({ cwd, agentDir: join(cwd, "agent"), settingsManager,
    noExtensions: true, noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
    extensionFactories: [interactive],
  });
  await resourceLoader.reload();
  const { session } = await sdk.createAgentSession({ cwd, agentDir: join(cwd, "agent"), resourceLoader, modelRuntime,
    model: modelRuntime.getModel("manual-test", "local-test"), sessionManager: sdk.SessionManager.inMemory(cwd), settingsManager,
  });
  t.after(() => session.dispose());
  const errors = [];
  await session.bindExtensions({ mode: "print", onError: (error) => errors.push(error) });
  await session.prompt("Hand off solution.cpp for human submission.");
  assert.deepEqual(errors, []);
  assert.equal(requests.length, 1, "handoff must stop without another model request");
  assert.ok(session.sessionManager.getEntries().some((entry) => entry.customType === "harbor-submit-score-plateau-evaluation-pending"));
  const started = new Promise((resolve) => {
    const unsubscribe = session.subscribe((event) => {
      if (event.type === "agent_start") { unsubscribe(); resolve(); }
    });
  });
  await session.prompt("/submit-feedback points=95");
  await started;
  await session.waitForIdle();
  assert.deepEqual(errors, []);
  assert.equal(requests.length, 2);
  assert.ok(requests[1].messages.some((message) => JSON.stringify(message.content).includes("points=95")));
  const record = session.sessionManager.getEntries().find((entry) => entry.customType === "harbor-submit-score-plateau-submission");
  assert.equal(record.data.rawScore, 95);
});

test("real Pi session: no-submit continuation closes reasoning before a native submission tool call", {
  skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT to a Pi checkout", timeout: 20000,
}, async (t) => {
  const interactive = (await import("../pi-interactive-tasks/index.js")).default;
  const cwd = mkdtempSync(join(tmpdir(), "pi-prefill-session-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  mkdirSync(join(cwd, ".pi"));
  writeFileSync(join(cwd, ".pi", "interactive-tasks.json"), JSON.stringify(submissionConfig));
  writeFileSync(join(cwd, ".pi", "small-model-helper.json"), JSON.stringify({ features: { thinkingBudget: false } }));
  writeFileSync(join(cwd, "solution.cpp"), "int main() {}\n");
  writeFileSync(join(cwd, "submit.sh"), "printf '%s\\n' '[submit] status=AC score=1 (raw=100 / 100)'\n");
  const requests = [];
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    requests.push(JSON.parse(body));
    const index = requests.length;
    const delta = index === 1 ? { content: "<think>\nsaved unfinished reasoning" }
      : index === 2 ? { tool_calls: [{ index: 0, id: "call_submit", type: "function",
        function: { name: "bash", arguments: '{"command":"bash submit.sh solution.cpp"}' } }] }
        : { content: "Submitted successfully." };
    res.writeHead(200, { "content-type": "text/event-stream" });
    for (const [part, finish] of [[{ role: "assistant", ...delta }, null], [{}, index === 2 ? "tool_calls" : "stop"]]) {
      res.write(`data: ${JSON.stringify({ id: `chat-prefill-${index}`, object: "chat.completion.chunk", created: 1,
        model: "local-test", choices: [{ index: 0, delta: part, finish_reason: finish }] })}\n\n`);
    }
    res.end("data: [DONE]\n\n");
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => { server.closeAllConnections(); server.close(); });
  const modelRuntime = await sdk.ModelRuntime.create({ modelsPath: null, authPath: join(cwd, "test-auth.json"), refreshOnCreate: false });
  modelRuntime.registerProvider("prefill-test", {
    baseUrl: `http://127.0.0.1:${server.address().port}/v1`, api: "openai-completions", apiKey: "local-test",
    models: [{ id: "local-test", name: "Local test", reasoning: true, input: ["text"], contextWindow: 32768, maxTokens: 8192,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
  });
  const settingsManager = sdk.SettingsManager.inMemory({ compaction: { enabled: false }, retry: { enabled: false } });
  const resourceLoader = new sdk.DefaultResourceLoader({ cwd, agentDir: join(cwd, "agent"), settingsManager,
    noExtensions: true, noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
    extensionFactories: [interactive],
  });
  await resourceLoader.reload();
  const { session } = await sdk.createAgentSession({ cwd, agentDir: join(cwd, "agent"), resourceLoader, modelRuntime,
    model: modelRuntime.getModel("prefill-test", "local-test"), sessionManager: sdk.SessionManager.inMemory(cwd),
    settingsManager, thinkingLevel: "medium", tools: ["bash"],
  });
  t.after(() => session.dispose());
  const errors = [];
  await session.bindExtensions({ mode: "print", onError: (error) => errors.push(error) });
  await session.prompt("Finish the solution and submit it using bash submit.sh solution.cpp.");
  assert.deepEqual(errors, []);
  assert.equal(requests.length, 3);
  assert.equal(requests[1].messages.at(-1).role, "assistant");
  assert.equal(requests[1].messages.at(-1).content, "<think>\nsaved unfinished reasoning\n</think>\n<tool_call>");
  assert.equal(requests[1].chat_template_kwargs.enable_thinking, false);
  const entries = session.sessionManager.getEntries();
  assert.ok(entries.some((entry) => entry.message?.content?.some?.((part) => part.type === "text" && part.text === "<think>\nsaved unfinished reasoning")));
  assert.equal(entries.find((entry) => entry.customType === "harbor-submit-score-plateau-require-submit-request").data.closedThinking, true);
  assert.equal(entries.find((entry) => entry.customType === "harbor-submit-score-plateau-submission").data.rawScore, 100);
  assert.equal(session.thinkingLevel, "medium");
});
