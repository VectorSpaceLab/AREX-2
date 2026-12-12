import assert from "node:assert/strict";
import test from "node:test";
import { once } from "node:events";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sdk } from "../test-support/sdk.js";

const helper = sdk ? (await import("./index.js")).default : undefined;
const AUDIT = "small-model-helper-stream-error-compaction";

for (const scenario of ["auto compaction disabled", "auto compaction enabled", "summary fails", "large output budget"]) {
  test(`real Pi: second empty stream failure forces exactly one compaction (${scenario})`, {
    skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT", timeout: 20000,
  }, async (t) => {
    const cwd = mkdtempSync(join(tmpdir(), "pi-stream-compaction-"));
    t.after(() => rmSync(cwd, { recursive: true, force: true }));
    mkdirSync(join(cwd, ".pi"));
    const config = {
      compaction: { enabled: scenario === "auto compaction enabled", reserveTokens: 512, keepRecentTokens: 64 },
      retry: { enabled: true, maxRetries: 5, baseDelayMs: 1 },
      "small-model-helper": { summaryRetry: { maxRetries: 0 },
        features: { thinkingBudget: scenario === "large output budget" }, thinkingBudget: { maxTokens: 65536 } },
    };
    writeFileSync(join(cwd, ".pi", "settings.json"), JSON.stringify(config));
    const events = [], requests = [], errors = [];
    let compacting = false, solverCalls = 0, summaryCalls = 0;
    const server = createServer(async (req, res) => {
      let body = "";
      for await (const chunk of req) body += chunk;
      requests.push({ compacting, body: JSON.parse(body) });
      if (compacting) summaryCalls++;
      else solverCalls++;
      res.writeHead(200, { "content-type": "text/event-stream" });
      const send = (delta, finish_reason, usage) => res.write(`data: ${JSON.stringify({
        id: "stream-error-test", object: "chat.completion.chunk", created: 1, model: "local-test",
        choices: [{ index: 0, delta, finish_reason }], ...(usage ? { usage } : {}),
      })}\n\n`);
      if (!compacting && [2, 3].includes(solverCalls)) {
        // Real provider parsing must produce empty content and entirely zero usage.
        send({ role: "assistant" }, null);
      } else {
        const delta = compacting ? { content: "s".repeat(scenario === "summary fails" ? 49 : 200) }
          : solverCalls === 1 ? { tool_calls: [{ index: 0, id: "large-tool", type: "function",
            function: { name: "large_result", arguments: "{}" } }] }
            : { content: "Task completed after compaction." };
        send({ role: "assistant", ...delta }, null);
        send({}, delta.tool_calls ? "tool_calls" : "stop", {
          prompt_tokens: !compacting && solverCalls === 1 ? (scenario === "large output budget" ? 194304 : 27000) : 1000,
          completion_tokens: !compacting && solverCalls === 1 && scenario === "large output budget" ? 201 : 100,
          total_tokens: !compacting && solverCalls === 1 ? (scenario === "large output budget" ? 194505 : 27100) : 1100,
        });
      }
      res.end("data: [DONE]\n\n");
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    t.after(() => { server.closeAllConnections(); server.close(); });
    const modelRuntime = await sdk.ModelRuntime.create({ modelsPath: null, authPath: join(cwd, "auth.json"), refreshOnCreate: false });
    modelRuntime.registerProvider("stream-test", { baseUrl: `http://127.0.0.1:${server.address().port}/v1`,
      api: "openai-completions", apiKey: "local-test", models: [{ id: "local-test", name: "Local test",
        reasoning: scenario === "large output budget", input: ["text"],
        contextWindow: scenario === "large output budget" ? 262144 : 32768,
        maxTokens: scenario === "large output budget" ? 131072 : 8192,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }] });
    const settingsManager = sdk.SettingsManager.inMemory(config);
    const loader = new sdk.DefaultResourceLoader({ cwd, agentDir: join(cwd, "agent"), settingsManager,
      noExtensions: true, noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
      extensionFactories: [helper, (pi) => {
        pi.registerTool({ name: "large_result", label: "Large result", description: "Return a large tool result",
          parameters: { type: "object", properties: {} },
          execute: async () => ({ content: [{ type: "text", text: "x".repeat(scenario === "large output budget" ? 51123 : 16384) }], details: {} }),
        });
      }] });
    await loader.reload();
    const manager = sdk.SessionManager.inMemory(cwd);
    for (let i = 0; i < 3; i++) {
      manager.appendMessage({ role: "user", content: [{ type: "text", text: "Prior task details. ".repeat(100) }], timestamp: i });
      manager.appendMessage({ role: "assistant", content: [{ type: "text", text: "Prior progress. ".repeat(100) }],
        api: "openai-completions", provider: "stream-test", model: "local-test", stopReason: "stop", timestamp: i,
        usage: { input: 1000, output: 100, cacheRead: 0, cacheWrite: 0, totalTokens: 1100,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } });
    }
    const { session } = await sdk.createAgentSession({ cwd, agentDir: join(cwd, "agent"), resourceLoader: loader,
      modelRuntime, model: modelRuntime.getModel("stream-test", "local-test"), sessionManager: manager, settingsManager,
      thinkingLevel: scenario === "large output budget" ? "medium" : "off" });
    t.after(() => session.dispose());
    session.subscribe((event) => {
      events.push(event);
      if (event.type === "compaction_start") compacting = true;
      if (event.type === "compaction_end") compacting = false;
    });
    await session.bindExtensions({ mode: "print", onError: (error) => errors.push(error) });
    await session.prompt("Call large_result, then complete the task.");
    await session.waitForIdle();
    assert.deepEqual(errors, []);
    assert.equal(events.filter((event) => event.type === "auto_retry_start").length, 1,
      `only the first failure uses native retry, despite a retry budget of five: ${JSON.stringify({
        budgets: requests.map(({ body }) => body.max_tokens ?? body.max_completion_tokens),
        matches: manager.getEntries().filter((entry) => entry.customType === `${AUDIT}-match`).map((entry) => entry.data),
      })}`);
    assert.equal(events.filter((event) => event.type === "compaction_start").length, 1);
    assert.equal(events.find((event) => event.type === "compaction_start").reason, "manual");
    const entries = manager.getEntries();
    const audit = (suffix) => entries.filter((entry) => entry.customType === `${AUDIT}-${suffix}`);
    assert.equal(audit("match").length, 2);
    assert.equal(audit("request").length, 1);
    assert.equal(audit("request")[0].data.failures, 2);
    assert.equal(audit("request")[0].data.usage.totalTokens, 0);
    if (scenario === "large output budget") {
      assert.equal(audit("request")[0].data.outputTokenBudget, requests[2].body.max_tokens ?? requests[2].body.max_completion_tokens,
        "uses the actual request budget, including Pi's dynamic context/output cap");
      assert.ok(audit("request")[0].data.outputTokenBudget <= 65536);
      assert.equal(audit("request")[0].data.contextTokens, 207286);
    }
    assert.equal(requests[3].compacting, true, "the request immediately after the second failure is a summary");
    assert.ok(summaryCalls > 0);
    if (scenario === "summary fails") {
      assert.equal(audit("failed").length, 1);
      assert.equal(solverCalls, 3, "failed compaction cannot continue or start another recovery");
      assert.equal(entries.filter((entry) => entry.type === "compaction").length, 0);
    } else {
      assert.equal(audit("complete").length, 1);
      assert.equal(entries.filter((entry) => entry.type === "compaction").length, 1);
      assert.equal(solverCalls, 4);
      assert.equal(entries.filter((entry) => entry.customType === "compaction-continuation").length, 1);
      assert.ok(requests.at(-1).body.messages.some((message) => JSON.stringify(message.content).includes("s".repeat(200))));
    }
  });
}
