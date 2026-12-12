import assert from "node:assert/strict";
import test from "node:test";
import { once } from "node:events";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sdk } from "../test-support/sdk.js";
import { submissionConfig } from "../test-support/submission-fixture.js";

const interactive = sdk ? (await import("../pi-interactive-tasks/index.js")).default : undefined;
const valid = "文".repeat(50);
const usage = { input: 2000, output: 200, cacheRead: 0, cacheWrite: 0, totalTokens: 2200,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };

for (const kind of ["manual", "branch", "overflow", "overflow exhausted", "overflow stream error", "manual aborted"]) {
  test(`real Pi: awaited summary output retries (${kind})`, {
    skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT", timeout: 20000,
  }, async (t) => {
    const cwd = mkdtempSync(join(tmpdir(), "pi-summary-retry-"));
    t.after(() => rmSync(cwd, { recursive: true, force: true }));
    mkdirSync(join(cwd, ".pi"));
    const config = { compaction: { enabled: true, reserveTokens: 1024, keepRecentTokens: 64 },
      retry: { enabled: false }, "small-model-helper": { features: { thinkingBudget: false } },
      "interactive-tasks": { ...submissionConfig, features: { ...submissionConfig.features, requireSubmit: false } } };
    writeFileSync(join(cwd, ".pi", "settings.json"), JSON.stringify(config));
    const requests = [], events = [], errors = [];
    let compacting = false, solverCalls = 0, summaryCalls = 0, session;
    const server = createServer(async (req, res) => {
      let body = "";
      for await (const chunk of req) body += chunk;
      const isSolver = kind.startsWith("overflow") && !compacting;
      requests.push({ isSolver, body: JSON.parse(body) });
      if (isSolver) solverCalls++;
      else summaryCalls++;
      if (kind === "manual aborted") {
        // Simulate print-mode teardown while generation is outstanding.
        session.dispose();
        res.destroy();
        return;
      }
      const delta = isSolver ? { content: "Solver answer" }
        : summaryCalls === 1 || kind === "overflow exhausted" ? { content: "文".repeat(49) }
          : summaryCalls === 2 ? { tool_calls: [{ index: 0, id: "no-execute", type: "function",
            function: { name: "bash", arguments: '{"command":"touch SHOULD_NOT_EXIST"}' } }] }
            : { content: valid };
      const finish = isSolver ? (solverCalls === 1 ? "length" : "stop") : delta.tool_calls ? "tool_calls" : "stop";
      res.writeHead(200, { "content-type": "text/event-stream" });
      const send = (delta, finish_reason) => res.write(`data: ${JSON.stringify({
        id: "summary-test", object: "chat.completion.chunk", created: 1, model: "local-test",
        choices: [{ index: 0, delta, finish_reason }],
      })}\n\n`);
      send({ role: "assistant", ...delta }, null);
      if (isSolver || kind !== "overflow stream error") send({}, finish);
      res.end("data: [DONE]\n\n");
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    t.after(() => { server.closeAllConnections(); server.close(); });
    const modelRuntime = await sdk.ModelRuntime.create({ modelsPath: null, authPath: join(cwd, "auth.json"), refreshOnCreate: false });
    modelRuntime.registerProvider("summary-test", { baseUrl: `http://127.0.0.1:${server.address().port}/v1`,
      api: "openai-completions", apiKey: "local-test", models: [{ id: "local-test", name: "Local test",
        reasoning: false, input: ["text"], contextWindow: 32768, maxTokens: 8192,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }] });
    const settingsManager = sdk.SettingsManager.inMemory(config);
    const loader = new sdk.DefaultResourceLoader({ cwd, agentDir: join(cwd, "agent"), settingsManager,
      noExtensions: true, noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
      extensionFactories: [interactive, (pi) => {
        pi.on("session_compact", async () => new Promise((resolve) => setTimeout(resolve, 5)));
      }] });
    await loader.reload();
    const manager = sdk.SessionManager.inMemory(cwd);
    let target;
    for (let i = 0; i < 3; i++) {
      const timestamp = Date.now() - 10000 + i * 2;
      const id = manager.appendMessage({ role: "user", content: [{ type: "text", text: "Task context. ".repeat(160) }], timestamp });
      target ??= id;
      manager.appendMessage({ role: "assistant", content: [{ type: "text", text: "Earlier work. ".repeat(160) }],
        api: "openai-completions", provider: "summary-test", model: "local-test", stopReason: "stop", timestamp: timestamp + 1, usage });
    }
    ({ session } = await sdk.createAgentSession({ cwd, agentDir: join(cwd, "agent"), resourceLoader: loader, modelRuntime,
      model: modelRuntime.getModel("summary-test", "local-test"), sessionManager: manager, settingsManager,
      thinkingLevel: "off", tools: ["read", "bash", "edit", "write"] }));
    t.after(() => session.dispose());
    await session.bindExtensions({ mode: "print", onError: (error) => errors.push(error) });
    session.subscribe((event) => {
      events.push(event);
      if (event.type === "compaction_start") compacting = true;
      if (event.type === "compaction_end") compacting = false;
    });
    if (kind.startsWith("overflow")) await session.prompt("Continue solving.");
    else if (kind === "branch") await session.navigateTree(target, { summarize: true });
    else if (kind === "manual aborted") await assert.rejects(session.compact(), /cancel|abort/i);
    else await session.compact();
    assert.equal(session.isCompacting, false);
    session.dispose();
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.deepEqual(errors, []);
    assert.equal(events.filter((event) => event.type === "tool_execution_start").length, 0);
    const starts = events.filter((event) => event.type === "compaction_start");
    assert.deepEqual(starts.map((event) => event.reason), kind === "branch" ? [] : [kind.startsWith("overflow") ? "overflow" : "manual"]);
    const audits = manager.getEntries().filter((entry) => entry.customType === "small-model-helper-summary-invalid-output");
    const failures = manager.getEntries().filter((entry) => entry.customType === "small-model-helper-summary-failed");
    const summaries = manager.getEntries().filter((entry) => ["compaction", "branch_summary"].includes(entry.type));
    if (kind === "overflow exhausted" || kind === "overflow stream error" || kind === "manual aborted") {
      assert.equal(summaryCalls, kind === "overflow exhausted" ? 4 : 1);
      assert.equal(solverCalls, kind === "manual aborted" ? 0 : 1);
      assert.equal(summaries.length, 0, "failed output is never persisted as a checkpoint");
      assert.equal(audits.length, kind === "overflow exhausted" ? 4 : 0);
      assert.equal(failures.length, kind === "manual aborted" ? 0 : 1);
      if (kind === "overflow stream error") assert.match(failures[0].data.error, /Stream ended without finish_reason/);
      if (kind === "overflow exhausted") assert.equal(audits.at(-1).data.willRetry, false);
    } else {
      assert.equal(failures.length, 0);
      assert.equal(audits.length, 2);
      assert.equal(audits[0].data.bodyChars, 49);
      assert.equal(audits[0].data.minChars, 50);
      assert.equal(audits[1].data.reason, "attempted to call a tool");
      assert.equal(solverCalls, kind === "overflow" ? 2 : 0);
      assert.equal(summaries.length, 1, "one compaction or branch summary, not one per generation attempt");
      assert.ok(summaries[0].summary.includes(valid));
      const summaryRequests = requests.filter((request) => !request.isSolver).map((request) => request.body);
      assert.deepEqual(summaryRequests[0], summaryRequests[1]);
      assert.deepEqual(summaryRequests[0], summaryRequests[2]);
      assert.ok(!JSON.stringify(summaryRequests).includes("SHOULD_NOT_EXIST"), "invalid attempts are never appended to requests");
    }
    assert.ok(!manager.getEntries().some((entry) => entry.customType?.startsWith("harbor-submit-score-plateau-require-submit-compaction")));
  });
}
