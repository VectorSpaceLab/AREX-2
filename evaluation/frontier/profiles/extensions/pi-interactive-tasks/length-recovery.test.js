import assert from "node:assert/strict";
import test from "node:test";
import { once } from "node:events";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sdk } from "../test-support/sdk.js";
import { submissionConfig } from "../test-support/submission-fixture.js";

const interactive = sdk ? (await import("./index.js")).default : undefined;

for (const scenario of ["summary stream failure", "native retry exhausted", "native compaction disabled"]) {
  test(`real Pi session: length recovery stays native (${scenario})`, {
    skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT to a Pi checkout", timeout: 20000,
  }, async (t) => {
    const cwd = mkdtempSync(join(tmpdir(), "pi-native-length-"));
    t.after(() => rmSync(cwd, { recursive: true, force: true }));
    mkdirSync(join(cwd, ".pi"));
    writeFileSync(join(cwd, ".pi", "interactive-tasks.json"), JSON.stringify(submissionConfig));
    // This suite checks the unmodified native recovery; summary-retry.session.test
    // separately exercises the helper's guarded path, including overflow.
    writeFileSync(join(cwd, ".pi", "small-model-helper.json"), JSON.stringify({ features: { thinkingBudget: false, summaryRetry: false } }));

    const requests = [];
    let compacting = false, solverCalls = 0, summaryCalls = 0;
    const server = createServer(async (req, res) => {
      let body = "";
      for await (const chunk of req) body += chunk;
      requests.push(JSON.parse(body));
      const index = requests.length;
      const summaryRequest = compacting;
      if (summaryRequest) summaryCalls++;
      else solverCalls++;
      res.writeHead(200, { "content-type": "text/event-stream" });
      const send = (delta, finish_reason) => res.write(`data: ${JSON.stringify({
        id: `length-${index}`, object: "chat.completion.chunk", created: 1, model: "local-test",
        choices: [{ index: 0, delta, finish_reason }],
      })}\n\n`);
      send({ role: "assistant", content: summaryRequest ? "Compacted working context." : "Truncated output." }, null);
      if (!summaryRequest || scenario !== "summary stream failure") send({}, summaryRequest ? "stop" : "length");
      res.end("data: [DONE]\n\n");
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    t.after(() => { server.closeAllConnections(); server.close(); });

    const modelRuntime = await sdk.ModelRuntime.create({ modelsPath: null, authPath: join(cwd, "test-auth.json"), refreshOnCreate: false });
    modelRuntime.registerProvider("length-test", {
      baseUrl: `http://127.0.0.1:${server.address().port}/v1`, api: "openai-completions", apiKey: "local-test",
      models: [{ id: "local-test", name: "Local test", reasoning: false, input: ["text"], contextWindow: 32768, maxTokens: 8192,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
    });
    const settingsManager = sdk.SettingsManager.inMemory({
      compaction: { enabled: scenario !== "native compaction disabled", reserveTokens: 1024, keepRecentTokens: 64 },
      retry: { enabled: false },
    });
    const resourceLoader = new sdk.DefaultResourceLoader({ cwd, agentDir: join(cwd, "agent"), settingsManager,
      noExtensions: true, noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
      extensionFactories: [interactive, (pi) => {
        // Pi timestamps the assistant at request start. Separate it from the
        // compaction timestamp so its stale-message guard does not skip the retry.
        pi.on("session_compact", async () => new Promise((resolve) => setTimeout(resolve, 5)));
      }],
    });
    await resourceLoader.reload();
    const sessionManager = sdk.SessionManager.inMemory(cwd);
    for (let index = 0; index < 3; index++) {
      const timestamp = Date.now() - 10000 + index * 2;
      sessionManager.appendMessage({ role: "user", content: [{ type: "text", text: "Earlier task context. ".repeat(160) }], timestamp });
      sessionManager.appendMessage({ role: "assistant", content: [{ type: "text", text: "Earlier work. ".repeat(160) }],
        api: "openai-completions", provider: "length-test", model: "local-test", stopReason: "stop", timestamp: timestamp + 1,
        usage: { input: 2000, output: 200, cacheRead: 0, cacheWrite: 0, totalTokens: 2200,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
      });
    }
    const { session } = await sdk.createAgentSession({ cwd, agentDir: join(cwd, "agent"), resourceLoader, modelRuntime,
      model: modelRuntime.getModel("length-test", "local-test"), sessionManager, settingsManager, tools: [], thinkingLevel: "off",
    });
    t.after(() => session.dispose());
    const errors = [], events = [];
    await session.bindExtensions({ mode: "print", onError: (error) => errors.push(error) });
    session.subscribe((event) => {
      events.push(event);
      if (event.type === "compaction_start") compacting = true;
      if (event.type === "compaction_end") compacting = false;
    });

    await session.prompt("Continue the task; a submission is still required.");
    assert.equal(session.isCompacting, false, "no fire-and-forget compaction may outlive prompt()");
    // Match print mode teardown; a late extension callback would throw an unhandled rejection.
    session.dispose();
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.deepEqual(errors, []);
    assert.equal(solverCalls, scenario === "native retry exhausted" ? 2 : 1);
    assert.equal(summaryCalls, scenario === "native compaction disabled" ? 0 : scenario === "summary stream failure" ? 1 : 2);
    assert.equal(requests.length, solverCalls + summaryCalls);
    assert.deepEqual(events.filter((event) => event.type === "compaction_start").map((event) => event.reason),
      scenario === "native compaction disabled" ? [] : ["overflow"]);
    assert.equal(events.filter((event) => event.type === "agent_settled").length, 1);
    assert.ok(!sessionManager.getEntries().some((entry) => entry.customType?.startsWith("harbor-submit-score-plateau-require-submit-compaction")));
    assert.ok(!sessionManager.getEntries().some((entry) => entry.customType === "harbor-submit-score-plateau-require-submit-continuation"));
    if (scenario === "summary stream failure") {
      assert.ok(events.some((event) => event.type === "compaction_end" &&
        event.errorMessage?.includes("Summarization failed: Stream ended without finish_reason")));
    } else if (scenario === "native retry exhausted") {
      assert.ok(events.some((event) => event.type === "compaction_end" &&
        event.errorMessage?.includes("Truncated response recovery failed after one compact-and-retry attempt")),
      JSON.stringify(events.filter((event) => event.type === "compaction_end")));
    }
  });
}
