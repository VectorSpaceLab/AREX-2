import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

const stubModules = new Map([
  [
    "@earendil-works/pi-ai",
    `export const retryPolicies = [];
    export const uuidv7 = () => '00000000-0000-7000-8000-000000000000';
    export async function retryAssistantCall(produce, policy, signal, callbacks) {
      retryPolicies.push(policy);
      let attempt = 0;
      for (;;) {
        const response = await produce();
        if (response.stopReason !== "error") return response;
        if (attempt >= policy.maxRetries || !/429|rate.?limit|timed? out/i.test(response.errorMessage || "")) {
          return response;
        }
        attempt += 1;
        await callbacks?.onRetryScheduled?.(
          attempt,
          policy.maxRetries,
          policy.baseDelayMs * 2 ** (attempt - 1),
          response.errorMessage,
        );
        signal?.throwIfAborted?.();
      }
    }`,
  ],
  [
    "@earendil-works/pi-ai/compat",
    `export const completeCalls = [];
    let responses = [];
    export function setCompleteResponses(next) { responses = [...next]; }
    export async function complete(...args) {
      completeCalls.push(args);
      if (responses.length === 0) throw new Error("no stub response");
      return responses.shift();
    }`,
  ],
  [
    "@earendil-works/pi-coding-agent",
    `export function buildSessionContext(entries) {
      return {
        messages: entries
          .filter((entry) => entry.type === "message")
          .map((entry) => entry.message),
      };
    }
    export const convertToLlm = (messages) => messages;`,
  ],
]);

registerHooks({
  resolve(specifier, context, nextResolve) {
    const source = stubModules.get(specifier);
    if (source === undefined) return nextResolve(specifier, context);
    return {
      shortCircuit: true,
      url: `data:text/javascript,${encodeURIComponent(source)}`,
    };
  },
});

const {
  buildTrainingAlignedBranchSummaryContext,
  summarizeBranchForTraining,
} = await import(
  `${new URL("./core.js", import.meta.url).href}?contract-test`
);
const { retryPolicies } = await import("@earendil-works/pi-ai");
const { completeCalls, setCompleteResponses } = await import(
  "@earendil-works/pi-ai/compat"
);

test("branch summary request preserves multi-turn history plus one prompt", () => {
  const sourceThinking = "**Plan**\n\nstep <think>";
  const entries = [
    {
      type: "message",
      message: {
        role: "user",
        content: [{ type: "text", text: "problem <image>" }],
      },
    },
    {
      type: "message",
      message: {
        role: "assistant",
        content: [
          { type: "thinking", thinking: sourceThinking },
          { type: "text", text: "answer <video>" },
          { type: "toolCall", id: "call-1", name: "bash", arguments: {} },
        ],
      },
    },
    {
      type: "message",
      message: {
        role: "toolResult",
        toolCallId: "call-1",
        toolName: "bash",
        content: [{ type: "text", text: "result <audio>" }],
      },
    },
  ];
  const sessionManager = {
    getEntries: () => entries,
  };
  const pi = {
    getActiveTools: () => ["bash", "read"],
    getAllTools: () => [
      { name: "read", description: "Read", parameters: { type: "object" } },
      { name: "bash", description: "Run", parameters: { type: "object" } },
    ],
  };
  const ctx = {
    getSystemPrompt: () =>
      "coding system\n\n" +
      "Pi documentation (read only; use read):\n" +
      "- /docs/a\n" +
      "- /docs/b\n\n" +
      "Current working directory: /app\n\n",
  };

  const result = buildTrainingAlignedBranchSummaryContext(
    pi,
    ctx,
    sessionManager,
    "leaf-1",
    "summarize this branch",
    123,
  );

  assert.equal(result.context.systemPrompt, ctx.getSystemPrompt());
  assert.deepEqual(
    result.context.tools.map((tool) => tool.name),
    ["bash", "read"],
  );
  assert.equal(result.context.messages.length, 4);
  assert.equal(result.context.messages[0].content[0].text, "problem <image>");
  assert.equal(
    result.context.messages[1].content[0].thinking,
    sourceThinking,
  );
  assert.equal(
    result.context.messages[1].content[1].text,
    "answer <video>",
  );
  assert.equal(
    result.context.messages[2].content[0].text,
    "result <audio>",
  );
  assert.deepEqual(result.context.messages[3], {
    role: "user",
    content: [{ type: "text", text: result.context.messages[3].content[0].text }],
    timestamp: 123,
  });
  assert.match(result.context.messages[3].content[0].text, /^summarize this branch\n\n/);
  assert.match(result.context.messages[3].content[0].text, /Do not call tools/);
  assert.match(result.context.messages[3].content[0].text, /visible text response/);
  assert.equal(result.context.messages[0], entries[0].message);
  assert.equal(result.context.messages[1], entries[1].message);
  assert.equal(result.context.messages[2], entries[2].message);
  assert.equal(entries[1].message.content[0].thinking, sourceThinking);
});

test("a saved branch tool array bypasses live tool discovery and the full saved prefix is preserved", () => {
  const tools = [{ name: "read", description: "Exact branch tool", parameters: { type: "object",
    properties: { path: { type: "string", description: "Keep this schema verbatim" } }, required: ["path"] } }];
  const history = [{ role: "user", content: [{ type: "text", text: "untouched prefix" }] },
    { role: "assistant", content: [{ type: "text", text: "attempt" }] }];
  const result = buildTrainingAlignedBranchSummaryContext({
    getAllTools() { throw new Error("must not rediscover parent tools"); },
    getActiveTools() { throw new Error("must not replace branch tool order"); },
  }, { getSystemPrompt: () => "exact saved branch system" }, {}, "leaf", "summarize", 123,
  { tools, historyMessages: history });
  assert.equal(result.context.tools, tools);
  assert.equal(result.context.systemPrompt, "exact saved branch system");
  assert.equal(result.context.messages[0], history[0]);
  assert.equal(result.context.messages[1], history[1]);
  assert.equal(result.context.messages.length, history.length + 1);
  assert.equal(result.context.messages.at(-1).role, "user");
});

function summaryFixture(responses) {
  completeCalls.length = 0;
  retryPolicies.length = 0;
  setCompleteResponses(responses);
  const events = [];
  const controller = new AbortController();
  const entries = [{ type: "message", message: { role: "user", content: "original task" } }];
  const tools = [{ name: "bash", description: "Run bash", parameters: {
    type: "object", properties: { command: { type: "string" } }, required: ["command"],
  } }];
  const pi = {
    getActiveTools: () => tools.map((tool) => tool.name), getAllTools: () => tools,
    appendEntry: (type, data) => events.push({ type, data }),
  };
  const ctx = {
    model: { maxTokens: 8192 }, signal: controller.signal,
    modelRegistry: { getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "test-key" }) },
    getSystemPrompt: () => "coding system",
  };
  const manager = { getEntries: () => entries, getSessionId: () => "session-1" };
  return {
    events, controller, entries, tools,
    run: (maxRetries) => summarizeBranchForTraining(pi, ctx, manager, "leaf-1", "summarize", "branch summary", maxRetries),
  };
}

const summaryResponse = (text, extra = {}) => ({
  stopReason: "stop", content: [{ type: "text", text }], usage: { input: 10, output: 3 }, ...extra,
});

test("text-only tool calls retry the unchanged summary request without follow-ups", async () => {
  const invalid = [
    summaryResponse('<tool_call>{"name":"bash","arguments":{}}</tool_call>\n'),
    summaryResponse('<think>Need to inspect files.</think>\n<tool_call>{}</tool_call>'),
    summaryResponse('<tool_call>{}</tool_call>\n<tool_call>{}</tool_call>  '),
  ];
  const valid = "## Failed attempts\nUseful evidence: the previous candidate overflowed on large inputs.";
  const h = summaryFixture([...invalid, summaryResponse(valid)]);
  const result = await h.run();
  assert.equal(result.summary, valid);
  assert.equal(completeCalls.length, 4);
  for (const call of completeCalls) {
    assert.equal(call[1], completeCalls[0][1]);
    assert.equal(call[2], completeCalls[0][2]);
    assert.equal(call[1].messages.length, 2);
    assert.equal(Object.hasOwn(call[2], "toolChoice"), false);
    assert.deepEqual(call[1].tools, h.tools);
  }
  assert.equal(h.entries.length, 1, "no rejected output is added to conversation history");
  assert.deepEqual(h.events.map((event) => event.data.attempt), [1, 2, 3]);
  assert.ok(h.events.every((event) => event.type.endsWith("-branch-summary-invalid-output") && event.data.willRetry));
  assert.deepEqual(h.events.map((event) => event.data.content), invalid.map((response) => response.content));
  assert.deepEqual(result.request.outputRetryPolicy, { maxRetries: 3, minChars: 50 });
  assert.equal(Object.hasOwn(result.request, "toolChoice"), false);
  assert.equal(result.request.outputRetries, 3);
});

test("invalid summaries stop after three extra attempts by default; zero disables retries", async () => {
  for (const maxRetries of [undefined, 0, 1]) {
    const count = (maxRetries ?? 3) + 1;
    const h = summaryFixture(Array.from({ length: count }, () => summaryResponse("<tool_call>{}</tool_call>")));
    await assert.rejects(h.run(maxRetries), /exhausted .* summary retries/);
    assert.equal(completeCalls.length, count);
    assert.equal(h.events.at(-1).data.willRetry, false);
    assert.equal(h.events.at(-1).data.attempt, count);
  }
});

test("native calls, incomplete calls, mixed calls and text, and reasoning-only output cannot become summaries", async () => {
  for (const response of [
    summaryResponse("", { content: [{ type: "toolCall", id: "call-1", name: "bash", arguments: {} }] }),
    summaryResponse('<tool_call>{"name":"bash"', { stopReason: "length" }),
    summaryResponse("<tool_call>{}</tool_call>\nSome text"),
    summaryResponse("", { content: [{ type: "thinking", thinking: "internal reasoning" }] }),
    summaryResponse("<think>internal reasoning</think>"),
    summaryResponse("<think>unfinished", { stopReason: "length" }),
    summaryResponse("   "),
  ]) {
    const valid = "Actual summary: retain the tested algorithm and avoid the earlier integer overflow.";
    const h = summaryFixture([response, summaryResponse(valid)]);
    assert.equal((await h.run()).summary, valid);
    assert.equal(completeCalls.length, 2);
  }
});

test("summary output retries do not mask terminal provider failures or cancellation", async () => {
  for (const stopReason of ["error", "aborted"]) {
    const h = summaryFixture([summaryResponse("", { stopReason, errorMessage: "terminal failure" })]);
    await assert.rejects(h.run(), /terminal failure/);
    assert.equal(completeCalls.length, 1);
    assert.equal(h.events.length, 0);
  }
  const h = summaryFixture([summaryResponse("not sent")]);
  h.controller.abort();
  await assert.rejects(h.run(), { name: "AbortError" });
  assert.equal(completeCalls.length, 0);
});

test("branch summaries retry 49 visible characters and accept exactly 50", async () => {
  const h = summaryFixture([
    summaryResponse(`<think>${"hidden".repeat(100)}</think>${"文".repeat(49)}`),
    summaryResponse("文".repeat(50)),
  ]);
  const result = await h.run();
  assert.equal(result.summary, "文".repeat(50));
  assert.equal(result.request.outputRetries, 1);
  assert.equal(h.events[0].data.bodyChars, 49);
  assert.equal(h.events[0].data.minChars, 50);
  assert.equal(completeCalls[0][1], completeCalls[1][1]);
  assert.equal(completeCalls[0][2], completeCalls[1][2]);
});

test("branch summary retries a transient 429 with the identical request", async () => {
  completeCalls.length = 0;
  retryPolicies.length = 0;
  setCompleteResponses([
    {
      stopReason: "error",
      errorMessage: "429 status code (no body)",
      content: [],
    },
    {
      stopReason: "stop",
      content: [{ type: "text", text: "summary after retry: preserve the working algorithm and its known boundary conditions" }],
      usage: { input: 10, output: 3 },
    },
  ]);

  const entries = [
    {
      type: "message",
      message: {
        role: "user",
        content: [{ type: "text", text: "original task" }],
      },
    },
  ];
  const retryEntries = [];
  const pi = {
    getActiveTools: () => [],
    getAllTools: () => [],
    appendEntry: (type, data) => retryEntries.push({ type, data }),
  };
  const sessionManager = {
    getEntries: () => entries,
    getSessionId: () => "session-1",
  };
  const ctx = {
    model: { maxTokens: 8192 },
    modelRegistry: {
      getApiKeyAndHeaders: async () => ({
        ok: true,
        apiKey: "test-key",
        headers: { "x-test": "1" },
        env: { TEST: "1" },
      }),
    },
    getSystemPrompt: () => "coding system",
    signal: new AbortController().signal,
  };

  const result = await summarizeBranchForTraining(
    pi,
    ctx,
    sessionManager,
    "leaf-1",
    "summarize this branch",
    "low-score branch summary",
  );

  assert.equal(result.summary, "summary after retry: preserve the working algorithm and its known boundary conditions");
  assert.equal(completeCalls.length, 2);
  assert.equal(completeCalls[0][1], completeCalls[1][1]);
  assert.equal(completeCalls[0][2], completeCalls[1][2]);
  assert.deepEqual(retryPolicies, [
    { enabled: true, maxRetries: 3, baseDelayMs: 2000 },
  ]);
  assert.equal(retryEntries.length, 1);
  assert.equal(retryEntries[0].data.attempt, 1);
  assert.equal(retryEntries[0].data.error, "429 status code (no body)");
  assert.deepEqual(result.request.retryPolicy, {
    maxRetries: 3,
    baseDelayMs: 2000,
  });
});
