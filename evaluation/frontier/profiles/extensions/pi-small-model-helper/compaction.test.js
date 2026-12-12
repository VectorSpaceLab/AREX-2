import assert from "node:assert/strict";
import test from "node:test";

import compactionContinuation from "./compaction.js";

function createHarness({ flag, entries = [] } = {}) {
  const hooks = new Map();
  const appended = [];
  const sent = [];
  const pi = {
    registerFlag: () => {},
    getFlag: () => flag,
    on: (event, handler) => hooks.set(event, handler),
    appendEntry: (customType, data) => appended.push({ customType, data }),
    sendUserMessage: (message, options) => sent.push({ message, options }),
  };
  const state = { idle: false, pending: false };
  const ctx = {
    sessionManager: { getBranch: () => entries },
    isIdle: () => state.idle,
    hasPendingMessages: () => state.pending,
  };

  compactionContinuation(pi);
  hooks.get("session_start")({}, ctx);

  return { hooks, appended, sent, state, ctx };
}

function compact(harness, overrides = {}) {
  harness.hooks.get("session_compact")(
    {
      reason: "threshold",
      willRetry: false,
      compactionEntry: { id: "compact-1" },
      ...overrides,
    },
    harness.ctx,
  );
}

test("continues after threshold compaction up to the configured limit", () => {
  const harness = createHarness({ flag: "2" });

  compact(harness, { compactionEntry: { id: "compact-1" } });
  compact(harness, { compactionEntry: { id: "compact-2" } });
  compact(harness, { compactionEntry: { id: "compact-3" } });

  assert.equal(harness.sent.length, 2);
  assert.deepEqual(
    harness.appended.map((entry) => entry.customType),
    [
      "compaction-continuation",
      "compaction-continuation",
      "compaction-continuation-limit-reached",
    ],
  );
  assert.deepEqual(
    harness.appended.map((entry) => entry.data.continuationCount),
    [1, 2, 2],
  );
});

test("restores the continuation count from the active session branch", () => {
  const harness = createHarness({
    flag: "2",
    entries: [
      {
        type: "custom",
        customType: "compaction-continuation",
        data: { continuationCount: 2 },
      },
    ],
  });

  compact(harness);

  assert.equal(harness.sent.length, 0);
  assert.equal(
    harness.appended[0].customType,
    "compaction-continuation-limit-reached",
  );
  assert.equal(harness.appended[0].data.continuationCount, 2);
});

test("does not duplicate a continuation Pi already provides", () => {
  const inFlight = createHarness();
  inFlight.state.idle = true;
  compact(inFlight);

  const queued = createHarness();
  queued.state.pending = true;
  compact(queued);

  const retry = createHarness();
  compact(retry, { reason: "overflow", willRetry: true });

  const manual = createHarness();
  compact(manual, { reason: "manual" });

  assert.equal(inFlight.sent.length, 0);
  assert.equal(queued.sent.length, 0);
  assert.equal(retry.sent.length, 0);
  assert.equal(manual.sent.length, 0);
});

test("zero disables automatic continuation", () => {
  const harness = createHarness({ flag: "0" });

  compact(harness);

  assert.equal(harness.sent.length, 0);
  assert.equal(
    harness.appended[0].customType,
    "compaction-continuation-limit-reached",
  );
});
