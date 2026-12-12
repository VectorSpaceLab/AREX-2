import assert from "node:assert/strict";
import test from "node:test";
import { createServer } from "node:http";
import { once } from "node:events";
import { existsSync, mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync, readdirSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { sdk } from "../test-support/sdk.js";
import { detectInvocations } from "./detection.js";
import { DEFAULTS } from "./config.js";
import { mergeConfig } from "../pi-small-model-helper/config.js";

const integration = (name, fn) => test(name, { skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT", timeout: 20000 }, fn);
const fixture = fileURLToPath(new URL("../test-support/tree-child-fixture.js", import.meta.url));
const STATE = "pi-tree-first-submit-join-state";
const text = (value) => typeof value === "string" ? value : JSON.stringify(value);

async function setup(t, treeJoin = {}, noScores = false, enabled = true, summaryText, fixtureOptions = {}) {
  const interactive = (await import("./index.js")).default;
  const cwd = mkdtempSync(join(tmpdir(), "pi-tree-session-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const oldCommand = process.env.PI_TREE_JOIN_PI_COMMAND, oldNoScores = process.env.PI_TREE_TEST_NO_SCORES;
  process.env.PI_TREE_JOIN_PI_COMMAND = fixture;
  process.env.PI_TREE_TEST_NO_SCORES = noScores ? "1" : "0";
  for (const [name, value] of Object.entries({ PI_TREE_TEST_RAW_SCORES: JSON.stringify(fixtureOptions.scores ?? {}),
    PI_TREE_TEST_WAIT_FOR_SUMMARY: JSON.stringify(fixtureOptions.waitForSummary ?? {}),
    PI_TREE_TEST_REMOVE_SESSION: String(fixtureOptions.removeSession ?? ""),
    PI_TREE_TEST_EXPLORATION: JSON.stringify(fixtureOptions.exploration ?? {}),
    PI_TREE_TEST_ALTERNATE_SOURCE: fixtureOptions.alternateSource ? "1" : "0" })) {
    const previous = process.env[name];
    process.env[name] = value;
    t.after(() => { if (previous === undefined) delete process.env[name]; else process.env[name] = previous; });
  }
  t.after(() => {
    if (oldCommand === undefined) delete process.env.PI_TREE_JOIN_PI_COMMAND; else process.env.PI_TREE_JOIN_PI_COMMAND = oldCommand;
    if (oldNoScores === undefined) delete process.env.PI_TREE_TEST_NO_SCORES; else process.env.PI_TREE_TEST_NO_SCORES = oldNoScores;
  });
  mkdirSync(join(cwd, ".pi"));
  writeFileSync(join(cwd, ".pi", "settings.json"), JSON.stringify({
    compaction: { enabled: true, reserveTokens: 1000, keepRecentTokens: 333,
      modelOverrides: { "tree-test/local-test": { reserveTokens: 2000 } } },
    "small-model-helper": { features: { compaction: false, thinkingBudget: false } },
    "interactive-tasks": {
      features: { treeJoin: enabled, treeJoinFreeExplore: fixtureOptions.freeExplore ?? false, requireSubmit: false },
      treeJoin: { branches: 3, mergeAfterSeconds: 5, mergeAfterSubmissions: 2, workRoot: join(cwd, "audit"), ...treeJoin },
      detection: { invocationMode: "text", invocationRegex: '^judge_runner\\s+"(?<path>[^"]+)"$',
        feedbackRegex: 'GRADE raw=(?<rawScore>\\d+(?:\\.\\d+)?) detail=(?<detail>[^\\n]+)',
        answerRegex: '^Artifact: (?<path>.+)$', defaultSolutionPath: join(cwd, "answers", "main.cc") },
      prompts: { continuation: "Use judge_runner to evaluate the source.", finalReminder: "Evaluate the source now." },
      policy: { lowScoreMaxRestarts: 0, plateauMaxRewinds: 0 },
    },
  }));
  const requests = [], artifactsAtContinuation = [], summaryRequests = [];
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    const request = JSON.parse(body);
    requests.push(request);
    const prompt = text(request.messages.at(-1).content);
    const loser = prompt.match(/Summarize ONLY this completed exploration branch B(\d+)/);
    if (loser) {
      const index = Number(loser[1]);
      const runRoot = join(cwd, "audit", readdirSync(join(cwd, "audit"))[0]);
      const observed = { index, request, receivedAt: Date.now(), closed: false,
        snapshot: JSON.parse(readFileSync(join(runRoot, `branch-${index}-summary-context.json`), "utf8")),
        secondBranchScored: existsSync(join(runRoot, "branch-2-result.json")) };
      summaryRequests.push(observed);
      if (Object.values(fixtureOptions.waitForSummary ?? {}).includes(index))
        writeFileSync(join(runRoot, `test-summary-request-${index}.seen`), "summary request received");
      if (fixtureOptions.holdSummary === index) {
        res.on("close", () => { observed.closed = true; });
        return; // Keep the request pending until the controller cancels it.
      }
    }
    if (!loser && !prompt.includes("Compact this winning exploration") && existsSync(join(cwd, "audit"))) {
      artifactsAtContinuation.push(readdirSync(join(cwd, "audit")).flatMap((run) =>
        readdirSync(join(cwd, "audit", run)).filter((name) => /summary-context\.json|^winner-session\.jsonl$/.test(name))));
    }
    const retryText = loser && fixtureOptions.summaryResponses?.[loser[1]]?.[
      summaryRequests.filter((entry) => entry.index === Number(loser[1])).length - 1];
    const content = loser ? (retryText ?? summaryText ?? (loser[1] === "1" ? "- B1: overflow at score 40; use wider arithmetic for all intermediate results."
      : `- B${loser[1]}: stopped without a score; correctness is unknown.`))
      : prompt.includes("Compact this winning exploration") ? "COMPACTED_WINNER_MEMORY: original task, accepted algorithm at score 90, avoid overflow, B3 unscored."
        : "Continued solving from compacted winner memory.";
    res.writeHead(200, { "content-type": "text/event-stream" });
    for (const [delta, finish] of [[{ role: "assistant", content }, null], [{}, "stop"]])
      res.write(`data: ${JSON.stringify({ id: "tree-test", object: "chat.completion.chunk", created: 1, model: "local-test",
        choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
    res.end("data: [DONE]\n\n");
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => { server.closeAllConnections(); server.close(); });
  const modelRuntime = await sdk.ModelRuntime.create({ modelsPath: null, authPath: join(cwd, "auth.json"), refreshOnCreate: false });
  modelRuntime.registerProvider("tree-test", { baseUrl: `http://127.0.0.1:${server.address().port}/v1`, api: "openai-completions", apiKey: "local-test",
    models: [{ id: "local-test", name: "Local test", reasoning: false, input: ["text"], contextWindow: 32768, maxTokens: 8192,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }] });
  const settingsManager = sdk.SettingsManager.inMemory({ compaction: { enabled: false }, retry: { enabled: false } });
  const resourceLoader = new sdk.DefaultResourceLoader({ cwd, agentDir: join(cwd, "agent"), settingsManager,
    noExtensions: true, noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true, extensionFactories: [interactive] });
  await resourceLoader.reload();
  const manager = sdk.SessionManager.create(cwd, join(cwd, "sessions"));
  const parentId = manager.getSessionId(), parentFile = manager.getSessionFile();
  const { session, extensionsResult } = await sdk.createAgentSession({ cwd, agentDir: join(cwd, "agent"), resourceLoader, modelRuntime,
    model: modelRuntime.getModel("tree-test", "local-test"), sessionManager: manager, settingsManager,
    tools: fixtureOptions.tools ?? ["bash"], thinkingLevel: "off" });
  t.after(() => session.dispose());
  assert.deepEqual(extensionsResult.errors, []);
  const errors = [];
  await session.bindExtensions({ mode: "print", onError: (error) => errors.push(error) });
  return { cwd, session, manager, parentId, parentFile, requests, errors, settingsManager, artifactsAtContinuation, summaryRequests };
}

integration("tree threshold stops unsubmitted children, copies winner, compacts, and resumes with durable scores", async (t) => {
  const h = await setup(t);
  const originalSettings = readFileSync(join(h.cwd, ".pi", "settings.json"), "utf8");
  const originalCompaction = h.settingsManager.getCompactionSettings(h.session.model);
  writeFileSync(join(h.cwd, "parent-only.txt"), "parent-only work\n");
  writeFileSync(join(h.cwd, "submit.sh"), "#!/bin/sh\n# real parent submit transport\n", { mode: 0o755 });
  await h.session.prompt("Original unique task");
  assert.deepEqual(h.errors, []);
  const states = h.manager.getEntries().filter((entry) => entry.customType === STATE);
  const state = states.at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.mergeReason, "submission-threshold");
  assert.equal(state.winner.index, 2);
  assert.equal(state.branches[2].reachedBarrier, false);
  assert.match(state.branches[2].error, /submission-threshold/);
  assert.equal(state.branches[2].exitSignal, "SIGTERM");
  assert.equal(readFileSync(join(h.cwd, "answers", "main.cc"), "utf8"), "evaluated candidate 2\n");
  assert.equal(readFileSync(join(h.cwd, "tools", "check.sh"), "utf8"), "#!/bin/sh\n# winner helper 2\n");
  assert.equal(statSync(join(h.cwd, "tools", "check.sh")).mode & 0o777, 0o755);
  assert.equal(readFileSync(join(h.cwd, "branch-2-notes.txt"), "utf8"), "notes from branch 2\n");
  assert.ok(!existsSync(join(h.cwd, "branch-1-notes.txt")), "do not copy loser workspaces");
  assert.equal(readFileSync(join(h.cwd, "parent-only.txt"), "utf8"), "parent-only work\n");
  assert.equal(readFileSync(join(h.cwd, "submit.sh"), "utf8"), "#!/bin/sh\n# real parent submit transport\n");
  assert.ok(!existsSync(join(h.cwd, "pi-events.jsonl")), "branch runtime logs stay in the audit workspace");
  assert.deepEqual(state.workspaceCopy.errors, []);
  assert.equal(state.workspaceCopy.destination, h.cwd);
  assert.equal(h.manager.getSessionFile(), h.parentFile);
  assert.equal(h.manager.getSessionId(), h.parentId);
  assert.equal(state.sessionCopy.source, state.winner.sessionFile);
  assert.equal(state.sessionCopy.auditCopy, undefined);
  assert.ok(!existsSync(join(state.runRoot, "winner-session.jsonl")));
  assert.deepEqual(h.artifactsAtContinuation, [[]], "raw context artifacts are already gone before the resumed model request");
  const mainTrace = readFileSync(h.parentFile, "utf8");
  assert.match(mainTrace, /WINNER_TRACE_OR_LOSER_2/);
  assert.doesNotMatch(mainTrace, /WINNER_TRACE_OR_LOSER_1|WINNER_TRACE_OR_LOSER_3/);
  assert.ok(h.manager.getEntries().some((entry) => entry.type === "compaction" && entry.id === state.compactionEntryId));
  const submission = h.manager.getEntries().find((entry) => entry.customType === "harbor-submit-score-plateau-submission");
  assert.equal(submission.data.solutionPath, join(h.cwd, "answers", "main.cc"));
  assert.equal(submission.data.rawScore, 90);
  assert.equal(h.requests.length, h.summaryRequests.length + 2, "summaries plus one compaction and one continuation");
  assert.deepEqual(h.summaryRequests.filter((entry) => entry.index !== 2).map((entry) => entry.index).sort(), [1, 3]);
  assert.ok(h.summaryRequests.filter((entry) => entry.index === 2).length <= 1);
  const compactionRequest = h.requests.find((request) => text(request.messages.at(-1).content).includes("Compact this winning exploration"));
  const continuationRequest = h.requests.at(-1);
  assert.equal(state.loserSummaryError, undefined);
  assert.match(state.loserSummary, /- B1 \(raw score 40\.00\/100\): overflow/);
  assert.match(state.loserSummary, /- B3 \(raw score unscored\):/);
  assert.deepEqual(state.submittedCandidates.map(({ index, rawScore, scored }) => ({ index, rawScore, scored })), [
    { index: 1, rawScore: 40, scored: true }, { index: 2, rawScore: 90, scored: true },
    { index: 3, rawScore: undefined, scored: false },
  ]);
  const mergeMessages = h.manager.getEntries().filter((entry) => entry.type === "custom_message"
    && entry.customType === "pi-tree-first-submit-join-merge");
  const notice = mergeMessages.at(-1).content;
  assert.match(notice, /B2 won at raw score 90\.00\/100/);
  assert.match(notice, /B1: raw score 40\.00\/100; submitted source snapshot:/);
  assert.match(notice, /B2 \(winner\): raw score 90\.00\/100; submitted source snapshot:/);
  assert.match(notice, /B3: raw score unscored; no scored submission; no evaluated source snapshot/);
  assert.match(notice, /Read the listed source snapshots directly/);
  assert.match(notice, /winner's task workspace has been copied into the current working directory/);
  assert.match(notice, /Inspect local files directly/);
  assert.match(JSON.stringify(compactionRequest), /Inspect local files directly/);
  assert.match(JSON.stringify(continuationRequest), /Inspect local files directly/);
  assert.doesNotMatch(mergeMessages[0].content, /Submitted branch candidates/);
  assert.doesNotMatch(JSON.stringify(compactionRequest), /Submitted branch candidates/);
  assert.equal(states.find((entry) => entry.data.phase === "compacting").data.submittedCandidates, undefined);
  for (const candidate of state.submittedCandidates.filter((candidate) => candidate.scored)) {
    const branch = state.branches[candidate.index - 1];
    assert.equal(candidate.snapshotPath, branch.submission.snapshotCopy.path, "reuse the verified existing archive");
    assert.equal(readFileSync(candidate.snapshotPath, "utf8"), `evaluated candidate ${candidate.index}\n`);
    assert.equal(readFileSync(branch.submission.solutionPath, "utf8"), "ungraded later edits\n");
    assert.ok(notice.includes(candidate.snapshotPath));
    assert.ok(JSON.stringify(continuationRequest).includes(candidate.snapshotPath), "the resumed model receives direct source links");
  }
  const loserSnapshotPath = state.submittedCandidates[0].snapshotPath;
  assert.ok(!state.loserSummary.includes(loserSnapshotPath));
  assert.ok(!mergeMessages[0].content.includes(loserSnapshotPath));
  assert.ok(!JSON.stringify(compactionRequest).includes(loserSnapshotPath), "cross-branch source links must not enter join compaction");
  assert.equal(state.submittedCandidates[2].snapshotPath, undefined);
  assert.equal(state.compactionExtraReserveTokens, 8192);
  for (const index of [1, 3]) {
    const request = h.requests.find((request) => text(request.messages.at(-1).content).includes(`completed exploration branch B${index}`));
    const branch = state.branches[index - 1];
    assert.ok(!existsSync(join(state.runRoot, `branch-${index}-summary-context.json`)));
    assert.equal(request.messages[0].content, readFileSync(join(state.runRoot, `system-prompt-${index}.md`), "utf8"));
    assert.match(JSON.stringify(request), new RegExp(`EARLY_FULL_BRANCH_HISTORY_${index}`));
    assert.match(JSON.stringify(request), new RegExp(`WINNER_TRACE_OR_LOSER_${index}`));
    assert.doesNotMatch(JSON.stringify(request), /earlier transcript omitted/);
    assert.deepEqual(request.tools.map((tool) => tool.function.name), ["bash"]);
    const childSettings = JSON.parse(readFileSync(join(branch.workspace, ".pi", "settings.json"), "utf8"));
    assert.equal(childSettings.compaction.reserveTokens, 2000 + 8192);
    assert.equal(childSettings.compaction.modelOverrides["tree-test/local-test"].reserveTokens, 2000 + 8192);
    assert.equal(childSettings.compaction.keepRecentTokens, 333);
  }
  assert.equal(readFileSync(join(h.cwd, ".pi", "settings.json"), "utf8"), originalSettings);
  assert.deepEqual(h.settingsManager.getCompactionSettings(h.session.model), originalCompaction);
  const summaries = JSON.parse(readFileSync(state.loserSummaryAuditFile, "utf8"));
  assert.deepEqual(summaries.map((result) => result.index), [1, 3]);
  assert.ok(summaries.every((result) => result.rawSummary && result.request.cacheRetention === "short"));
  assert.ok(summaries.every((result) => result.request.sessionId === state.branches[result.index - 1].sessionId));
  const readableArtifacts = [h.parentFile, state.forkSourceFile,
    state.loserSummaryAuditFile, state.solutionCopy.destination];
  for (const branch of state.branches) {
    assert.ok(existsSync(branch.sessionFile), "retain every original branch session");
    readableArtifacts.push(join(branch.workspace, "pi-events.jsonl"), branch.stderrLog,
      join(state.runRoot, `system-prompt-${branch.index}.md`));
    assert.ok(!existsSync(join(state.runRoot, `branch-${branch.index}-summary-context.json`)));
    if (branch.reachedBarrier) readableArtifacts.push(join(state.runRoot, `branch-${branch.index}-result.json`));
    assert.equal(statSync(join(branch.workspace, ".pi", "settings.json")).mode & 0o777, 0o600,
      "configuration permissions must not be loosened along with logs");
  }
  for (const path of readableArtifacts) assert.equal(statSync(path).mode & 0o777, 0o644, path);
  assert.match(JSON.stringify(compactionRequest), /WINNER_TRACE_OR_LOSER_2/);
  assert.match(JSON.stringify(compactionRequest), /overflow/);
  assert.doesNotMatch(JSON.stringify(continuationRequest), /WINNER_TRACE_OR_LOSER_/);
  assert.match(JSON.stringify(continuationRequest), /COMPACTED_WINNER_MEMORY/);
  const runNames = readdirSync(join(h.cwd, "audit"));
  await h.session.reload();
  await h.session.prompt("Continue the same task after reload");
  assert.deepEqual(h.errors, []);
  assert.deepEqual(readdirSync(join(h.cwd, "audit")), runNames);
  assert.doesNotMatch(JSON.stringify(h.requests.at(-1)), /WINNER_TRACE_OR_LOSER_/);
  assert.match(JSON.stringify(h.requests.at(-1)), /COMPACTED_WINNER_MEMORY/);
  assert.ok(JSON.stringify(h.requests.at(-1)).includes(loserSnapshotPath), "source links survive a session reload");
  assert.match(JSON.stringify(h.requests.at(-1)), /Inspect local files directly/);
});

integration("submitted source links recover missing or changed archives without exposing ungraded working files", async (t) => {
  const { collectSubmittedCandidates } = await import("./tree-join.js");
  const root = mkdtempSync(join(tmpdir(), "pi-tree-candidates-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const verified = join(root, "verified.cpp"), changed = join(root, "changed.cpp");
  writeFileSync(verified, "evaluated candidate 1\n");
  writeFileSync(changed, "ungraded later edits\n");
  const scored = (index, snapshotCopy) => ({ index, submission: { rawScore: index === 2 ? 0 : 40,
    comparisonScore: index === 2 ? 0 : 0.4, code: `evaluated candidate ${index}\n`,
    solutionPath: join(root, `working-${index}.cpp`), snapshotCopy } });
  const results = await collectSubmittedCandidates([
    scored(1, { copied: true, path: verified }),
    scored(2, { copied: true, path: join(root, "missing.cpp") }),
    scored(3, { copied: true, path: changed }),
    scored(4, { copied: false, path: changed }),
    { index: 5, submission: { rawScore: 20, comparisonScore: 0.2 } },
    { index: 6 },
  ], root);
  assert.equal(results[0].snapshotPath, verified);
  for (const candidate of results.slice(1, 4)) {
    assert.equal(candidate.snapshotPath, join(root, "submitted-solutions", `branch-${candidate.index}-working-${candidate.index}.cpp`));
    assert.equal(readFileSync(candidate.snapshotPath, "utf8"), `evaluated candidate ${candidate.index}\n`);
    assert.equal(statSync(candidate.snapshotPath).mode & 0o777, 0o644);
  }
  assert.equal(results[1].scored, true, "zero is a real score, not an unsubmitted branch");
  assert.equal(readFileSync(changed, "utf8"), "ungraded later edits\n", "do not overwrite a modified existing archive");
  assert.match(results[4].error, /source was not captured/);
  assert.equal(results[4].snapshotPath, undefined);
  assert.equal(results[5].scored, false);
  assert.equal(results[5].snapshotPath, undefined);
  const blockedRoot = join(root, "blocked");
  mkdirSync(blockedRoot);
  writeFileSync(join(blockedRoot, "submitted-solutions"), "not a directory");
  const [unavailable] = await collectSubmittedCandidates([scored(7)], blockedRoot);
  assert.equal(unavailable.scored, true);
  assert.ok(unavailable.error);
  assert.equal(unavailable.snapshotPath, undefined, "artifact failures must not advertise a nonexistent source or fail the join");
});

integration("a finished branch starts its summary before later submissions with its exact system and four tools", async (t) => {
  const toolNames = ["read", "bash", "edit", "write"];
  // B2 cannot submit until the test server has seen B1's summary request. A
  // join-time-only summarizer would hit the deadline and never get B2's score.
  const h = await setup(t, {}, false, true, undefined, { waitForSummary: { 2: 1 }, tools: toolNames });
  await h.session.prompt("Original unique task");
  assert.deepEqual(h.errors, []);
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.winner.index, 2);
  const first = h.summaryRequests.find((entry) => entry.index === 1);
  assert.ok(first);
  assert.equal(first.secondBranchScored, false, "B1 summarizes while B2 is still solving");
  assert.ok(first.receivedAt < Date.parse(state.branches[1].submission.observedAt));
  assert.equal(h.summaryRequests.filter((entry) => entry.index === 1).length, 1, "join reuses the early result");
  assert.equal(first.request.messages[0].content, first.snapshot.systemPrompt);
  assert.deepEqual(first.snapshot.tools.map((tool) => tool.name), toolNames);
  assert.deepEqual(first.request.tools.map(({ function: tool }) => ({ name: tool.name, description: tool.description,
    parameters: tool.parameters })), first.snapshot.tools, "names, descriptions, schemas, and order stay unchanged");
  assert.notEqual(first.request.tool_choice, "none", "do not modify tool choice to force a summary");
  assert.match(JSON.stringify(first.request.messages), /EARLY_FULL_BRANCH_HISTORY_1/);
  assert.match(JSON.stringify(first.request.messages), /GRADE raw=40/);
  assert.match(text(first.request.messages.at(-1).content), /winning branch may not have been selected/);
  assert.doesNotMatch(text(first.request.messages.at(-1).content), /Retained branch:|discarded exploration branch/);
  const summary = JSON.parse(readFileSync(join(state.runRoot, "branch-1-summary.json"), "utf8"));
  assert.equal(summary.request.sessionId, state.branches[0].sessionId);
  assert.deepEqual(summary.request.toolNames, toolNames);
  assert.equal(summary.request.cacheRetention, "short");
  assert.ok(Date.parse(summary.startedAt) >= Date.parse(state.branches[0].finishedAt));
  assert.ok(Date.parse(summary.startedAt) < Date.parse(state.branches[1].submission.observedAt));
  const collected = JSON.parse(readFileSync(state.loserSummaryAuditFile, "utf8")).find((entry) => entry.index === 1);
  assert.equal(collected.rawSummary, summary.rawSummary);
  assert.equal(collected.startedAt, summary.startedAt);
  assert.ok(!existsSync(join(state.runRoot, "branch-1-summary-context.json")));
});

integration("tree branch summary retries a short body with identical system, history and four tools", async (t) => {
  const valid = "- B1: previous arithmetic overflowed; preserve wider intermediate values when retrying the algorithm.";
  const h = await setup(t, {}, false, true, undefined, { tools: ["read", "bash", "edit", "write"],
    summaryResponses: { 1: ["文".repeat(49), valid] } });
  await h.session.prompt("Original unique task");
  assert.deepEqual(h.errors, []);
  const calls = h.summaryRequests.filter((entry) => entry.index === 1);
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[0].request, calls[1].request);
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged");
  const summary = JSON.parse(readFileSync(join(state.runRoot, "branch-1-summary.json"), "utf8"));
  assert.equal(summary.rawSummary, valid);
  assert.equal(summary.request.outputRetries, 1);
  assert.deepEqual(summary.request.outputRetryPolicy, { maxRetries: 3, minChars: 50 });
});

integration("a later success cancels an in-flight early summary without join or parent continuation", async (t) => {
  const h = await setup(t, { mergeAfterSubmissions: 0, minExploreSeconds: 4, mergeAfterSeconds: 6 }, false, true, undefined,
    { waitForSummary: { 2: 1 }, holdSummary: 1, scores: { 2: 100 } });
  await h.session.prompt("Original unique task");
  assert.deepEqual(h.errors, []);
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "succeeded", JSON.stringify(state));
  assert.equal(state.winner.index, 2);
  assert.equal(h.requests.length, 1, "only the earlier B1 summary started; success launches no additional model requests");
  assert.equal(h.summaryRequests[0].index, 1);
  assert.equal(h.summaryRequests[0].closed, true, "abort actually closes the provider request");
  assert.equal(state.compactionEntryId, undefined);
  const cancelled = JSON.parse(readFileSync(join(state.runRoot, "branch-1-summary.json"), "utf8"));
  assert.equal(cancelled.cancelled, true);
  assert.equal(cancelled.rawSummary, undefined);
  assert.ok(!existsSync(join(state.runRoot, "loser-summaries.json")));
  assert.ok(!readdirSync(state.runRoot).some((name) => /summary-context/.test(name)));
  assert.equal(readFileSync(state.solutionCopy.destination, "utf8"), "evaluated candidate 2\n");
});

integration("join cancels the selected winner's pending short summary and collects only loser lessons", async (t) => {
  const h = await setup(t, { branches: 2 }, false, true, undefined,
    { waitForSummary: { 2: 1 }, holdSummary: 1, scores: { 1: 90, 2: 40 } });
  await h.session.prompt("Original unique task");
  assert.deepEqual(h.errors, []);
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.winner.index, 1);
  assert.equal(h.summaryRequests.find((entry) => entry.index === 1).closed, true);
  assert.deepEqual(JSON.parse(readFileSync(state.loserSummaryAuditFile, "utf8")).map((entry) => entry.index), [2]);
  assert.equal(h.requests.length, 4, "two branch summaries, one winner compaction, one continuation");
  assert.doesNotMatch(state.loserSummary, /B1/);
  assert.deepEqual(h.artifactsAtContinuation, [[]]);
});

integration("the force-merge deadline terminates remaining children and selects the best available result", async (t) => {
  const h = await setup(t, { mergeAfterSubmissions: 0, mergeAfterSeconds: 2 });
  await h.session.prompt("Original unique task");
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.mergeReason, "deadline");
  assert.equal(state.winner.index, 2);
  assert.equal(state.branches[2].timedOut, true);
});

integration("a partial threshold preserves slower branches until the exploration minimum, then merges without a new result", async (t) => {
  const h = await setup(t, { mergeAfterSubmissions: 1, minExploreSeconds: 2, mergeAfterSeconds: 6 });
  await h.session.prompt("Original unique task");
  assert.deepEqual(h.errors, []);
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.minExploreSeconds, 2);
  assert.equal(state.mergeReason, "submission-threshold");
  assert.equal(state.winner.index, 2, "the slower, higher-scoring branch gets time to finish after the first result");
  const stoppedAfter = Date.parse(state.branches[2].stopRequestedAt) - Date.parse(state.startedAt);
  assert.ok(stoppedAfter >= 2000, `unsubmitted branch stopped after only ${stoppedAfter} ms`);
  assert.equal(state.branches[2].reachedBarrier, false);
});

integration("if every branch submits before the minimum, the controller merges without idle waiting", async (t) => {
  const h = await setup(t, { branches: 2, mergeAfterSubmissions: 1, minExploreSeconds: 4, mergeAfterSeconds: 6 });
  await h.session.prompt("Original unique task");
  assert.deepEqual(h.errors, []);
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.winner.index, 2);
  assert.ok(state.branches.every((branch) => branch.reachedBarrier));
  const stoppedAfter = Date.parse(state.branches[1].stopRequestedAt) - Date.parse(state.startedAt);
  assert.ok(stoppedAfter < 4000, `all submitted branches waited ${stoppedAfter} ms for the minimum`);
});

integration("no scored branches falls back to the original task without accepting score-looking noise", async (t) => {
  const h = await setup(t, { mergeAfterSeconds: 1 }, true);
  await h.session.prompt("Original unique task");
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "failed");
  assert.match(state.error, /no scored submission/);
  assert.equal(h.requests.length, h.summaryRequests.length + 1);
  assert.doesNotMatch(JSON.stringify(h.requests.at(-1)), /WINNER_TRACE_OR_LOSER_/);
  assert.deepEqual(h.artifactsAtContinuation, [[]], "failed exploration also cleans up before fallback solving");
});

integration("disabled tree feature leaves the normal interactive session alone", async (t) => {
  const h = await setup(t, {}, false, false);
  await h.session.prompt("Original unique task");
  assert.equal(h.requests.length, 1);
  assert.equal(h.manager.getEntries().filter((entry) => entry.customType === STATE).length, 0);
});

integration("success immediately restores the evaluated default solution and stops without any model requests or compaction", async (t) => {
  const h = await setup(t, { mergeAfterSubmissions: 0, minExploreSeconds: 4, mergeAfterSeconds: 6 },
    false, true, undefined, { scores: { 1: 100 }, alternateSource: true });
  const ended = [];
  h.session.subscribe((event) => { if (event.type === "agent_end") ended.push(event); });
  h.settingsManager.applyOverrides({ compaction: { enabled: true, reserveTokens: 32760 } });
  await h.session.prompt("Original unique task");
  assert.deepEqual(h.errors, []);
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "succeeded", JSON.stringify(state));
  assert.equal(state.mergeReason, "success-threshold");
  assert.equal(state.successScoreThreshold, 0.99);
  assert.equal(state.winner.index, 1);
  assert.equal(state.winner.submission.comparisonScore, 1);
  assert.equal(readFileSync(join(h.cwd, "answers", "main.cc"), "utf8"), "evaluated candidate 1\n");
  assert.equal(readFileSync(join(h.cwd, "tools", "check.sh"), "utf8"), "#!/bin/sh\n# winner helper 1\n");
  assert.deepEqual(state.workspaceCopy.errors, []);
  assert.match(h.manager.getEntries().findLast((entry) => entry.customType === "pi-tree-first-submit-join-success").content,
    /winner's task workspace has been copied into the current working directory/);
  assert.equal(readFileSync(state.winner.submission.solutionPath, "utf8"), "ungraded later edits\n");
  assert.equal(state.solutionCopy.destination, join(h.cwd, "answers", "main.cc"));
  assert.equal(state.branches[2].stopReason, "success-threshold");
  assert.ok(Date.parse(state.branches[2].stopRequestedAt) - Date.parse(state.startedAt) < 4000);
  assert.equal(h.requests.length, 0, "no loser summaries, winner compaction, or subsequent solving request");
  assert.ok(ended.length > 0, "the caller gets a terminal agent_end");
  assert.equal(h.session.isIdle, true);
  const lastAssistant = h.session.state.messages.findLast((message) => message.role === "assistant");
  assert.equal(lastAssistant.stopReason, "stop", "intentional early success must not surface as a failed print-mode run");
  assert.equal(lastAssistant.controllerGenerated, "pi-tree-first-submit-join");
  assert.equal(lastAssistant.usage.totalTokens, 0);
  assert.equal(state.compactionEntryId, undefined);
  assert.equal(state.loserSummary, undefined);
  assert.ok(!readdirSync(state.runRoot).includes("loser-summaries.json"));
  assert.ok(!readdirSync(state.runRoot).some((name) => /summary-context\.json|^winner-session\.jsonl$/.test(name)));
  assert.ok(!h.manager.getEntries().some((entry) => entry.type === "compaction"));
  assert.match(readFileSync(h.parentFile, "utf8"), /WINNER_TRACE_OR_LOSER_1/);
  const runs = readdirSync(join(h.cwd, "audit"));
  await h.session.prompt("Automatic follow-up must not undo success", { source: "extension" });
  assert.equal(h.requests.length, 0);
  await h.session.reload();
  await h.session.prompt("Automatic follow-up after reload", { source: "extension" });
  assert.equal(h.requests.length, 0);
  assert.deepEqual(readdirSync(join(h.cwd, "audit")), runs);
  h.settingsManager.applyOverrides({ compaction: { enabled: false, reserveTokens: 16384 } });
  await h.session.prompt("Explicitly inspect the solution again");
  assert.deepEqual(h.errors, []);
  assert.equal(h.requests.length, 1, "an explicit new user request remains possible after early success");
  assert.deepEqual(readdirSync(join(h.cwd, "audit")), runs);
});

integration("a score equal to the success threshold still follows the normal join path", async (t) => {
  const h = await setup(t, { branches: 2, successScoreThreshold: 0.99 }, false, true, undefined, { scores: { 1: 99 } });
  await h.session.prompt("Original unique task");
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.winner.submission.comparisonScore, 0.99);
  assert.equal(h.requests.length, h.summaryRequests.length + 2);
});

integration("a missing optional winner trajectory does not undo a successfully restored answer", async (t) => {
  const h = await setup(t, { minExploreSeconds: 4, mergeAfterSeconds: 6 }, false, true, undefined,
    { scores: { 1: 100 }, removeSession: 1 });
  await h.session.prompt("Original unique task");
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "succeeded", JSON.stringify(state));
  assert.match(state.sessionCopyError, /persisted session/);
  assert.equal(readFileSync(state.solutionCopy.destination, "utf8"), "evaluated candidate 1\n");
  assert.equal(h.requests.length, 0);
  assert.ok(readFileSync(h.parentFile, "utf8").includes('"phase":"succeeded"'));
  assert.deepEqual(h.errors, []);
});

integration("long loser output is truncated without another request and the original is audited", async (t) => {
  const original = "- B1: " + "Evidence, assumptions, and uncertainty. ".repeat(50);
  const h = await setup(t, { branches: 2, compactionExtraReserveTokens: 0 }, false, true, original);
  await h.session.prompt("Original unique task");
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(h.requests.length, h.summaryRequests.length + 2, "summaries, one winner compaction, one continuation; no length retries");
  assert.equal(h.summaryRequests.filter((entry) => entry.index === 1).length, 1, "no rewrite or second summary at join");
  assert.equal(state.loserSummary.length, 1200);
  assert.ok(state.loserSummary.endsWith("…"));
  const audit = JSON.parse(readFileSync(state.loserSummaryAuditFile, "utf8"));
  assert.equal(audit[0].rawSummary, original);
  assert.equal(audit[0].summary, state.loserSummary);
  for (const branch of state.branches) {
    const settings = JSON.parse(readFileSync(join(branch.workspace, ".pi", "settings.json"), "utf8"));
    assert.equal(settings.compaction.reserveTokens, 2000, "zero extra reserve preserves the ordinary model-specific reserve");
  }
});

integration("child settings inherit custom regex and escape relocated absolute script paths once", async (t) => {
  const { writeChildConfig } = await import("./tree-join.js");
  const root = mkdtempSync(join(tmpdir(), "pi-tree.regex-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const branchRoot = join(root, "audit", "branch.1");
  const escape = (value) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const config = mergeConfig(DEFAULTS, { detection: { invocationMode: "shell", invocationRegex: `^${escape(root)}/judge\\.sh$`,
    defaultSolutionPath: join(root, "answer.cc") } });
  const child = await writeChildConfig(branchRoot, root, config);
  assert.equal(child.features.treeJoinFreeExplore, true);
  assert.equal(child.policy.lowScoreMaxRestarts, config.policy.lowScoreMaxRestarts);
  assert.equal(child.policy.plateauMaxRewinds, config.policy.plateauMaxRewinds);
  const firstOnly = await writeChildConfig(branchRoot, root,
    mergeConfig(config, { features: { treeJoinFreeExplore: false } }));
  assert.equal(firstOnly.policy.lowScoreMaxRestarts, 0);
  assert.equal(firstOnly.policy.plateauMaxRewinds, 0);
  const calls = detectInvocations(`bash ${branchRoot}/judge.sh`, branchRoot, child.detection);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].solutionPath, join(branchRoot, "answer.cc"));
  assert.equal(detectInvocations(`bash ${branchRoot.replace("branch.1", "branchX1")}/judge.sh`, branchRoot, child.detection).length, 0);
  const model = { provider: "test", id: "small", contextWindow: 10000 };
  await assert.rejects(writeChildConfig(branchRoot, root, config, undefined,
    { enabled: true, reserveTokens: 2000, keepRecentTokens: 1000 }, model), /context window/);
  const smallReserve = mergeConfig(config, { treeJoin: { compactionExtraReserveTokens: 500 } });
  await writeChildConfig(branchRoot, root, smallReserve, undefined,
    { enabled: false, reserveTokens: 2000, keepRecentTokens: 1000 }, model);
  const childSettings = JSON.parse(readFileSync(join(branchRoot, ".pi", "settings.json"), "utf8"));
  assert.equal(childSettings.compaction.enabled, false);
  assert.equal(childSettings.compaction.reserveTokens, 2500);
});

integration("free exploration waits for completion, retains each best score, and restores evaluated bytes", async (t) => {
  const h = await setup(t, { branches: 2, mergeAfterSubmissions: 1 }, false, true, undefined, {
    freeExplore: true, scores: { 1: 40, 2: 50 },
    exploration: { 1: { scores: [90, 60] }, 2: { scores: [80], keepRunning: true } },
  });
  await h.session.prompt("Original unique task");
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.freeExplore, true);
  assert.equal(state.mergeReason, "submission-threshold");
  assert.equal(state.winner.index, 1);
  assert.equal(state.winner.submission.rawScore, 90);
  assert.equal(state.winner.submission.ordinal, 2);
  assert.equal(state.branches[0].exitCode, 0, "winner stopped autonomously");
  assert.equal(state.branches[0].stopReason, undefined);
  assert.equal(state.branches[1].stopReason, "submission-threshold");
  assert.equal(state.branches[1].submission.rawScore, 80);
  assert.equal(readFileSync(state.solutionCopy.destination, "utf8"), "explored candidate 1 attempt 2\n");
  const childTrace = readFileSync(state.winner.sessionFile, "utf8");
  assert.match(childTrace, /Exploration complete/);
  assert.match(childTrace, /"rawScore":60/);
  const prompt = readFileSync(join(state.runRoot, "system-prompt-1.md"), "utf8");
  assert.match(prompt, /submit repeatedly/);
  assert.doesNotMatch(prompt, /Reach one graded submit/);
  assert.deepEqual(h.errors, []);
});

integration("free exploration deadline merges the best live submission without an autonomous stop", async (t) => {
  const h = await setup(t, { branches: 1, mergeAfterSubmissions: 1, mergeAfterSeconds: 2 }, false, true, undefined, {
    freeExplore: true, exploration: { 1: { scores: [85, 30], keepRunning: true } },
  });
  await h.session.prompt("Original unique task");
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "merged", JSON.stringify(state));
  assert.equal(state.mergeReason, "deadline");
  assert.equal(state.winner.submission.rawScore, 85);
  assert.equal(state.winner.timedOut, true);
  assert.equal(readFileSync(state.solutionCopy.destination, "utf8"), "explored candidate 1 attempt 2\n");
  assert.deepEqual(h.errors, []);
});

integration("a later free exploration submission can end the whole run at the success threshold", async (t) => {
  const h = await setup(t, { branches: 1, mergeAfterSubmissions: 1, minExploreSeconds: 4 }, false, true, undefined, {
    freeExplore: true, exploration: { 1: { scores: [100], keepRunning: true } },
  });
  await h.session.prompt("Original unique task");
  const state = h.manager.getEntries().filter((entry) => entry.customType === STATE).at(-1).data;
  assert.equal(state.phase, "succeeded", JSON.stringify(state));
  assert.equal(state.winner.submission.ordinal, 2);
  assert.equal(readFileSync(state.solutionCopy.destination, "utf8"), "explored candidate 1 attempt 2\n");
  assert.equal(h.requests.length, 0);
  assert.deepEqual(h.errors, []);
});
