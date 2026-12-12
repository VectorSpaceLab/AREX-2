import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createJoinBarrier, formatTreeScore, formatBranchLesson, remapAbsolutePath, rewriteCommandRoot } from "./tree-core.js";
import { createInteractiveConfig } from "./config.js";
import { submissionConfig } from "../test-support/submission-fixture.js";

test("join threshold counts distinct scored branches and closes exactly once", () => {
  const reasons = [];
  const barrier = createJoinBarrier({ branchCount: 3, mergeAfterSubmissions: 2, onJoin: (reason) => reasons.push(reason) });
  barrier.observe({ index: 1 });
  const first = { index: 1, submission: { comparisonScore: 0.2 } };
  barrier.observe(first);
  barrier.observe(first);
  assert.equal(barrier.submittedCount, 1);
  assert.equal(barrier.reason, undefined);
  barrier.observe({ index: 2, submission: { comparisonScore: 0 } });
  barrier.expire();
  assert.deepEqual(reasons, ["submission-threshold"]);
});

test("free exploration counts only finished scored branches while retaining the minimum", () => {
  const reasons = [];
  const barrier = createJoinBarrier({ branchCount: 3, mergeAfterSubmissions: 2, minExploreSeconds: 10,
    freeExplore: true, onJoin: (reason) => reasons.push(reason) });
  const first = { index: 1, submission: { comparisonScore: 0.2 } };
  const second = { index: 2, submission: { comparisonScore: 0.8 } };
  for (const branch of [first, second, { index: 3, submission: { comparisonScore: 0 } }]) barrier.observe(branch);
  assert.equal(barrier.submittedCount, 0);
  assert.equal(barrier.reason, undefined, "all branches scoring must not end exploration");
  barrier.complete(first);
  barrier.complete(first);
  barrier.complete({ index: 3 });
  assert.equal(barrier.submittedCount, 1);
  barrier.complete(second);
  assert.equal(barrier.reason, undefined);
  barrier.allowThresholdMerge();
  assert.deepEqual(reasons, ["submission-threshold"]);
});

test("free exploration preserves immediate success and deadline stops before completion", () => {
  for (const success of [true, false]) {
    const reasons = [];
    const barrier = createJoinBarrier({ branchCount: 3, minExploreSeconds: 10,
      freeExplore: true, onJoin: (reason) => reasons.push(reason) });
    barrier.observe({ index: 1, submission: { comparisonScore: success ? 1 : 0.5 } });
    barrier.expire();
    assert.deepEqual(reasons, [success ? "success-threshold" : "deadline"]);
  }
});

test("paths already in a nested branch workspace are not relocated twice", () => {
  const parent = "/app", branch = "/app/audit/branch.1";
  assert.equal(remapAbsolutePath(`${branch}/answer.cc`, parent, branch), `${branch}/answer.cc`);
  assert.equal(rewriteCommandRoot(`cat ${branch}/answer.cc; ls /app`, parent, branch), `cat ${branch}/answer.cc; ls ${branch}`);
  assert.equal(remapAbsolutePath(`${branch}/answer.cc`, branch, parent), "/app/answer.cc");
});

test("an early partial threshold waits for the minimum, which triggers the join without new scores", () => {
  const reasons = [];
  const barrier = createJoinBarrier({ branchCount: 4, mergeAfterSubmissions: 2, minExploreSeconds: 600,
    onJoin: (reason) => reasons.push(reason) });
  barrier.observe({ index: 1, submission: { comparisonScore: 0.2 } });
  barrier.observe({ index: 2, submission: { comparisonScore: 0.4 } });
  assert.equal(barrier.reason, undefined);
  barrier.observe({ index: 3, submission: { comparisonScore: 0.9 } });
  assert.equal(barrier.submittedCount, 3);
  assert.equal(barrier.reason, undefined);
  barrier.allowThresholdMerge();
  barrier.allowThresholdMerge();
  barrier.expire();
  assert.deepEqual(reasons, ["submission-threshold"]);
});

test("reaching the minimum alone does not merge; a later score can satisfy the threshold", () => {
  const barrier = createJoinBarrier({ branchCount: 3, mergeAfterSubmissions: 2, minExploreSeconds: 600, onJoin() {} });
  barrier.allowThresholdMerge();
  barrier.observe({ index: 1, submission: { comparisonScore: 0.4 } });
  assert.equal(barrier.reason, undefined);
  barrier.observe({ index: 2, submission: { comparisonScore: 0.9 } });
  assert.equal(barrier.reason, "submission-threshold");
});

test("all scored branches, the hard deadline, and cancellation do not wait for the minimum", () => {
  for (const threshold of [0, 1]) {
    const barrier = createJoinBarrier({ branchCount: 2, mergeAfterSubmissions: threshold, minExploreSeconds: 600, onJoin() {} });
    barrier.observe({ index: 1, submission: { comparisonScore: 0.4 } });
    assert.equal(barrier.reason, undefined);
    barrier.observe({ index: 2, submission: { comparisonScore: 0.9 } });
    assert.equal(barrier.reason, "submission-threshold");
  }
  for (const [operation, reason] of [["expire", "deadline"], ["abort", "aborted"]]) {
    const barrier = createJoinBarrier({ branchCount: 3, mergeAfterSubmissions: 1, minExploreSeconds: 600, onJoin() {} });
    barrier.observe({ index: 1, submission: { comparisonScore: 0.4 } });
    barrier[operation]();
    barrier.allowThresholdMerge();
    assert.equal(barrier.reason, reason);
  }
});

test("zero threshold waits for all branches; deadline and abort work without submissions", () => {
  const reasons = [];
  const barrier = createJoinBarrier({ branchCount: 2, mergeAfterSubmissions: 0, successScoreThreshold: 1, onJoin: (reason) => reasons.push(reason) });
  barrier.observe({ index: 1, submission: { comparisonScore: 1 } });
  assert.equal(barrier.reason, undefined);
  barrier.expire();
  barrier.observe({ index: 2, submission: { comparisonScore: 1 } });
  assert.deepEqual(reasons, ["deadline"]);
  const aborted = createJoinBarrier({ branchCount: 1, mergeAfterSubmissions: 0, onJoin() {} });
  aborted.abort();
  assert.equal(aborted.reason, "aborted");
});

test("tree settings default off, persist independently, and reject invalid limits", (t) => {
  const cwd = mkdtempSync(join(tmpdir(), "pi-tree-config-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  mkdirSync(join(cwd, ".pi"));
  writeFileSync(join(cwd, ".pi", "settings.json"), JSON.stringify({ "interactive-tasks": submissionConfig }));
  const config = createInteractiveConfig();
  config.load(cwd);
  assert.equal(config.value.features.treeJoin, false);
  assert.equal(config.value.features.treeJoinFreeExplore, true);
  config.save({ features: { treeJoinFreeExplore: false } });
  assert.equal(config.load(cwd).features.treeJoinFreeExplore, false);
  assert.throws(() => config.save({ features: { treeJoinFreeExplore: "true" } }), /treeJoinFreeExplore/);
  assert.equal(config.value.treeJoin.minExploreSeconds, 0);
  assert.equal(config.value.treeJoin.compactionExtraReserveTokens, 8192);
  assert.equal(config.value.treeJoin.successScoreThreshold, 0.99);
  config.save({ features: { treeJoin: true }, treeJoin: { branches: 4, mergeAfterSubmissions: 2, mergeAfterSeconds: 30, minExploreSeconds: 10 } });
  assert.equal(config.value.features.requireSubmit, true);
  assert.equal(config.load(cwd).treeJoin.mergeAfterSeconds, 30);
  assert.equal(config.value.treeJoin.minExploreSeconds, 10);
  for (const patch of [{ branches: 0 }, { branches: 9 }, { branches: 1.5 }, { mergeAfterSeconds: 0 }, { mergeAfterSubmissions: -1 }, { mergeAfterSubmissions: 5 },
    { minExploreSeconds: -1 }, { minExploreSeconds: 0.5 }, { minExploreSeconds: "10" }, { minExploreSeconds: 31 }, { mergeAfterSeconds: 9 },
    { compactionExtraReserveTokens: -1 }, { compactionExtraReserveTokens: 1.5 }, { compactionExtraReserveTokens: "8192" },
    { successScoreThreshold: -0.1 }, { successScoreThreshold: 1.01 }, { successScoreThreshold: "0.99" }, { successScoreThreshold: null }])
    assert.throws(() => config.save({ treeJoin: patch }), /treeJoin\./);
  config.save({ treeJoin: { minExploreSeconds: 30 } });
  config.save({ treeJoin: { minExploreSeconds: 0 } });
  config.save({ treeJoin: { compactionExtraReserveTokens: 0 } });
  assert.equal(config.load(cwd).treeJoin.compactionExtraReserveTokens, 0);
  config.save({ treeJoin: { successScoreThreshold: 0.85 } });
  assert.equal(config.load(cwd).treeJoin.successScoreThreshold, 0.85);
});

test("code formats four significant figures and inserts authoritative per-branch scores", () => {
  for (const [value, expected] of [[6.25, "6.250/100"], [0.00125, "0.001250/100"], [74.05128459, "74.05/100"],
    [100, "100.0/100"], [0, "0.000/100"], [undefined, "unscored"], [NaN, "unscored"]])
    assert.equal(formatTreeScore(value), expected);
  const branch = { index: 4, submission: { rawScore: 0.00125 } };
  for (const text of ["- B4: Tested the wrong model.", "B4: Tested the wrong model.", "- **Branch 4:** Tested the wrong model."])
    assert.equal(formatBranchLesson(branch, text), "- B4 (raw score 0.001250/100): Tested the wrong model.");
  assert.equal(formatBranchLesson({ index: 2 }, "B2: Not submitted."), "- B2 (raw score unscored): Not submitted.");
  const long = formatBranchLesson(branch, "x".repeat(2000));
  assert.equal(long.length, 1200);
  assert.ok(long.endsWith("…"));
});

test("strict success threshold precedes minimum exploration and submission count, without rounding", () => {
  const reasons = [];
  const barrier = createJoinBarrier({ branchCount: 4, mergeAfterSubmissions: 4, minExploreSeconds: 1800,
    onJoin: (reason) => reasons.push(reason) });
  barrier.observe({ index: 1, submission: { comparisonScore: 0.99 } });
  assert.equal(barrier.reason, undefined);
  const success = { index: 2, submission: { comparisonScore: 0.99000001 } };
  barrier.observe(success);
  assert.equal(barrier.successfulBranch, success);
  assert.equal(barrier.reason, "success-threshold");
  barrier.observe({ index: 3, submission: { comparisonScore: 1 } });
  barrier.expire();
  barrier.allowThresholdMerge();
  assert.deepEqual(reasons, ["success-threshold"]);
  const custom = createJoinBarrier({ branchCount: 3, mergeAfterSubmissions: 0, successScoreThreshold: 0.85, onJoin() {} });
  custom.observe({ index: 1, submission: { comparisonScore: 0.86 } });
  assert.equal(custom.reason, "success-threshold");
  const cancelled = createJoinBarrier({ branchCount: 3, mergeAfterSubmissions: 0, onJoin() {} });
  cancelled.abort();
  cancelled.observe({ index: 1, submission: { comparisonScore: 1 } });
  assert.equal(cancelled.reason, "aborted");
  assert.equal(cancelled.successfulBranch, undefined);
});
