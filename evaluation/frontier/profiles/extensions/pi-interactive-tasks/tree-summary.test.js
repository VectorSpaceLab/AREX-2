import assert from "node:assert/strict";
import test from "node:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, chmodSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sdk } from "../test-support/sdk.js";

test("loser summary preserves the exact request prefix and honors subsequent native compaction", {
  skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT",
}, async (t) => {
  const { branchContextPath, saveBranchSummaryContext, loadBranchSummaryContext } = await import("./tree-summary.js");
  const cwd = mkdtempSync(join(tmpdir(), "pi-tree-summary-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const manager = sdk.SessionManager.create(cwd, join(cwd, "sessions"));
  const user = (text) => ({ role: "user", content: [{ type: "text", text }], timestamp: Date.now() });
  const assistant = (text) => ({ role: "assistant", content: [{ type: "text", text }], timestamp: Date.now(), stopReason: "stop" });
  manager.appendMessage(user("OLD_EARLY_HISTORY " + "history ".repeat(3000)));
  manager.appendMessage(assistant("OLD_ASSISTANT_RESPONSE"));
  const pi = { getAllTools: () => [{ name: "bash", description: "Branch bash", parameters: { type: "object" } }], getActiveTools: () => ["bash"] };
  const ctx = { sessionManager: manager, getSystemPrompt: () => "EXACT CHILD SYSTEM" };
  const prefix = sdk.buildSessionContext(manager.getEntries(), manager.getLeafId()).messages;
  saveBranchSummaryContext(pi, ctx, prefix, branchContextPath(cwd, 1));
  assert.equal(statSync(branchContextPath(cwd, 1)).mode & 0o777, 0o644);
  manager.appendMessage(user("LATEST_JUDGE_EVIDENCE"));
  const branch = { index: 1, sessionFile: manager.getSessionFile() };
  const full = await loadBranchSummaryContext(branch, cwd);
  assert.deepEqual(full.messages.slice(0, prefix.length), prefix);
  assert.equal(full.messages.length, prefix.length + 1);
  assert.match(JSON.stringify(full.messages.at(-1)), /LATEST_JUDGE_EVIDENCE/);
  assert.equal(full.snapshot.systemPrompt, "EXACT CHILD SYSTEM");
  const kept = manager.appendMessage(user("KEPT_RECENT_USER"));
  manager.appendCompaction("NATIVE_COMPACTED_MEMORY", kept, 30000);
  manager.appendMessage(assistant("POST_COMPACTION_RESPONSE"));
  const compacted = await loadBranchSummaryContext(branch, cwd);
  assert.match(JSON.stringify(compacted.messages), /NATIVE_COMPACTED_MEMORY/);
  assert.match(JSON.stringify(compacted.messages), /KEPT_RECENT_USER/);
  assert.doesNotMatch(JSON.stringify(compacted.messages), /OLD_EARLY_HISTORY|OLD_ASSISTANT_RESPONSE|LATEST_JUDGE_EVIDENCE/);
  chmodSync(branchContextPath(cwd, 1), 0o600);
  saveBranchSummaryContext(pi, ctx, compacted.messages, branchContextPath(cwd, 1));
  assert.equal(statSync(branchContextPath(cwd, 1)).mode & 0o777, 0o644,
    "atomic replacement must use the readable mode even when the old snapshot was private");
  manager.appendMessage(user("NEW_JUDGE_EVIDENCE"));
  const updated = await loadBranchSummaryContext(branch, cwd);
  assert.deepEqual(updated.messages.slice(0, compacted.messages.length), compacted.messages);
  assert.equal(updated.messages.length, compacted.messages.length + 1);
});

test("cleanup removes temporary branch contexts and only a proven duplicate winner audit", {
  skip: sdk ? false : "Install Pi or set PI_TEST_SDK_ROOT",
}, async (t) => {
  const { cleanupTreeArtifacts } = await import("./tree-summary.js");
  const runRoot = mkdtempSync(join(tmpdir(), "pi-tree-cleanup-"));
  t.after(() => rmSync(runRoot, { recursive: true, force: true }));
  mkdirSync(join(runRoot, "sessions"));
  const source = join(runRoot, "sessions", "original.jsonl"), destination = join(runRoot, "main.jsonl");
  const audit = join(runRoot, "winner-session.jsonl");
  writeFileSync(source, "original winner history");
  writeFileSync(destination, "winner history plus main continuation");
  writeFileSync(audit, readFileSync(source));
  for (const name of ["branch-1-summary-context.json", "branch-2-summary-context.json", "branch-1-summary-context.json.a123-456.tmp",
    "branch-3-summary-context.json", "branch-1-result.json", "loser-summaries.json", "notes-summary-context.json"])
    writeFileSync(join(runRoot, name), "keep or discard by exact name");
  const state = { runRoot, branchCount: 2, sessionCopy: { source, destination } };
  const result = await cleanupTreeArtifacts(state);
  assert.deepEqual(result.errors, []);
  assert.equal(result.removed.length, 4);
  for (const name of ["branch-1-summary-context.json", "branch-2-summary-context.json", "branch-1-summary-context.json.a123-456.tmp", "winner-session.jsonl"])
    assert.ok(!existsSync(join(runRoot, name)), name);
  for (const name of ["branch-3-summary-context.json", "branch-1-result.json", "loser-summaries.json", "notes-summary-context.json"])
    assert.ok(existsSync(join(runRoot, name)), name);
  assert.equal(readFileSync(source, "utf8"), "original winner history");
  assert.equal(readFileSync(destination, "utf8"), "winner history plus main continuation");
  assert.deepEqual(await cleanupTreeArtifacts(state), { removed: [], errors: [] }, "cleanup is idempotent on resume");
  writeFileSync(audit, "unique history not in the retained original");
  assert.deepEqual(await cleanupTreeArtifacts(state), { removed: [], errors: [] });
  assert.ok(existsSync(audit), "never remove an audit whose contents cannot be proven redundant");
});
