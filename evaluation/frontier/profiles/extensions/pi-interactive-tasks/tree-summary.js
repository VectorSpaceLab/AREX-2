import { readFile, readdir, unlink, writeFile } from "node:fs/promises";
import { writeFileSync, renameSync } from "node:fs";
import { join } from "node:path";
import { uuidv7 } from "@earendil-works/pi-ai";
import { buildSessionContext, SessionManager } from "@earendil-works/pi-coding-agent";
import { normalizeThinkingHistory } from "../pi-small-model-helper/thinking-recovery.js";
import { summaryToolDefinitions, summarizeBranchForTraining } from "./core.js";
import { deterministicLoserSummary, formatBranchLesson, LOSER_SUMMARY_CHARS_PER_BRANCH } from "./tree-core.js";

export function branchContextPath(runRoot, index) {
  return join(runRoot, `branch-${index}-summary-context.json`);
}

/** Request-prefix snapshots are temporary: remove them before the parent can act. */
export async function cleanupTreeArtifacts({ runRoot, branchCount, sessionCopy }) {
  const result = { removed: [], errors: [] };
  if (!runRoot || !Number.isInteger(branchCount) || branchCount < 1 || branchCount > 8) return result;
  const remove = async (path) => {
    try { await unlink(path); result.removed.push(path); }
    catch (error) { if (error.code !== "ENOENT") result.errors.push({ path, error: error.message }); }
  };
  try {
    // Include interrupted atomic-write temporaries, but no source, score, or
    // session files. Only this run's configured branch indices are eligible.
    for (const name of await readdir(runRoot)) {
      const match = name.match(/^branch-([1-8])-summary-context\.json(?:\.[0-9a-f-]+\.tmp)?$/);
      if (match && Number(match[1]) <= branchCount) await remove(join(runRoot, name));
    }
  } catch (error) { if (error.code !== "ENOENT") result.errors.push({ path: runRoot, error: error.message }); }
  // Older versions made an extra byte-for-byte copy of the original winner
  // session. Drop it on resume only when that retained original still matches.
  const auditCopy = join(runRoot, "winner-session.jsonl");
  if (sessionCopy?.source && sessionCopy.source !== auditCopy && sessionCopy.destination !== auditCopy) {
    try {
      const [audit, original] = await Promise.all([readFile(auditCopy), readFile(sessionCopy.source)]);
      if (audit.equals(original)) await remove(auditCopy);
    } catch (error) { if (error.code !== "ENOENT") result.errors.push({ path: auditCopy, error: error.message }); }
  }
  return result;
}

/** Save the actual child request prefix after the helper's context hooks. No credentials. */
export function saveBranchSummaryContext(pi, ctx, messages, path) {
  const snapshot = {
    schemaVersion: 1,
    sessionId: ctx.sessionManager.getSessionId(),
    leafId: ctx.sessionManager.getLeafId(),
    systemPrompt: ctx.getSystemPrompt(),
    tools: summaryToolDefinitions(pi),
    messages,
  };
  const temporary = `${path}.${uuidv7()}.tmp`;
  writeFileSync(temporary, JSON.stringify(snapshot), { flag: "wx", mode: 0o644 });
  renameSync(temporary, path);
}

export async function loadBranchSummaryContext(branch, runRoot) {
  if (!branch.sessionFile) throw new Error("Branch has no persisted session");
  const manager = SessionManager.open(branch.sessionFile);
  const snapshot = JSON.parse(await readFile(branchContextPath(runRoot, branch.index), "utf8"));
  if (snapshot.sessionId !== manager.getSessionId() || !Array.isArray(snapshot.messages) ||
      typeof snapshot.systemPrompt !== "string" || !Array.isArray(snapshot.tools)) {
    throw new Error("Branch summary context does not match its session");
  }
  const path = manager.getBranch();
  const prefixEnd = snapshot.leafId == null ? -1 : path.findIndex((entry) => entry.id === snapshot.leafId);
  if (snapshot.leafId != null && prefixEnd < 0) throw new Error("Branch request prefix is not on the active session path");
  const suffix = path.slice(prefixEnd + 1);
  // Preserve the last request exactly, then include results persisted since that
  // request (including the first scored tool result). Honor real Pi compactions,
  // but never serialize the conversation or take a character-limited tail.
  const messages = suffix.some((entry) => entry.type === "compaction")
    ? buildSessionContext(manager.getEntries(), manager.getLeafId()).messages
    : [...snapshot.messages, ...buildSessionContext(suffix).messages];
  return { manager, snapshot, messages: normalizeThinkingHistory(messages) };
}

function addUsage(total, usage) {
  for (const [key, value] of Object.entries(usage ?? {})) {
    if (typeof value === "number") total[key] = (total[key] ?? 0) + value;
    else if (value && typeof value === "object") addUsage(total[key] ??= {}, value);
  }
  return total;
}

async function summarizeFinishedBranch(pi, ctx, branch, runRoot, maxRetries) {
  const startedAt = new Date().toISOString();
  let result;
  try {
    ctx.signal?.throwIfAborted();
    const { manager, snapshot, messages } = await loadBranchSummaryContext(branch, runRoot);
    const prompt = [
      `Summarize ONLY this completed exploration branch B${branch.index} as evidence-based lessons for the later tree join.`,
      "The winning branch may not have been selected yet. Summarize this branch on its own evidence; do not assume it is a losing or incorrect branch.",
      `This branch's judge evidence: ${JSON.stringify({ rawScore: branch.submission?.rawScore,
        detail: branch.submission?.detail, metrics: branch.submission?.metrics,
        stopReason: branch.stopReason, error: branch.error })}`,
      `Emit exactly one bullet beginning "- B${branch.index}:" and at most ${LOSER_SUMMARY_CHARS_PER_BRANCH} characters including that prefix. Use complete sentences, no ellipses.`,
      "Preserve the attempted approach, concrete failed assumptions or changes, judge evidence, uncertainty, and what not to repeat. Do not restate the problem or reproduce code.",
      "A partial score, generic Wrong Answer, or zero perfect cases alone does not prove invalid output or identify a root cause. Unscored, timed-out and tied branches are not proven incorrect. Label hypotheses explicitly.",
    ].join("\n\n");
    const generated = await summarizeBranchForTraining(pi,
      { ...ctx, getSystemPrompt: () => snapshot.systemPrompt }, manager, manager.getLeafId(), prompt,
      `tree completed branch B${branch.index} summary`, maxRetries,
      { historyMessages: messages, tools: snapshot.tools });
    result = { index: branch.index, summary: formatBranchLesson(branch, generated.summary),
      rawSummary: generated.summary, usage: generated.usage, request: generated.request };
  } catch (error) {
    result = { index: branch.index, summary: deterministicLoserSummary([branch]), error: error.message,
      cancelled: ctx.signal?.aborted || undefined };
  }
  result = { ...result, branchFinishedAt: branch.finishedAt, startedAt, completedAt: new Date().toISOString() };
  try {
    const auditFile = join(runRoot, `branch-${branch.index}-summary.json`);
    await writeFile(auditFile, JSON.stringify(result, null, 2) + "\n", { mode: 0o644 });
    result.auditFile = auditFile;
  } catch (error) { result.auditError = error.message; }
  return result;
}

/** Start at branch exit, not at join; only selection/collection waits for the barrier. */
export function createBranchSummaries(pi, ctx, runRoot, maxRetries) {
  const tasks = new Map();
  let closed = false;
  return {
    start(branch) {
      if (closed || ctx.signal?.aborted || tasks.has(branch.index)) return;
      const controller = new AbortController();
      const signal = ctx.signal ? AbortSignal.any([ctx.signal, controller.signal]) : controller.signal;
      // Attach a rejection handler immediately, even though this job may only
      // be collected much later. Summary failures must never break exploration.
      const promise = summarizeFinishedBranch(pi, { ...ctx, signal }, branch, runRoot, maxRetries)
        .catch((error) => ({ index: branch.index, summary: deterministicLoserSummary([branch]),
          error: error.message, cancelled: signal.aborted || undefined }));
      tasks.set(branch.index, { promise, controller });
    },
    cancel(reason, index) {
      if (index === undefined) closed = true;
      for (const [branchIndex, task] of tasks) {
        if (index === undefined || index === branchIndex) task.controller.abort(reason);
      }
    },
    async collect(losers) {
      const results = await Promise.all(losers.map((branch) => tasks.get(branch.index)?.promise
        ?? { index: branch.index, summary: deterministicLoserSummary([branch]), error: "Branch summary was not started" }));
      ctx.signal?.throwIfAborted();
      return await writeLoserSummaries(results, runRoot);
    },
    async settle() { await Promise.allSettled([...tasks.values()].map((task) => task.promise)); },
  };
}

async function writeLoserSummaries(results, runRoot) {
  const auditFile = join(runRoot, "loser-summaries.json");
  await writeFile(auditFile, JSON.stringify(results, null, 2) + "\n", { mode: 0o644 });
  return {
    summary: results.length ? results.map((result) => result.summary).join("\n") : "- No discarded branches.",
    usage: results.reduce((usage, result) => addUsage(usage, result.usage), {}),
    error: results.filter((result) => result.error).map((result) => `B${result.index}: ${result.error}`).join("; ") || undefined,
    auditFile,
  };
}
