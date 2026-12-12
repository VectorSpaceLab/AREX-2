/**
 * Initial exploration is part of interactive-tasks. Children publish its persisted
 * evaluation records; the parent copies and compacts the winning session.
 */
import { spawn } from "node:child_process";
import { access, chmod, cp, mkdir, readFile, readdir, rename, writeFile } from "node:fs/promises";
import { constants as fsConstants, createWriteStream, existsSync, writeFileSync, renameSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { uuidv7 } from "@earendil-works/pi-ai";
import { buildSessionContext, SettingsManager } from "@earendil-works/pi-coding-agent";
import { findService, publishService } from "../pi-small-model-helper/continuation.js";
import { chooseWinningBranch, createJoinBarrier, formatTreeScore,
  remapAbsolutePath, replaceStringsDeep, rewriteCommandRoot } from "./tree-core.js";
import { branchContextPath, cleanupTreeArtifacts, createBranchSummaries, saveBranchSummaryContext } from "./tree-summary.js";
import { copyWinnerWorkspace, winnerWorkspaceNotice } from "./tree-workspace.js";

const EXTENSION_ID = "pi-tree-first-submit-join";
export const STATE_ENTRY = `${EXTENSION_ID}-state`;
const MERGE_MESSAGE = `${EXTENSION_ID}-merge`;
const CHILD_ENV = "PI_TREE_JOIN_CHILD";
const CHILD_BRANCH_ROOT_ENV = "PI_TREE_JOIN_BRANCH_ROOT";
const CHILD_PARENT_ROOT_ENV = "PI_TREE_JOIN_PARENT_ROOT";
const CHILD_RUN_ROOT_ENV = "PI_TREE_JOIN_RUN_ROOT";
const MAX_CAPTURED_STDERR_CHARS = 16_000;
const INTERACTIVE_EXTENSION_PATH = fileURLToPath(new URL("./index.js", import.meta.url));

function parseBoundedInteger(value, fallback, maximum, minimum = 1) {
  const parsed = Number.parseInt(String(value ?? ""), 10);
  if (!Number.isInteger(parsed) || parsed < minimum) return fallback;
  return Math.min(parsed, maximum);
}

function safeName(value, fallback) {
  const cleaned = String(value ?? "")
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/^[.-]+|[.-]+$/g, "")
    .slice(0, 96);
  return cleaned || fallback;
}

function isInside(candidate, directory) {
  const relative = candidate.slice(directory.length);
  return (
    candidate === directory ||
    (candidate.startsWith(directory) && relative.startsWith(sep))
  );
}

function branchStrategy(index) {
  const strategies = [
    "Correctness-first: derive invariants and a proof, then implement the simplest viable algorithm.",
    "Alternative formulation: challenge the obvious approach, emphasize constraints, adversarial cases, and asymptotics.",
    "Rapid baseline: immediately write the simplest valid candidate and submit it; do not run extended analysis or optimization before the grade.",
    "Validation-first: build a brute-force oracle and randomized cross-check before committing to the optimized solution.",
    "Boundary specialist: focus on integer limits, minimal cases, indexing, and hidden format traps.",
    "Performance specialist: derive tight complexity bounds and stress the likely bottleneck.",
    "Proof critic: independently falsify assumptions and seek counterexamples before coding.",
    "Synthesis branch: combine simple correct components while avoiding speculative complexity.",
  ];
  return strategies[(index - 1) % strategies.length];
}


function branchPrompt(index, count, branchRoot, event, config) {
  const source = config.detection.defaultSolutionPath || "the source file required by the task";
  const freeExplore = config.features.treeJoinFreeExplore;
  return [
    `You are independent exploration branch ${index}/${count}.`,
    branchStrategy(index),
    `Your isolated working directory is ${branchRoot}. Keep all mutable work here.`,
    `Prepare ${source} and obtain ${freeExplore ? "real evaluations" : "one real evaluation"} using the task's configured submission procedure.`,
    config.prompts.continuation || "Use the configured evaluator to submit the finished source.",
    freeExplore
      ? "Explore freely: test ideas, improve your solution, and submit as often as useful. Low-score restarts and plateau rewinds follow the configured policy. Finish when you decide this branch is done; the controller may stop exploration at the join deadline or when another branch satisfies a join condition. The best evaluated candidate from this branch is retained."
      : "Work promptly toward a first evaluated candidate. The controller stops this branch after its first scored result; further improvements happen after the merge.",
    `Original task:\n${event.prompt}`,
  ].join("\n\n");
}

function childSystemPrompt(systemPrompt, parentRoot, branchRoot, freeExplore) {
  return [
    systemPrompt.split(parentRoot).join(branchRoot),
    "",
    "# Tree branch isolation",
    `This is an isolated branch rooted at ${branchRoot}.`,
    `Any historical reference to ${parentRoot} means this branch root, except that the controller supplies the real submit transport.`,
    freeExplore
      ? "Explore, test, and submit repeatedly as useful, following the configured restart policies. End this branch when you decide exploration is complete. Never modify the parent workspace."
      : "Reach one graded submit result and then stop. Never modify the parent workspace.",
  ].join("\n");
}

function shellQuote(value) {
  return `'${String(value).replaceAll("'", `'\"'\"'`)}'`;
}

async function writeBranchSubmitWrapper(branchRoot, submitScript, solutionPath) {
  const wrapper = join(branchRoot, "submit.sh");
  const contents = [
    "#!/usr/bin/env bash",
    "set -Eeuo pipefail",
    "if (( $# == 0 )); then",
    `  exec bash ${shellQuote(submitScript)} ${shellQuote(solutionPath)}`,
    "fi",
    `exec bash ${shellQuote(submitScript)} \"$@\"`,
    "",
  ].join("\n");
  await writeFile(wrapper, contents, { encoding: "utf8", mode: 0o755 });
}

async function prepareBranchWorkspace(
  parentRoot,
  branchRoot,
  runRoot,
  submitScript,
  solutionPath,
) {
  await mkdir(branchRoot, { recursive: true });
  const copyOptions = {
    recursive: true,
    dereference: true,
    force: false,
    errorOnExist: false,
    filter(source) {
      const resolved = resolve(source);
      if (isInside(resolved, runRoot)) return false;
      const name = basename(resolved);
      return name !== ".git" && name !== "node_modules";
    },
  };
  // Copy entries separately: fs.cp rejects copying a directory into itself
  // before applying its filter when the configured audit root is inside cwd.
  for (const name of await readdir(parentRoot)) {
    const source = join(parentRoot, name);
    if (name === ".git" || name === "node_modules" || isInside(runRoot, source)) continue;
    await cp(source, join(branchRoot, name), copyOptions);
  }
  if (submitScript) await writeBranchSubmitWrapper(branchRoot, submitScript, solutionPath);
}

async function writeForkPointSnapshot(
  ctx,
  snapshotPath,
  parentRoot,
  parentSessionFile,
) {
  const header = ctx.sessionManager.getHeader();
  if (!header) throw new Error("Parent session has no in-memory header");
  const snapshotHeader = {
    ...header,
    id: uuidv7(),
    timestamp: new Date().toISOString(),
    cwd: parentRoot,
    parentSession: parentSessionFile,
  };
  const lines = [snapshotHeader, ...ctx.sessionManager.getBranch()]
    .map((entry) => JSON.stringify(entry))
    .join("\n");
  await writeFile(snapshotPath, `${lines}\n`, {
    encoding: "utf8",
    mode: 0o644,
    flag: "wx",
  });
}

function getPiInvocation(args) {
  const configured = process.env.PI_TREE_JOIN_PI_COMMAND?.trim();
  if (configured) return { command: configured, args };

  const currentScript = process.argv[1];
  const isBunVirtualScript = currentScript?.startsWith("/$bunfs/root/");
  if (currentScript && !isBunVirtualScript && existsSync(currentScript)) {
    return { command: process.execPath, args: [currentScript, ...args] };
  }

  const executable = basename(process.execPath).toLowerCase();
  if (!/^(node|bun)(\.exe)?$/.test(executable)) {
    return { command: process.execPath, args };
  }
  return { command: "pi", args };
}

function appendCapturedMessage(messages, message) {
  if (!message || typeof message !== "object") return;
  const identity = JSON.stringify([
    message.role,
    message.timestamp,
    message.toolCallId,
    message.customType,
    message.content,
  ]);
  if (messages.some((candidate) => candidate.__treeIdentity === identity)) return;
  Object.defineProperty(message, "__treeIdentity", {
    value: identity,
    enumerable: false,
  });
  messages.push(message);
}

function signalProcess(processHandle, signal) {
  if (!processHandle.pid) return;
  try {
    // An exited group leader may still have live tool subprocesses.
    if (process.platform !== "win32") process.kill(-processHandle.pid, signal);
    else if (processHandle.exitCode === null) processHandle.kill(signal);
  } catch {
    try {
      processHandle.kill(signal);
    } catch {
      // Process already exited.
    }
  }
}

async function locateSessionFile(sessionDirectory, sessionId) {
  let names;
  try {
    names = await readdir(sessionDirectory);
  } catch {
    return undefined;
  }
  for (const name of names) {
    if (!name.endsWith(".jsonl")) continue;
    const candidate = join(sessionDirectory, name);
    try {
      const firstLine = (await readFile(candidate, "utf8")).split("\n", 1)[0];
      const header = JSON.parse(firstLine);
      if (header?.type === "session" && header.id === sessionId) return candidate;
    } catch {
      // Ignore unrelated or incomplete session files.
    }
  }
  return undefined;
}


export function buildChildArgs(options) {
  const args = ["--mode", "json", "--no-extensions", "--extension", INTERACTIVE_EXTENSION_PATH,
    "--no-skills", "--no-prompt-templates", "--no-themes", "--no-context-files",
    "--system-prompt", options.systemPrompt, "--session-dir", options.sessionDirectory];
  if (options.forkSourceFile) args.push("--fork", options.forkSourceFile);
  args.push("--session-id", options.sessionId, "--name", `tree-branch-${options.index}`, "--model", options.model);
  if (options.thinkingLevel) args.push("--thinking", options.thinkingLevel);
  if (options.tools.length) args.push("--tools", options.tools.join(","));
  for (const path of options.imagePaths ?? []) args.push(`@${path}`);
  args.push("--print", options.prompt);
  return args;
}

function captureJsonEvent(line, branch) {
  let event;
  try { event = JSON.parse(line); } catch { return; }
  if (["message_end", "tool_result_end"].includes(event.type) && event.message) {
    appendCapturedMessage(branch.messages, event.message);
    if (event.message.role === "assistant" && event.message.stopReason === "error")
      branch.lastModelError = event.message.errorMessage || "Child model request failed";
  }
}

export async function runBranch(options, activeProcesses, barrier, liveBranches) {
  const branch = {
    index: options.index, sessionId: options.sessionId, workspace: options.branchRoot,
    messages: [], reachedBarrier: false, stderr: "", startedAt: new Date().toISOString(),
    stderrLog: join(options.branchRoot, "pi-stderr.log"),
  };
  liveBranches.push(branch);
  if (barrier.reason) {
    branch.error = `Not started: join already triggered (${barrier.reason})`;
    return branch;
  }
  const eventLog = createWriteStream(join(options.branchRoot, "pi-events.jsonl"), { flags: "wx", mode: 0o644 });
  const stderrLog = createWriteStream(branch.stderrLog, { flags: "wx", mode: 0o644 });
  const invocation = getPiInvocation(buildChildArgs(options));
  branch.invocation = { command: invocation.command };
  await new Promise((resolveBranch) => {
    const child = spawn(invocation.command, invocation.args, {
      cwd: options.branchRoot, detached: process.platform !== "win32", shell: false,
      env: { ...process.env, [CHILD_ENV]: "1", [CHILD_BRANCH_ROOT_ENV]: options.branchRoot,
        [CHILD_PARENT_ROOT_ENV]: options.parentRoot, [CHILD_RUN_ROOT_ENV]: options.runRoot,
        PI_TREE_JOIN_BRANCH_INDEX: String(options.index) },
      stdio: ["ignore", "pipe", "pipe"],
    });
    activeProcesses.add(child);
    let stdoutBuffer = "", finished = false, stopping = false, graceTimer, killTimer, pollTimer, reading;
    branch.requestStop = (reason = "first-submission") => {
      if (finished || stopping) return;
      stopping = true;
      branch.stopReason = reason;
      branch.stopRequestedAt = new Date().toISOString();
      branch.timedOut = reason === "deadline";
      graceTimer = setTimeout(() => {
        signalProcess(child, "SIGTERM");
        killTimer = setTimeout(() => signalProcess(child, "SIGKILL"), 5_000);
      }, reason === "first-submission" ? 250 : 0);
    };
    function checkResult() {
      if (branch.reachedBarrier && !options.freeExplore) return Promise.resolve();
      if (reading) return reading;
      reading = (async () => {
        try {
          const record = JSON.parse(await readFile(options.resultPath, "utf8"));
          if (!record.parsedScore || !Number.isFinite(record.comparisonScore))
            throw new Error("Invalid interactive-tasks evaluation record");
          if (!branch.submission || record.rawScore > branch.submission.rawScore) branch.submission = record;
          branch.reachedBarrier = true;
          barrier.observe(branch);
          if (!options.freeExplore) branch.requestStop?.();
        } catch (error) {
          if (error.code !== "ENOENT") {
            branch.error = `Cannot read branch evaluation: ${error.message}`;
            branch.requestStop?.("invalid-evaluation");
          }
        }
      })().finally(() => { reading = undefined; });
      return reading;
    }
    async function finish(code, error) {
      if (finished) return;
      finished = true;
      clearInterval(pollTimer);
      clearTimeout(graceTimer);
      clearTimeout(killTimer);
      // A poll may have opened the previous atomic result just before the
      // child's final improvement. Drain it, then read the final file again.
      await reading;
      await checkResult();
      activeProcesses.delete(child);
      branch.exitCode = code;
      branch.error ||= error?.message;
      if (!branch.reachedBarrier) branch.error ||= branch.lastModelError ||
        (branch.stopReason ? `Stopped at ${branch.stopReason} before a scored submission`
          : branch.stderr.trim().slice(-2000) || `Child exited with code ${code} before a scored submission`);
      branch.finishedAt = new Date().toISOString();
      branch.requestStop = undefined;
      barrier.complete(branch);
      await Promise.all([new Promise((done) => eventLog.end(done)), new Promise((done) => stderrLog.end(done))]);
      branch.sessionFile = await locateSessionFile(options.sessionDirectory, options.sessionId);
      resolveBranch();
    }
    for (const stream of [eventLog, stderrLog]) stream.on("error", (error) => {
      branch.error = error.message;
      branch.requestStop?.("log-error");
    });
    child.stdout.on("data", (chunk) => {
      const text = chunk.toString();
      eventLog.write(text);
      const lines = (stdoutBuffer + text).split("\n");
      stdoutBuffer = lines.pop() || "";
      for (const line of lines) captureJsonEvent(line, branch);
    });
    child.stderr.on("data", (chunk) => {
      stderrLog.write(chunk);
      branch.stderr = (branch.stderr + chunk.toString()).slice(-MAX_CAPTURED_STDERR_CHARS);
    });
    child.on("error", (error) => { branch.error = error.message; });
    child.on("close", (code, signal) => {
      if (stdoutBuffer.trim()) captureJsonEvent(stdoutBuffer, branch);
      branch.exitSignal = signal || undefined;
      void finish(code);
    });
    pollTimer = setInterval(() => { void checkResult(); }, 100);
    if (barrier.reason) branch.requestStop(barrier.reason);
  });
  return branch;
}

function branchPublicRecord(branch) {
  return {
    index: branch.index,
    sessionId: branch.sessionId,
    sessionFile: branch.sessionFile,
    workspace: branch.workspace,
    submission: branch.submission && Object.fromEntries(Object.entries(branch.submission).filter(([key]) => key !== "code")),
    reachedBarrier: branch.reachedBarrier,
    failure: branch.failure,
    error: branch.error,
    lastModelError: branch.lastModelError,
    exitCode: branch.exitCode,
    exitSignal: branch.exitSignal,
    timedOut: branch.timedOut,
    stopRequestedAt: branch.stopRequestedAt,
    stopReason: branch.stopReason,
    stderrLog: branch.stderrLog,
    invocation: branch.invocation,
    startedAt: branch.startedAt,
    finishedAt: branch.finishedAt,
  };
}

export async function copyWinnerSolution(winner, parentRoot, defaultSolutionPath) {
  const record = winner.submission;
  if (typeof record?.code !== "string" || !record.code.length || !record.solutionPath)
    throw new Error("Winning evaluation has no captured source; cannot restore the evaluated candidate");
  const destination = defaultSolutionPath ? resolve(parentRoot, defaultSolutionPath)
    : remapAbsolutePath(resolve(record.solutionPath), winner.workspace, parentRoot);
  if (!isInside(destination, parentRoot) || destination === parentRoot)
    throw new Error(`Winning artifact is outside the parent workspace: ${destination}`);
  await mkdir(dirname(destination), { recursive: true });
  const temporary = join(dirname(destination), `.pi-tree-winner-${uuidv7()}.tmp`);
  await writeFile(temporary, record.code, { flag: "wx", mode: 0o644 });
  await rename(temporary, destination);
  return { source: record.solutionPath, destination, bytes: Buffer.byteLength(record.code) };
}

/** Build direct source links without trusting possibly edited branch working files. */
export async function collectSubmittedCandidates(branches, runRoot) {
  return Promise.all(branches.map(async (branch) => {
    const record = branch.submission;
    const candidate = { index: branch.index, rawScore: record?.rawScore,
      scored: Number.isFinite(record?.comparisonScore) };
    if (!candidate.scored) return candidate;
    try {
      if (typeof record.code !== "string")
        throw new Error("The evaluated source was not captured");
      const archived = record.snapshotCopy;
      if (archived?.copied && archived.path) {
        try {
          if (await readFile(archived.path, "utf8") === record.code)
            return { ...candidate, snapshotPath: archived.path };
        } catch { /* Missing archive: recover from the captured evaluation below. */ }
      }
      const directory = join(runRoot, "submitted-solutions");
      const snapshotPath = join(directory,
        `branch-${branch.index}-${safeName(basename(record.solutionPath || "solution.cpp"), "solution.cpp")}`);
      await mkdir(directory, { recursive: true });
      await writeFile(snapshotPath, record.code, { encoding: "utf8", flag: "wx", mode: 0o644 });
      return { ...candidate, snapshotPath };
    } catch (error) {
      // An unavailable loser artifact must not discard a successful join, or
      // advertise a mutable working file as the exact evaluated submission.
      return { ...candidate, error: error instanceof Error ? error.message : String(error) };
    }
  }));
}

/** Copy the full winner tree while retaining the main session's identity and path. */
export async function copyWinnerSession(ctx, winner, runRoot, originalEvent) {
  if (!winner.sessionFile) throw new Error("Winning branch has no persisted session");
  const parentHeader = ctx.sessionManager.getHeader();
  const parentFile = ctx.sessionManager.getSessionFile() || join(runRoot, "main-session.jsonl");
  const original = await readFile(winner.sessionFile, "utf8");
  const entries = original.trimEnd().split("\n").map((line) => JSON.parse(line));
  if (entries[0]?.type !== "session" || !entries.some((entry) => entry.type === "message" && entry.message?.role === "assistant"))
    throw new Error("Winning branch session is incomplete");
  const copied = entries.slice(1).map((entry) => {
    const relocated = replaceStringsDeep(entry, winner.workspace, ctx.cwd);
    if (entry.type === "custom" && entry.data?.parsedScore) {
      // Preserve evaluated bytes/hash and the real archived snapshot location.
      relocated.data.code = entry.data.code;
      relocated.data.snapshotCopy = entry.data.snapshotCopy;
    }
    return relocated;
  });
  // Child strategy/isolation instructions must not survive as the main task.
  const task = copied.find((entry) => entry.type === "message" && entry.message?.role === "user");
  if (task) task.message.content = [{ type: "text", text: originalEvent.prompt }, ...(originalEvent.images ?? [])];
  // Keep ancestry too: main -> winner -> fork point -> main would form a cycle.
  // The merge state records the winner's source path for navigation instead.
  const header = { ...parentHeader, cwd: ctx.cwd };
  await mkdir(dirname(parentFile), { recursive: true });
  const temporary = `${parentFile}.tree-${uuidv7()}.tmp`;
  await writeFile(temporary, [header, ...copied].map((entry) => JSON.stringify(entry)).join("\n") + "\n", { flag: "wx", mode: 0o644 });
  await rename(temporary, parentFile);
  ctx.sessionManager.setSessionFile(parentFile);
  return { source: winner.sessionFile, destination: parentFile };
}

function mergeNotice(state) {
  const candidates = state.submittedCandidates.map((candidate) =>
    `- B${candidate.index}${candidate.index === state.winner.index ? " (winner)" : ""}: raw score ${formatTreeScore(candidate.rawScore)}; ` +
    (candidate.snapshotPath ? `submitted source snapshot: ${candidate.snapshotPath}`
      : candidate.scored ? "submitted source snapshot unavailable."
        : "no scored submission; no evaluated source snapshot."));
  return [
    `Initial tree join completed. B${state.winner.index} won at raw score ${formatTreeScore(state.winner.submission.rawScore)}.`,
    `${state.solutionCopy.destination} contains the exact evaluated candidate.`,
    winnerWorkspaceNotice(state.workspaceCopy),
    "The winning session was copied to the main session and compacted with the discarded branches' lessons.",
    "Discarded-branch lessons:",
    state.loserSummary,
    "Submitted branch candidates (exact evaluated source snapshots):\n\n" + candidates.join("\n"),
    "Read the listed source snapshots directly if you need another branch's submitted code. Unscored working files are not evaluated submissions.",
    "Continue the original task from the compacted context. Inspect the restored source, improve it using the evidence, and submit normally.",
  ].join("\n\n");
}

function freshInitialSession(ctx) {
  const conversational = ctx.sessionManager
    .getBranch()
    .filter((entry) => entry.type === "message" || entry.type === "custom_message");
  const assistants = conversational.filter(
    (entry) => entry.type === "message" && entry.message?.role === "assistant",
  );
  const users = conversational.filter(
    (entry) => entry.type === "message" && entry.message?.role === "user",
  );
  // Pi emits before_agent_start before it appends the current user message.
  // A genuinely fresh parent therefore has no persisted user/assistant turns.
  return assistants.length === 0 && users.length === 0;
}

function latestState(ctx) {
  const entries = ctx.sessionManager.getBranch();
  for (let index = entries.length - 1; index >= 0; index -= 1) {
    const entry = entries[index];
    if (entry.type === "custom" && entry.customType === STATE_ENTRY) {
      return entry.data;
    }
  }
  return undefined;
}


export function registerChildIsolation(pi) {
  if (process.env[CHILD_ENV] !== "1" || findService(pi, "pi-tree-join:isolation")) return;
  publishService(pi, "pi-tree-join:isolation", {});
  const branchRoot = process.env[CHILD_BRANCH_ROOT_ENV];
  const parentRoot = process.env[CHILD_PARENT_ROOT_ENV];
  const runRoot = process.env[CHILD_RUN_ROOT_ENV];
  if (!branchRoot || !parentRoot || !runRoot) throw new Error("Tree child workspace environment is incomplete");
  pi.on("tool_call", (event) => {
    if (findService(pi, "pi-interactive-tasks:service")?.treeChildFinished)
      return { block: true, terminate: true, reason: "This tree branch has reached its evaluation stop condition and is waiting for the merge." };
    if (event.toolName === "bash") {
      event.input.command = rewriteCommandRoot(event.input.command, parentRoot, branchRoot);
      if (event.input.command?.split(branchRoot).join("").includes(runRoot))
        return { block: true, reason: "A tree branch cannot inspect sibling workspaces or branch sessions." };
    }
    for (const field of ["path", "file_path"]) {
      if (typeof event.input?.[field] !== "string") continue;
      event.input[field] = remapAbsolutePath(event.input[field], parentRoot, branchRoot);
      const path = resolve(branchRoot, event.input[field]);
      if (isInside(path, runRoot) && !isInside(path, branchRoot))
        return { block: true, reason: "A tree branch cannot inspect sibling workspaces or branch sessions." };
    }
  });
}

function branchResultPath(runRoot, index) { return join(runRoot, `branch-${index}-result.json`); }

export async function writeChildConfig(branchRoot, parentRoot, config, helperConfig, compactionSettings, model) {
  const settingsPath = join(branchRoot, ".pi", "settings.json");
  let settings = {};
  try { settings = JSON.parse(await readFile(settingsPath, "utf8")); }
  catch (error) { if (error.code !== "ENOENT") throw error; }
  const childConfig = replaceStringsDeep(config, parentRoot, branchRoot);
  // A literal workspace prefix inside a regex needs regex escaping after relocation.
  const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  for (const key of ["invocationRegex", "feedbackRegex", "answerRegex"]) {
    const spec = config.detection[key];
    const rewrite = (source) => source.split(source.includes(escape(parentRoot)) ? escape(parentRoot) : parentRoot).join(escape(branchRoot));
    if (typeof spec === "string") childConfig.detection[key] = rewrite(spec);
    else if (spec) childConfig.detection[key] = { ...spec, source: rewrite(spec.source) };
  }
  childConfig.features.treeJoin = false;
  if (!childConfig.features.treeJoinFreeExplore) {
    childConfig.policy.plateauMaxRewinds = 0;
    childConfig.policy.lowScoreMaxRestarts = 0;
  }
  settings["interactive-tasks"] = childConfig;
  if (helperConfig) settings["small-model-helper"] = helperConfig;
  if (compactionSettings) {
    // Pi 0.84.3's getCompactionSettings() ignores per-model overrides.
    const key = model && `${model.provider}/${model.id}`;
    const baseReserve = settings.compaction?.modelOverrides?.[key]?.reserveTokens ?? compactionSettings.reserveTokens;
    const reserveTokens = baseReserve + config.treeJoin.compactionExtraReserveTokens;
    if (model?.contextWindow && reserveTokens >= model.contextWindow)
      throw new Error("treeJoin.compactionExtraReserveTokens plus the normal reserve must be smaller than the model context window");
    settings.compaction = { ...settings.compaction, ...compactionSettings, reserveTokens };
    // An existing per-model override must not mask the additional tree reserve.
    if (key) {
      settings.compaction.modelOverrides = { ...settings.compaction.modelOverrides,
        [key]: { ...settings.compaction.modelOverrides?.[key], reserveTokens } };
    }
  }
  await mkdir(dirname(settingsPath), { recursive: true });
  await writeFile(settingsPath, JSON.stringify(settings, null, 2) + "\n", { mode: 0o600 });
  // writeFile's mode only applies on creation; a copied settings file may already exist.
  await chmod(settingsPath, 0o600);
  return childConfig;
}

export default function registerTreeJoin(pi, service) {
  if (service.treeJoin) return service.treeJoin;
  const tree = {};
  service.treeJoin = tree;
  if (process.env[CHILD_ENV] === "1") {
    Object.defineProperty(service, "treeChildStopAfterFirstSubmission", {
      get: () => !service.config.value.features.treeJoinFreeExplore,
    });
    let bestSubmission;
    pi.on("context", (event, ctx) => {
      saveBranchSummaryContext(pi, ctx, event.messages,
        branchContextPath(process.env[CHILD_RUN_ROOT_ENV], process.env.PI_TREE_JOIN_BRANCH_INDEX));
    });
    service.onSubmission((record, ctx) => {
      const stopAfterFirst = service.treeChildStopAfterFirstSubmission;
      if (bestSubmission && (stopAfterFirst || record.rawScore <= bestSubmission.rawScore)) return;
      const path = branchResultPath(process.env[CHILD_RUN_ROOT_ENV], process.env.PI_TREE_JOIN_BRANCH_INDEX);
      const temporary = `${path}.${uuidv7()}.tmp`;
      writeFileSync(temporary, JSON.stringify(record), { flag: "wx", mode: 0o644 });
      renameSync(temporary, path);
      bestSubmission = record;
      if (stopAfterFirst || record.comparisonScore > service.config.value.treeJoin.successScoreThreshold) {
        service.treeChildFinished = true;
        ctx.abort();
      }
    });
    return tree;
  }
  for (const [name, description] of [
    ["tree-branches", "Initial branch count (1–8); overrides interactive-tasks.treeJoin.branches"],
    ["tree-branch-timeout-seconds", "Force merge after this many seconds"],
    ["tree-merge-after-submissions", "Merge after this many scored branches (finished branches in free exploration); 0 waits for all branches"],
    ["tree-min-explore-seconds", "Minimum exploration time before a partial submission-threshold merge; 0 disables the minimum"],
  ]) pi.registerFlag(name, { type: "string", description });

  let mergeState, fanoutClaimed = false, barrier, syncing = false, activeSummaries;
  const activeProcesses = new Set();
  const recordCleanup = async (state) => {
    const cleanup = await cleanupTreeArtifacts(state);
    if (cleanup.removed.length || cleanup.errors.length)
      pi.appendEntry(`${EXTENSION_ID}-artifact-cleanup`, { runId: state.runId, ...cleanup });
  };
  const restore = async (_event, ctx) => {
    const state = latestState(ctx);
    mergeState = ["merged", "succeeded"].includes(state?.phase) ? state : undefined;
    service.treeSucceeded = state?.phase === "succeeded";
    fanoutClaimed = Boolean(state);
    syncing = Boolean(state?.sessionCopy);
    if (mergeState) await recordCleanup(state);
  };
  for (const event of ["session_start", "session_switch", "session_tree", "session_fork"]) pi.on(event, restore);
  pi.on("input", (event) => {
    if (!service.treeSucceeded) return;
    // Do not let automatic follow-ups undo an accepted solution. A new explicit
    // user prompt may continue the session normally, without another fan-out.
    if (event.source === "extension") return { action: "handled" };
    service.treeSucceeded = false;
  });
  pi.on("agent_start", (_event, ctx) => {
    // before_agent_start precedes creation of the loop's AbortController, so
    // abort here, before the first provider request, rather than in the fan-out.
    if (service.treeSucceeded) ctx.abort();
  });
  pi.on("message_end", (event, ctx) => {
    const message = event.message;
    const aborted = message?.stopReason === "aborted" || (message?.stopReason === "error" && /abort/i.test(message.errorMessage ?? ""));
    if (!service.treeSucceeded || !ctx.signal?.aborted || message?.role !== "assistant" || !aborted ||
        message.usage?.totalTokens !== 0 || message.content?.some((part) => part.type !== "text" || part.text.trim())) return;
    // Pi can emit an empty aborted placeholder even when no HTTP request was
    // made. This intentional controller stop is success, including in text
    // print mode; keep it empty and explicitly mark it as controller-generated.
    return { message: { ...message, stopReason: "stop", errorMessage: undefined, controllerGenerated: EXTENSION_ID } };
  });
  pi.on("session_before_compact", () => {
    if (service.treeSucceeded) return { cancel: true };
  });
  pi.on("tool_call", () => {
    if (service.treeSucceeded) return { block: true, terminate: true, reason: "Tree success threshold reached; the evaluated solution is already restored." };
  });
  pi.on("session_shutdown", () => {
    barrier?.abort();
    activeSummaries?.cancel("Session shut down");
    for (const child of activeProcesses) signalProcess(child, "SIGTERM");
  });
  // The compaction is persisted in SessionManager. As with interactive-tasks'
  // rewinds, rebuild provider context until native compaction synchronizes Pi.
  pi.on("context", (_event, ctx) => {
    if (!syncing) return;
    const messages = buildSessionContext(ctx.sessionManager.getEntries(), ctx.sessionManager.getLeafId()).messages;
    return { messages: findService(pi, "pi-small-model-helper:service")?.normalizeContext?.(messages) ?? messages };
  });
  pi.on("session_compact", () => { syncing = false; });

  pi.on("before_agent_start", async (event, ctx) => {
    const config = service.config.value;
    if (!config.features.treeJoin || mergeState || fanoutClaimed || !freshInitialSession(ctx)) return;
    fanoutClaimed = true;
    const branchCount = parseBoundedInteger(pi.getFlag("tree-branches"), config.treeJoin.branches, 8);
    const timeoutSeconds = parseBoundedInteger(pi.getFlag("tree-branch-timeout-seconds"), config.treeJoin.mergeAfterSeconds, 86400);
    const minExploreSeconds = parseBoundedInteger(pi.getFlag("tree-min-explore-seconds"), config.treeJoin.minExploreSeconds, 86400, 0);
    const successScoreThreshold = config.treeJoin.successScoreThreshold;
    const freeExplore = config.features.treeJoinFreeExplore;
    const thresholdFlag = pi.getFlag("tree-merge-after-submissions");
    const mergeAfterSubmissions = thresholdFlag === undefined ? Math.min(config.treeJoin.mergeAfterSubmissions, branchCount)
      : /^\d+$/.test(String(thresholdFlag)) ? Math.min(Number(thresholdFlag), branchCount) : config.treeJoin.mergeAfterSubmissions;
    const parentRoot = resolve(ctx.cwd);
    const parentSessionFile = ctx.sessionManager.getSessionFile();
    const runId = `${safeName(ctx.sessionManager.getSessionId(), "session")}-${uuidv7()}`;
    const runRoot = join(resolve(config.treeJoin.workRoot || join(tmpdir(), "pi-tree-first-submit-join")), runId);
    const sessionDirectory = join(runRoot, "sessions");
    const forkSourceFile = join(runRoot, "parent-fork-point.jsonl");
    const startedState = { schemaVersion: 2, phase: "started", runId, branchCount, timeoutSeconds,
      mergeAfterSubmissions, minExploreSeconds, successScoreThreshold, freeExplore, compactionExtraReserveTokens: config.treeJoin.compactionExtraReserveTokens,
      parentRoot, parentSessionFile, forkSourceFile, runRoot, startedAt: new Date().toISOString() };
    let branches = [], timer, minimumTimer;
    const liveBranches = [];
    const summaries = createBranchSummaries(pi, ctx, runRoot, config.policy.branchSummaryMaxRetries);
    activeSummaries = summaries;
    barrier = createJoinBarrier({ branchCount, mergeAfterSubmissions, minExploreSeconds, successScoreThreshold, freeExplore, onJoin(reason) {
      if (reason === "success-threshold" || reason === "aborted") summaries.cancel(reason);
      for (const branch of liveBranches) branch.requestStop?.(reason);
    } });
    const abort = () => barrier.abort();
    try {
      if (minExploreSeconds > timeoutSeconds) throw new Error("treeJoin.minExploreSeconds must not exceed the effective mergeAfterSeconds (including CLI overrides)");
      await mkdir(sessionDirectory, { recursive: true });
      pi.appendEntry(STATE_ENTRY, startedState);
      await writeForkPointSnapshot(ctx, forkSourceFile, parentRoot, parentSessionFile);
      const model = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined;
      if (!model) throw new Error("No active model is available for tree branches");
      if (config.evaluation.method !== "regex")
        throw new Error("Initial tree exploration requires the regex evaluator; interactive feedback cannot be supplied to unattended children");
      let submitScript = config.treeJoin.submitScript ? resolve(parentRoot, config.treeJoin.submitScript) : join(parentRoot, "submit.sh");
      if (!existsSync(submitScript) && !config.treeJoin.submitScript) submitScript = undefined;
      if (submitScript) await access(submitScript, fsConstants.R_OK);
      const imagePaths = [];
      for (const [index, item] of (event.images ?? []).entries()) {
        const path = join(runRoot, `task-image-${index}.${item.mimeType?.split("/")[1] || "png"}`);
        await writeFile(path, Buffer.from(item.data, "base64"), { flag: "wx", mode: 0o644 });
        imagePaths.push(path);
      }
      const tools = pi.getActiveTools().filter((name) => ["read", "bash", "edit", "write", "grep", "find", "ls"].includes(name));
      // Only child settings receive the extra headroom. Parent settings (and all
      // post-merge/native compactions) retain their ordinary reserve unchanged.
      const compactionSettings = SettingsManager.create(parentRoot).getCompactionSettings(ctx.model);
      timer = setTimeout(() => barrier.expire(), timeoutSeconds * 1000);
      if (minExploreSeconds > 0) minimumTimer = setTimeout(() => barrier.allowThresholdMerge(), minExploreSeconds * 1000);
      if (ctx.signal?.aborted) abort();
      else ctx.signal?.addEventListener("abort", abort, { once: true });
      branches = await Promise.all(Array.from({ length: branchCount }, async (_, offset) => {
        const index = offset + 1, branchRoot = join(runRoot, `branch-${index}`);
        try {
          const solutionPath = remapAbsolutePath(resolve(parentRoot, config.detection.defaultSolutionPath || "solution.cpp"), parentRoot, branchRoot);
          await prepareBranchWorkspace(parentRoot, branchRoot, runRoot, submitScript, solutionPath);
          const childConfig = await writeChildConfig(branchRoot, parentRoot, config,
            findService(pi, "pi-small-model-helper:service")?.config.value, compactionSettings, ctx.model);
          const systemPrompt = childSystemPrompt(event.systemPrompt, parentRoot, branchRoot, freeExplore);
          await writeFile(join(runRoot, `system-prompt-${index}.md`), systemPrompt, { mode: 0o644 });
          const branch = await runBranch({ index, branchRoot, parentRoot, runRoot, sessionDirectory, freeExplore,
            sessionId: uuidv7(), forkSourceFile, systemPrompt, model, imagePaths,
            thinkingLevel: pi.getThinkingLevel(), tools, resultPath: branchResultPath(runRoot, index),
            prompt: branchPrompt(index, branchCount, branchRoot, event, childConfig),
          }, activeProcesses, barrier, liveBranches);
          // Fire the summary as soon as this child's exit/session flush is done.
          // Do not await it here: other branches and the join timer keep running.
          summaries.start(branch);
          return branch;
        } catch (error) {
          const branch = { index, workspace: branchRoot, messages: [], error: error.message, finishedAt: new Date().toISOString() };
          summaries.start(branch);
          return branch;
        }
      }));
      clearTimeout(timer);
      clearTimeout(minimumTimer);
      ctx.signal?.removeEventListener("abort", abort);
      if (barrier.reason === "aborted") throw new Error("Initial exploration was aborted");
      ctx.signal?.throwIfAborted();
      const winner = barrier.successfulBranch ?? chooseWinningBranch(branches.filter((branch) => Number.isFinite(branch.submission?.comparisonScore)));
      if (!winner) throw new Error("Tree produced no scored submission. " + branches.map((branch) => `B${branch.index}: ${branch.error || "no score"}`).join(" | "));
      if (winner.submission.comparisonScore > successScoreThreshold) {
        summaries.cancel("Success threshold reached");
        if (!config.detection.defaultSolutionPath?.trim())
          throw new Error("Tree success exit requires detection.defaultSolutionPath");
        const workspaceCopy = await copyWinnerWorkspace(winner, parentRoot, { runRoot, parentSessionFile, submitScript });
        // Restore the frozen evaluated source last, never a later ungraded edit
        // brought back by the workspace overlay.
        const solutionCopy = await copyWinnerSolution(winner, parentRoot, config.detection.defaultSolutionPath);
        // Keep a browsable, durable main session for Harbor export, but do not
        // summarize losers, compact the winner, or ask any model to continue.
        let sessionCopy, sessionCopyError;
        try { sessionCopy = await copyWinnerSession(ctx, winner, runRoot, event); }
        catch (error) { sessionCopyError = error instanceof Error ? error.message : String(error); }
        // A failed optional trajectory copy must not restart solving after the
        // evaluated answer has already been restored successfully.
        syncing = Boolean(sessionCopy);
        service.restoreSession(ctx);
        service.treeSucceeded = true;
        mergeState = { ...startedState, phase: "succeeded", mergeReason: "success-threshold",
          winner: branchPublicRecord(winner), branches: branches.map(branchPublicRecord),
          workspaceCopy, solutionCopy, sessionCopy, sessionCopyError, succeededAt: new Date().toISOString() };
        pi.appendEntry(STATE_ENTRY, mergeState);
        return { message: { customType: `${EXTENSION_ID}-success`, display: true,
          content: `B${winner.index} reached raw score ${formatTreeScore(winner.submission.rawScore)} (comparisonScore ${winner.submission.comparisonScore} > ${successScoreThreshold}).\n\nThe exact evaluated solution is restored to ${solutionCopy.destination}. Other branches are stopped. No loser summary, join compaction, or further solving request is needed.\n\n${winnerWorkspaceNotice(workspaceCopy)}`,
          details: { runId, winnerIndex: winner.index, successScoreThreshold } } };
      }
      const losers = branches.filter((branch) => branch !== winner);
      // The winner's own short lesson is not needed for its full compaction.
      // If still pending, cancel it instead of delaying the join or wasting tokens.
      summaries.cancel("Winner selected; only discarded-branch lessons are needed", winner.index);
      const loserSummaryResult = await summaries.collect(losers);
      const workspaceCopy = await copyWinnerWorkspace(winner, parentRoot, { runRoot, parentSessionFile, submitScript });
      const solutionCopy = await copyWinnerSolution(winner, parentRoot);
      const sessionCopy = await copyWinnerSession(ctx, winner, runRoot, event);
      syncing = true;
      mergeState = { ...startedState, phase: "compacting", mergeReason: barrier.reason || "all-exited",
        winner: branchPublicRecord(winner), branches: branches.map(branchPublicRecord),
        loserSummary: loserSummaryResult.summary, loserSummaryError: loserSummaryResult.error,
        loserSummaryUsage: loserSummaryResult.usage, loserSummaryAuditFile: loserSummaryResult.auditFile, workspaceCopy, solutionCopy, sessionCopy };
      pi.appendEntry(STATE_ENTRY, mergeState);
      const firstKeptEntryId = ctx.sessionManager.appendCustomMessageEntry(MERGE_MESSAGE, [
        `Winner: B${winner.index}, raw score ${formatTreeScore(winner.submission.rawScore)}. Source: ${solutionCopy.destination}.`,
        winnerWorkspaceNotice(workspaceCopy),
        "Discarded-branch lessons to preserve during compaction:", loserSummaryResult.summary,
      ].join("\n\n"), true, { runId });
      service.restoreSession(ctx);
      // Reuse the same summary request/retry path as score-plateau rewinds. Unlike
      // size-triggered native compaction this also compacts short winning traces.
      const compactionEntryId = await service.compactTreeWinner(ctx,
        "Compact this winning exploration branch before continuing the original task. Preserve the task, constraints, algorithm and invariants, exact evaluated source path, judge score and evidence, remaining issues, and next actions. Include the discarded-branch lessons below as negative experience; distinguish unscored/time-limited attempts from proven errors. Independent-branch isolation and branch stopping instructions are over.\n\n" + loserSummaryResult.summary,
        firstKeptEntryId);
      // This source index is for the resumed solver only. Do not add cross-branch
      // artifact paths to the loser lessons, kept merge message, or compaction prompt.
      const submittedCandidates = await collectSubmittedCandidates(branches, runRoot);
      mergeState = { ...mergeState, phase: "merged", compactionEntryId, submittedCandidates, mergedAt: new Date().toISOString() };
      pi.appendEntry(STATE_ENTRY, mergeState);
      return { message: { customType: MERGE_MESSAGE, content: mergeNotice(mergeState), display: true, details: { runId, winnerIndex: winner.index } } };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      pi.appendEntry(STATE_ENTRY, { ...startedState, phase: "failed", branches: branches.map(branchPublicRecord),
        sessionCopy: mergeState?.sessionCopy, solutionCopy: mergeState?.solutionCopy, workspaceCopy: mergeState?.workspaceCopy,
        failedAt: new Date().toISOString(), error: message });
      mergeState = undefined;
      return { message: { customType: MERGE_MESSAGE, content: `Initial tree exploration could not complete: ${message}. Continue the original task from the available main-session state.`, display: true, details: { runId, error: message } } };
    } finally {
      clearTimeout(timer);
      clearTimeout(minimumTimer);
      ctx.signal?.removeEventListener("abort", abort);
      summaries.cancel("Tree exploration finished");
      await summaries.settle();
      if (activeSummaries === summaries) activeSummaries = undefined;
      // before_agent_start must not return to the main solving loop with raw
      // request-prefix artifacts still available, even on early success/failure.
      await recordCleanup({ ...startedState, sessionCopy: mergeState?.sessionCopy });
    }
  });
  return tree;
}
