/**
 * Harbor submit-score continuation and plateau rewind extension.
 *
 * Usage:
 *   pi -e ./configs/extensions/pi-interactive-tasks/index.js ...
 *
 * Configuration:
 *   --submit-plateau-patience 4
 *   --submit-plateau-score-ceiling 95
 *   --submit-plateau-max-rewinds 5
 *   --submit-score-epsilon 1e-3
 *   --submit-low-score-threshold 60
 *   --submit-low-score-max-restarts 2
 *   --submit-require-submit-max-continuations 10
 *   --submit-snapshot-dir /app/.pi-submit-snapshots
 * Equivalent PI_SUBMIT_* environment variables are also supported.
 *
 * Plateau rewind is executed at the end of the turn that records the
 * threshold-crossing submission, so it does not wait for agent_end. Low-score
 * clean restart remains gated on the assistant voluntarily finishing with
 * stopReason="stop" and no continuation being queued. The extension also
 * forces stopped agents to continue until submit.sh is invoked or the configured
 * follow-up cap is reached. The last follow-up is an explicit submission
 * reminder. It can also continue threshold-triggered auto-compaction when enabled.
 */
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import {
  basename as fileBasename,
  dirname,
  isAbsolute,
  resolve,
} from "node:path";

import { retryAssistantCall, uuidv7 } from "@earendil-works/pi-ai";
import { complete } from "@earendil-works/pi-ai/compat";
import {
  buildSessionContext,
  convertToLlm,
} from "@earendil-works/pi-coding-agent";

import { DEFAULT_SOLUTION_PATH, contentText } from "./parsers.js";
import { applyAssistantPrefill, materializeThinkingContext } from "../pi-small-model-helper/continuation.js";
import { unfinishedThinking } from "../pi-small-model-helper/thinking.js";
import { findService, publishService } from "../pi-small-model-helper/continuation.js";
import { createHelperConfig } from "../pi-small-model-helper/defaults.js";
import { retrySummaryOutput } from "../pi-small-model-helper/summary-retry.js";
import { registerSettingsCommand } from "../pi-small-model-helper/settings-ui.js";
import { createInteractiveConfig, DEFAULTS, FEATURE_ROWS } from "./config.js";
import { registerEvaluation } from "./evaluation.js";
import { evaluatorRegistry } from "./evaluators.js";

const EXTENSION_ID = "harbor-submit-score-plateau";
const SUBMISSION_ENTRY = `${EXTENSION_ID}-submission`;
const REWIND_ENTRY = `${EXTENSION_ID}-rewind`;
const LOW_SCORE_RESTART_ENTRY = `${EXTENSION_ID}-low-score-restart`;
const REQUIRE_SUBMIT_CONTINUATION_ENTRY =
  `${EXTENSION_ID}-require-submit-continuation`;
const TOOL_CALL_PREFILL = "<tool_call>";
const MANUAL_LOW_SCORE_RESTART_PROMPT =
  "<manual-low-score-clean-restart/>";
const DEFAULT_PATIENCE = 4;
const DEFAULT_PLATEAU_RAW_SCORE_CEILING = 95;
const DEFAULT_PLATEAU_MAX_REWINDS = 5;
const DEFAULT_SCORE_EPSILON = 1e-3;
const DEFAULT_LOW_SCORE_RAW_THRESHOLD = 60;
const DEFAULT_LOW_SCORE_MAX_RESTARTS = 2;
const DEFAULT_REQUIRE_SUBMIT_MAX_CONTINUATIONS = 10;
// Match Pi's native semantic retry defaults. The direct compat complete() call
// below does not inherit AgentSession/SettingsManager retry settings.
const BRANCH_SUMMARY_RETRY_POLICY = Object.freeze({
  enabled: true,
  maxRetries: 3,
  baseDelayMs: 2_000,
});
const BRANCH_SUMMARY_OUTPUT_INSTRUCTION = `Output only the branch summary as plain text or Markdown. Do not call tools, request tool execution, or emit <tool_call> blocks, even if the preceding conversation used tools. Write the summary itself in the visible text response, not only in reasoning.`;

function branchSummaryPrompt(prompt) {
  return prompt.endsWith(BRANCH_SUMMARY_OUTPUT_INSTRUCTION)
    ? prompt : `${prompt}\n\n${BRANCH_SUMMARY_OUTPUT_INSTRUCTION}`;
}
const MAX_RECORDED_TOOL_OUTPUT_CHARS = 16_000;
const THRESHOLD_CONTINUATION_PROMPT =
  process.env.PI_THRESHOLD_CONTINUATION_PROMPT?.trim() ||
  "Context compaction has completed. Continue executing the original task autonomously from the compacted context. Inspect the current files and state, then keep using tools; do not merely summarize what remains.";

const LOW_SCORE_COMPACTION_PROMPT = `You are compacting a failed low-scoring algorithmic-programming branch before the task is solved again from its original request.

The best score on this branch is below the configured low-score boundary. Extract the information needed for a clean re-solve:
- the exact problem goal, constraints, input/output requirements, and edge cases;
- every attempted algorithm and implementation assumption;
- judge feedback, scores, counterexamples, compiler/runtime diagnostics, and observed failure modes;
- the root causes or strongest hypotheses for the low score;
- approaches that should not be repeated unchanged;
- materially different promising approaches that remain untried.

The submitted source has already been copied to a snapshot file. Do not anchor the new solution on the current implementation and do not describe low-scoring work as completed. Produce concise, technically precise negative memory for an agent restarting from the original user request.

Use this structure:
## Original task and constraints
- ...

## Low-scoring attempts and evidence
### Attempt 1
- Algorithm/change:
- Score and judge evidence:
- Failure hypothesis:

## Mistakes to avoid
- ...

## Clean re-solve directions
1. ...`;

const PLATEAU_COMPACTION_PROMPT = `You are compacting an abandoned branch of an algorithmic-programming attempt after repeated submissions failed to improve the score.

Record the failed attempts as negative memory for an agent that will resume from the best-scoring checkpoint. Preserve:
- every materially different algorithm, code change, and debugging hypothesis tried on this branch;
- each submission score, raw score, judge detail, and useful metric;
- exact file paths, commands, compiler/runtime diagnostics, and important constants;
- evidence about why an attempt failed or did not improve;
- concrete lessons and approaches that must not be repeated verbatim.

Do not present failed work as completed progress. Do not tell the resumed agent to keep the current failed code: the submitted source will be restored to the best checkpoint. Be concise but technically specific.

Use this structure:
## Failed attempts after the best checkpoint
### Attempt 1
- Change/hypothesis:
- Submitted result:
- Evidence and lesson:

## Cross-attempt conclusions
- ...

## Promising next directions not yet tried
1. ...`;

function parsePositiveInteger(value, fallback) {
  const parsed = Number.parseInt(String(value ?? ""), 10);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : fallback;
}

function parseNonNegativeNumber(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : fallback;
}

function parseNonNegativeInteger(value, fallback) {
  const parsed = Number.parseInt(String(value ?? ""), 10);
  return Number.isInteger(parsed) && parsed >= 0 ? parsed : fallback;
}

function configuredPatience(pi, policy) {
  return parsePositiveInteger(
    pi.getFlag("submit-plateau-patience") ??
      policy?.patience ??
      process.env.PI_SUBMIT_PLATEAU_PATIENCE,
    DEFAULT_PATIENCE,
  );
}

function configuredPlateauScoreCeiling(pi, policy) {
  return parseNonNegativeNumber(
    pi.getFlag("submit-plateau-score-ceiling") ??
      policy?.plateauScoreCeiling ??
      process.env.PI_SUBMIT_PLATEAU_SCORE_CEILING,
    DEFAULT_PLATEAU_RAW_SCORE_CEILING,
  );
}

function configuredPlateauMaxRewinds(pi, policy) {
  return parseNonNegativeInteger(
    pi.getFlag("submit-plateau-max-rewinds") ??
      policy?.plateauMaxRewinds ??
      process.env.PI_SUBMIT_PLATEAU_MAX_REWINDS,
    DEFAULT_PLATEAU_MAX_REWINDS,
  );
}

function configuredScoreEpsilon(pi, policy) {
  return parseNonNegativeNumber(
    pi.getFlag("submit-score-epsilon") ??
      policy?.scoreEpsilon ??
      process.env.PI_SUBMIT_SCORE_EPSILON,
    DEFAULT_SCORE_EPSILON,
  );
}

function configuredLowScoreThreshold(pi, policy) {
  return parseNonNegativeNumber(
    pi.getFlag("submit-low-score-threshold") ??
      policy?.lowScoreThreshold ??
      process.env.PI_SUBMIT_LOW_SCORE_THRESHOLD,
    DEFAULT_LOW_SCORE_RAW_THRESHOLD,
  );
}

function configuredLowScoreMaxRestarts(pi, policy) {
  return parseNonNegativeInteger(
    pi.getFlag("submit-low-score-max-restarts") ??
      policy?.lowScoreMaxRestarts ??
      process.env.PI_SUBMIT_LOW_SCORE_MAX_RESTARTS,
    DEFAULT_LOW_SCORE_MAX_RESTARTS,
  );
}

function configuredRequireSubmitMaxContinuations(pi, policy) {
  return parsePositiveInteger(
    pi.getFlag("submit-require-submit-max-continuations") ??
      policy?.requireSubmitMaxContinuations ??
      process.env.PI_SUBMIT_REQUIRE_SUBMIT_MAX_CONTINUATIONS,
    DEFAULT_REQUIRE_SUBMIT_MAX_CONTINUATIONS,
  );
}

function configuredSnapshotDirectory(pi, policy) {
  const value =
    pi.getFlag("submit-snapshot-dir") ??
      policy?.snapshotDirectory ??
    process.env.PI_SUBMIT_SNAPSHOT_DIR;
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function sha256(value) {
  return typeof value === "string"
    ? createHash("sha256").update(value).digest("hex")
    : undefined;
}

async function snapshotInvocation(invocation) {
  if (!invocation.solutionPath) {
    return {
      ...invocation,
      code: undefined,
      codeSha256: undefined,
      codeReadError: invocation.argument
        ? `The submitted path is dynamic and could not be resolved: ${invocation.argument}`
        : "The submitted path could not be resolved",
    };
  }

  try {
    const code = await readFile(invocation.solutionPath, "utf8");
    return { ...invocation, code, codeSha256: sha256(code) };
  } catch (error) {
    return {
      ...invocation,
      code: undefined,
      codeSha256: undefined,
      codeReadError: error instanceof Error ? error.message : String(error),
    };
  }
}

function chooseSubmittedSnapshot(before, after, codeChars) {
  const beforeMatches =
    typeof before?.code === "string" &&
    (!Number.isFinite(codeChars) || before.code.length === codeChars);
  const afterMatches =
    typeof after?.code === "string" &&
    (!Number.isFinite(codeChars) || after.code.length === codeChars);

  // Prefer the post-command file because a compound bash command can prepare the
  // candidate immediately before submit.sh. code_chars disambiguates most cases.
  const selected = afterMatches ? after : beforeMatches ? before : after ?? before;
  return {
    ...selected,
    codeSnapshotPhase: selected === after ? "after-tool" : "before-tool",
    codeSha256BeforeTool: before?.codeSha256,
    codeSha256AfterTool: after?.codeSha256,
  };
}

function recordRawPoints(record) {
  const rawScore = Number(record?.rawScore);
  if (Number.isFinite(rawScore)) return rawScore;
  const score = Number(record?.score);
  return Number.isFinite(score) ? score * 100 : undefined;
}

function safeFileNamePart(value, fallback) {
  const normalized = String(value ?? "")
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/^[_\.]+|[_\.]+$/g, "")
    .slice(0, 96);
  return normalized || fallback;
}

async function archiveSubmission(record, configuredDirectory, cwd) {
  if (typeof record.code !== "string") {
    return {
      copied: false,
      error:
        record.codeReadError ||
        "The submitted source was not captured, so no snapshot copy was created",
    };
  }

  const sourceDirectory = record.solutionPath
    ? dirname(record.solutionPath)
    : cwd;
  const snapshotDirectory = configuredDirectory
    ? isAbsolute(configuredDirectory)
      ? resolve(configuredDirectory)
      : resolve(cwd, configuredDirectory)
    : resolve(sourceDirectory, ".pi-submit-snapshots");
  const sourceName = safeFileNamePart(
    fileBasename(record.solutionPath || DEFAULT_SOLUTION_PATH),
    "solution.cpp",
  );
  const rawPart = safeFileNamePart(
    Number.isFinite(recordRawPoints(record))
      ? Number(recordRawPoints(record)).toPrecision(10)
      : "unknown",
    "unknown",
  );
  const hashPart = record.codeSha256?.slice(0, 12) || "nohash";
  const uniquePart = uuidv7().replaceAll("-", "").slice(-12);
  const snapshotName =
    `submission-${String(record.ordinal).padStart(4, "0")}` +
    `-raw-${rawPart}-${hashPart}-${uniquePart}-${sourceName}`;
  const snapshotPath = resolve(snapshotDirectory, snapshotName);

  try {
    await mkdir(snapshotDirectory, { recursive: true });
    await writeFile(snapshotPath, record.code, { encoding: "utf8", flag: "wx" });
    return {
      copied: true,
      path: snapshotPath,
      sourcePath: record.solutionPath,
      codeSha256: record.codeSha256,
      codeChars: record.code.length,
    };
  } catch (error) {
    return {
      copied: false,
      path: snapshotPath,
      error: error instanceof Error ? error.message : String(error),
    };
  }
}

function toolCallArguments(block) {
  const args = block?.arguments;
  if (args && typeof args === "object") return args;
  if (typeof args !== "string") return undefined;
  try {
    const parsed = JSON.parse(args);
    return parsed && typeof parsed === "object" ? parsed : undefined;
  } catch {
    return undefined;
  }
}

function lastAssistantMessage(messages) {
  if (!Array.isArray(messages)) return undefined;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index]?.role === "assistant") return messages[index];
  }
  return undefined;
}

function isProviderFailure(message) {
  return message?.stopReason === "error" || message?.stopReason === "aborted";
}

function isAutonomousAssistantStop(message, ctx) {
  if (message?.stopReason !== "stop" || ctx.hasPendingMessages()) return false;
  return !message.content?.some?.((block) => block?.type === "toolCall");
}

function isManualLowScoreRestartRequest(messages, ctx) {
  if (!Array.isArray(messages) || ctx.hasPendingMessages()) return false;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role !== "user") continue;
    return contentText(message.content).trim() === MANUAL_LOW_SCORE_RESTART_PROMPT;
  }
  return false;
}

function messageTimestamp(message) {
  const value = message?.timestamp;
  if (typeof value === "number") return value;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

function messageIdentity(message) {
  const role = message?.role ?? "";
  const timestamp = messageTimestamp(message);
  const callId = message?.toolCallId ?? "";
  const customType = message?.customType ?? "";
  let contentDigest = "";
  try {
    contentDigest = sha256(JSON.stringify(message?.content ?? message?.summary ?? ""));
  } catch {
    contentDigest = "unserializable";
  }
  return `${role}\0${timestamp}\0${callId}\0${customType}\0${contentDigest}`;
}

function compactOutput(output) {
  if (output.length <= MAX_RECORDED_TOOL_OUTPUT_CHARS) return output;
  return `${output.slice(0, MAX_RECORDED_TOOL_OUTPUT_CHARS)}\n[truncated by ${EXTENSION_ID}]`;
}

function submissionManifest(records) {
  if (records.length === 0) return "(No parsed scored submissions.)";
  return records
    .map((record, index) => {
      const lines = [
        `Attempt ${index + 1} / submission #${record.ordinal}:`,
        `- turn: global=${record.turnOrdinal}, agent=${record.agentTurnIndex}`,
        `- command: ${record.command}`,
        `- file: ${record.solutionPath ?? record.solutionArgument ?? "unresolved"}`,
        `- code_sha256: ${record.codeSha256 ?? "unavailable"}`,
        `- snapshot_copy: ${record.snapshotCopy?.path ?? "unavailable"}`,
        `- status: ${record.status}`,
        `- score: ${record.score}`,
        `- raw: ${record.rawScore}/100`,
      ];
      if (record.detail) lines.push(`- detail: ${record.detail}`);
      if (record.metrics) lines.push(`- metrics: ${record.metrics}`);
      return lines.join("\n");
    })
    .join("\n\n");
}

export function summaryToolDefinitions(pi) {
  const byName = new Map(pi.getAllTools().map((tool) => [tool.name, tool]));
  return pi.getActiveTools().flatMap((name) => {
    const tool = byName.get(name);
    if (!tool) return [];
    return [
      {
        name: tool.name,
        description: tool.description || `Call the ${tool.name} tool.`,
        parameters: tool.parameters ?? { type: "object", properties: {} },
      },
    ];
  });
}

function plateauSummaryPrompt(records) {
  return branchSummaryPrompt(`<submission-manifest>\n${submissionManifest(records)}\n</submission-manifest>\n\n` +
    PLATEAU_COMPACTION_PROMPT);
}

function lowScoreSummaryPrompt(records, threshold) {
  return branchSummaryPrompt(`<submission-manifest>\n${submissionManifest(records)}\n</submission-manifest>\n\n` +
    `Configured low-score boundary: raw score < ${threshold}/100.\n\n` +
    LOW_SCORE_COMPACTION_PROMPT);
}

export function buildTrainingAlignedBranchSummaryContext(
  pi,
  ctx,
  sessionManager,
  oldLeafId,
  prompt,
  timestamp = Date.now(),
  options = {},
) {
  const history = convertToLlm(
    options.historyMessages ?? buildSessionContext(
      sessionManager.getEntries(),
      oldLeafId,
    ).messages,
  );
  const systemPrompt = ctx.getSystemPrompt();
  const tools = options.tools ?? summaryToolDefinitions(pi);
  return {
    context: {
      systemPrompt,
      messages: [
        ...history,
        {
          role: "user",
          content: [{ type: "text", text: branchSummaryPrompt(prompt) }],
          timestamp,
        },
      ],
      tools,
    },
    history,
    systemPrompt,
    tools,
  };
}

/**
 * Generate exactly the branch-summary target exported by pi_session_to_ms_swift:
 * the original coding-agent system prompt, the compaction-aware old-leaf conversation
 * as real multi-turn messages, and one final loss-disabled summary instruction.
 * History is deliberately not normalized or escaped here, preserving the exact
 * token prefix used by the main agent request for provider-side KV cache reuse.
 * The persisted summary is only the model's visible output, never a deterministic
 * fallback, so the converter cannot mistake extension-authored text for an SFT
 * target.
 */
export async function summarizeBranchForTraining(
  pi,
  ctx,
  sessionManager,
  oldLeafId,
  prompt,
  errorLabel,
  maxRetries = DEFAULTS.policy.branchSummaryMaxRetries,
  options = {},
) {
  if (!Number.isSafeInteger(maxRetries) || maxRetries < 0) {
    throw new Error("policy.branchSummaryMaxRetries must be a non-negative integer");
  }
  const model = ctx.model;
  if (!model) throw new Error(`${errorLabel} requires an active model`);

  const {
    context,
    history,
    systemPrompt,
    tools,
  } = buildTrainingAlignedBranchSummaryContext(
    pi,
    ctx,
    sessionManager,
    oldLeafId,
    prompt,
    Date.now(),
    options,
  );
  if (history.length === 0) {
    throw new Error(`${errorLabel} has no conversation messages`);
  }

  const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
  if (!auth.ok) throw new Error(auth.error);

  const requestOptions = {
    apiKey: auth.apiKey,
    headers: auth.headers,
    env: auth.env,
    signal: ctx.signal,
    maxTokens: Math.min(4096, model.maxTokens || 4096),
    cacheRetention: "short",
    sessionId: sessionManager.getSessionId(),
  };
  // Pi's native branch-summary/compaction path wraps its one-off completion in
  // retryAssistantCall. This extension calls compat complete() directly so it
  // must install that wrapper itself; otherwise compat's default is one attempt
  // and a transient 429 is immediately exposed to the restart catch below.
  const helperConfig = findService(pi, "pi-small-model-helper:service")?.config.value ??
    (ctx.cwd ? createHelperConfig().load(ctx.cwd) : createHelperConfig().value);
  const minChars = helperConfig.features.summaryRetry ? helperConfig.summaryRetry.minChars : 1;
  const { response, summary: generated, outputRetries } = await retrySummaryOutput(
    () => retryAssistantCall(
      () => complete(model, context, requestOptions),
      BRANCH_SUMMARY_RETRY_POLICY,
      ctx.signal,
      {
        onRetryScheduled: async (
          attempt,
          maxRetries,
          delayMs,
          errorMessage,
        ) => {
          if (!ctx.signal?.aborted) pi.appendEntry(`${EXTENSION_ID}-branch-summary-retry`, {
            errorLabel,
            oldLeafId,
            attempt,
            maxRetries,
            delayMs,
            error: errorMessage,
          });
        },
      },
    ),
    { minChars, maxRetries, signal: ctx.signal, label: errorLabel,
      onInvalid: (data) => pi.appendEntry(`${EXTENSION_ID}-branch-summary-invalid-output`, {
        errorLabel, oldLeafId, ...data,
      }) },
  );

  return {
    summary: generated,
    usage: response.usage,
    request: {
      format: "multi-turn-training-v1",
      oldLeafId,
      systemPromptSha256: sha256(systemPrompt),
      promptSha256: sha256(branchSummaryPrompt(prompt)),
      historyMessages: history.length,
      toolNames: tools.map((tool) => tool.name),
      preserveHistoryMessages: true,
      cacheRetention: "short",
      sessionId: sessionManager.getSessionId(),
      outputRetryPolicy: { maxRetries, minChars },
      outputRetries,
      retryPolicy: {
        maxRetries: BRANCH_SUMMARY_RETRY_POLICY.maxRetries,
        baseDelayMs: BRANCH_SUMMARY_RETRY_POLICY.baseDelayMs,
      },
    },
  };
}

async function restoreBestCode(bestRecord) {
  if (!bestRecord.solutionPath || typeof bestRecord.code !== "string") {
    return {
      restored: false,
      error:
        bestRecord.codeReadError ||
        "The best submitted source was not captured, so the file could not be restored",
    };
  }

  try {
    await writeFile(bestRecord.solutionPath, bestRecord.code, "utf8");
    return {
      restored: true,
      path: bestRecord.solutionPath,
      codeSha256: sha256(bestRecord.code),
    };
  } catch (error) {
    return {
      restored: false,
      path: bestRecord.solutionPath,
      error: error instanceof Error ? error.message : String(error),
    };
  }
}

function historicalSubmitCalls(branch, cwd, evaluation) {
  const calls = new Map();
  const results = [];

  for (const entry of branch) {
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message?.role === "assistant" && Array.isArray(message.content)) {
      for (const block of message.content) {
        if (block?.type !== "toolCall") continue;
        const command = toolCallArguments(block)?.command;
        const invocations = evaluation.matchToolCall({ toolName: block.name, input: toolCallArguments(block) }, { cwd });
        if (invocations.length > 0 && typeof block.id === "string") {
          calls.set(block.id, { command, invocations });
        }
      }
      continue;
    }

    if (message?.role !== "toolResult") continue;
    const call = calls.get(message.toolCallId);
    if (!call) continue;
    const scores = evaluation.parseToolResult({ toolName: message.toolName, content: message.content, details: message.details }, { cwd });
    results.push({ entry, call, scores });
  }

  return { calls, results };
}

export default function submitScorePlateauContinuation(pi) {
  const existing = findService(pi, "pi-interactive-tasks:service");
  if (existing) return existing;
  const registry = evaluatorRegistry(pi);
  const config = createInteractiveConfig((id) => {
    if (!registry.has(id)) throw new Error(`Unknown evaluator: ${id}. Register it before selecting evaluation.method.`);
  });
  const helperConfig = createHelperConfig();
  const submissionListeners = new Set();
  const service = { handlesThreshold: true, config,
    onSubmission(listener) { submissionListeners.add(listener); return () => submissionListeners.delete(listener); },
    restoreSession(ctx) { resetRuntimeState(); restoreStateFromSession(ctx); },
    async compactTreeWinner(ctx, prompt, firstKeptEntryId) {
      const manager = ctx.sessionManager;
      const { summary, usage, request } = await summarizeBranchForTraining(pi, ctx, manager,
        manager.getLeafId(), prompt, "tree winner compaction", config.value.policy.branchSummaryMaxRetries);
      const tokensBefore = buildSessionContext(manager.getEntries(), manager.getLeafId()).messages
        .reduce((total, message) => total + Math.ceil(JSON.stringify(message).length / 4), 0);
      return manager.appendCompaction(summary, firstKeptEntryId, tokensBefore,
        { trigger: "initial-tree-join", summaryRequest: request }, true, usage);
    },
  };
  publishService(pi, "pi-interactive-tasks:service", service);
  const evaluation = registerEvaluation(pi, config, async (artifact, scores, output, ctx, flush) => {
    const call = { toolCallId: `${artifact.evaluatorId}-${artifact.id}`, command: `${artifact.evaluatorId} submission: ${artifact.solutionPath}`,
      agentTurnIndex: currentAgentTurnIndex, turnOrdinal: currentTurnOrdinal,
      assistantEntryIdAtCall: ctx.sessionManager.getLeafId() };
    submitCallObserved = true;
    continuationCount = 0;
    finalSubmitReminderSent = false;
    for (const score of scores) {
      const record = processParsedScore(score, call, artifact, output, false);
      record.snapshotCopy = await archiveSubmission(record, snapshotDirectory, ctx.cwd);
    }
    if (!flush) return;
    flushPendingRecords(ctx, "evaluation-feedback");
    // External feedback completes the submission turn. Apply the unchanged plateau
    // policy before a new model turn can edit or hand off another source file.
    return () => plateauPending ? performPlateauRewind(ctx) : false;
  });
  const evaluatorIsWaiting = evaluation.isWaiting;
  evaluation.isWaiting = () => Boolean(service.treeChildFinished || service.treeSucceeded) || evaluatorIsWaiting();
  service.isWaiting = evaluation.isWaiting;
  function applyConfiguration() {
    const policy = config.value.policy;
    patience = configuredPatience(pi, policy);
    plateauRawScoreCeiling = configuredPlateauScoreCeiling(pi, policy);
    plateauMaxRewinds = configuredPlateauMaxRewinds(pi, policy);
    scoreEpsilon = configuredScoreEpsilon(pi, policy);
    lowScoreRawThreshold = configuredLowScoreThreshold(pi, policy);
    lowScoreMaxRestarts = configuredLowScoreMaxRestarts(pi, policy);
    // A controller stop must win over policy flags as well as copied settings.
    if (service.treeChildStopAfterFirstSubmission) {
      plateauMaxRewinds = 0;
      lowScoreMaxRestarts = 0;
    }
    requireSubmitMaxContinuations = configuredRequireSubmitMaxContinuations(pi, policy);
    snapshotDirectory = configuredSnapshotDirectory(pi, policy);
  }
  registerSettingsCommand(pi, "interactive-tasks", config, FEATURE_ROWS, (ctx) => {
    applyConfiguration();
    evaluation.syncTools(ctx);
  });
  pi.registerFlag("submit-plateau-patience", {
    description:
      "Rewind after this many consecutive scored submissions fail to improve (default: 4)",
    type: "string",
  });
  pi.registerFlag("submit-plateau-score-ceiling", {
    description:
      "Disable plateau rewinds once the best raw score reaches this value out of 100 (default: 95)",
    type: "string",
  });
  pi.registerFlag("submit-plateau-max-rewinds", {
    description:
      "Maximum automatic score-plateau rewinds per session; 0 disables them (default: 5)",
    type: "string",
  });
  pi.registerFlag("submit-score-epsilon", {
    description:
      "Minimum normalized score increase counted as an improvement (default: 0.001 = 0.1 raw points)",
    type: "string",
  });
  pi.registerFlag("submit-low-score-threshold", {
    description:
      "Clean-restart a task whose best raw score is below this value out of 100 (default: 60)",
    type: "string",
  });
  pi.registerFlag("submit-low-score-max-restarts", {
    description:
      "Maximum automatic low-score clean restarts per session (default: 2)",
    type: "string",
  });
  pi.registerFlag("submit-require-submit-max-continuations", {
    description:
      "Maximum require-submit follow-ups; the last is an explicit submit reminder (default: 10)",
    type: "string",
  });
  pi.registerFlag("submit-snapshot-dir", {
    description:
      "Directory for a filesystem copy of every scored submission (default: .pi-submit-snapshots beside source)",
    type: "string",
  });

  let patience = DEFAULT_PATIENCE;
  let plateauRawScoreCeiling = DEFAULT_PLATEAU_RAW_SCORE_CEILING;
  let plateauMaxRewinds = DEFAULT_PLATEAU_MAX_REWINDS;
  let scoreEpsilon = DEFAULT_SCORE_EPSILON;
  let lowScoreRawThreshold = DEFAULT_LOW_SCORE_RAW_THRESHOLD;
  let lowScoreMaxRestarts = DEFAULT_LOW_SCORE_MAX_RESTARTS;
  let requireSubmitMaxContinuations =
    DEFAULT_REQUIRE_SUBMIT_MAX_CONTINUATIONS;
  let snapshotDirectory;
  let submitCallObserved = false;
  let submissionOrdinal = 0;
  let bestRecord;
  let noImprovementCount = 0;
  let failedRecordsSinceBest = [];
  let scoredRecordsSinceRestart = [];
  let plateauPending = false;
  let plateauScoreCeilingReached = false;
  let lowScoreRestartPending = false;
  let rewindInProgress = false;
  let rewindCount = 0;
  let lowScoreRestartCount = 0;
  let currentAgentTurnIndex = -1;
  let currentTurnOrdinal = 0;
  let nextTurnOrdinal = 0;
  let pendingSubmissionRecords = [];
  let pendingUnparsedResults = [];
  let contextMustFollowSessionTree = false;
  let abandonedMessageIdentities = new Set();
  const submitCalls = new Map();

  // State used by the require-submit continuation inherited from the reference
  // extension. It is intentionally separate from threshold/plateau continuation.
  let continuationCount = 0;
  let finalSubmitReminderSent = false;
  let thinkingLevelBeforeContinuation;
  let restoreThinkingLevel = false;
  let closeThinkRequestPending = false;
  let continuationTurnPending = false;

  function continuationPrompt(finalReminder = false) {
    const custom = config.value.evaluation.method === "regex"
      ? (finalReminder ? config.value.prompts.finalReminder : config.value.prompts.continuation) : undefined;
    if (custom?.trim()) return custom;
    const prompt = evaluation.continuationPrompt(finalReminder);
    if (prompt) return prompt;
    throw new Error("The selected evaluator must provide a continuation prompt");
  }

  function resetRuntimeState() {
    submitCallObserved = false;
    submissionOrdinal = 0;
    bestRecord = undefined;
    noImprovementCount = 0;
    failedRecordsSinceBest = [];
    scoredRecordsSinceRestart = [];
    plateauPending = false;
    plateauScoreCeilingReached = false;
    lowScoreRestartPending = false;
    rewindInProgress = false;
    rewindCount = 0;
    lowScoreRestartCount = 0;
    currentAgentTurnIndex = -1;
    currentTurnOrdinal = 0;
    nextTurnOrdinal = 0;
    pendingSubmissionRecords = [];
    pendingUnparsedResults = [];
    contextMustFollowSessionTree = false;
    abandonedMessageIdentities = new Set();
    submitCalls.clear();
    continuationCount = 0;
    finalSubmitReminderSent = false;
    thinkingLevelBeforeContinuation = undefined;
    restoreThinkingLevel = false;
    closeThinkRequestPending = false;
    continuationTurnPending = false;
  }

  function refreshLowScoreRestartPending() {
    const bestRaw = recordRawPoints(bestRecord);
    lowScoreRestartPending =
      Number.isFinite(bestRaw) &&
      bestRaw < lowScoreRawThreshold &&
      lowScoreRestartCount < lowScoreMaxRestarts;
  }

  function observePlateauScoreCeiling(record) {
    const rawPoints = recordRawPoints(record);
    if (
      Number.isFinite(rawPoints) &&
      rawPoints >= plateauRawScoreCeiling
    ) {
      plateauScoreCeilingReached = true;
    }
    return plateauScoreCeilingReached;
  }

  function replayScoredRecord(record, checkpointEntryId) {
    const comparisonScore = Number(record.comparisonScore);
    if (!Number.isFinite(comparisonScore)) return;

    submissionOrdinal = Math.max(
      submissionOrdinal,
      Number(record.ordinal) || submissionOrdinal + 1,
    );
    submitCallObserved = true;
    continuationCount = 0;
    finalSubmitReminderSent = false;
    const replayedRecord = {
      ...record,
      comparisonScore,
      checkpointEntryId,
    };
    scoredRecordsSinceRestart.push(replayedRecord);
    const ceilingReached = observePlateauScoreCeiling(replayedRecord);

    if (
      !bestRecord ||
      comparisonScore > bestRecord.comparisonScore + scoreEpsilon
    ) {
      bestRecord = { ...record, comparisonScore, checkpointEntryId };
      noImprovementCount = 0;
      failedRecordsSinceBest = [];
      plateauPending = false;
    } else if (!ceilingReached) {
      noImprovementCount += 1;
      failedRecordsSinceBest.push({ ...record, comparisonScore });
    } else {
      noImprovementCount = 0;
      failedRecordsSinceBest = [];
      plateauPending = false;
    }
    refreshLowScoreRestartPending();
  }

  function restoreStateFromSession(ctx) {
    const branch = ctx.sessionManager.getBranch();
    const recordedToolCallIds = new Set();

    for (const entry of branch) {
      if (entry.type !== "custom") continue;
      if (entry.customType === SUBMISSION_ENTRY && entry.data?.parsedScore) {
        recordedToolCallIds.add(entry.data.toolCallId);
        replayScoredRecord(entry.data, entry.id);
        nextTurnOrdinal = Math.max(
          nextTurnOrdinal,
          Number(entry.data.turnOrdinal) || 0,
        );
      } else if (entry.customType === REWIND_ENTRY) {
        rewindCount = Math.max(rewindCount, Number(entry.data?.rewindCount) || 0);
      } else if (entry.customType === LOW_SCORE_RESTART_ENTRY) {
        lowScoreRestartCount = Math.max(
          lowScoreRestartCount,
          Number(entry.data?.lowScoreRestartCount) || 0,
        );
        submissionOrdinal = Math.max(
          submissionOrdinal,
          Number(entry.data?.submissionOrdinal) || 0,
        );
        // A clean restart begins a fresh score-improvement window.
        submitCallObserved = false;
        continuationCount = 0;
        finalSubmitReminderSent = false;
        bestRecord = undefined;
        noImprovementCount = 0;
        failedRecordsSinceBest = [];
        scoredRecordsSinceRestart = [];
        plateauPending = false;
        plateauScoreCeilingReached = false;
        lowScoreRestartPending = false;
      } else if (entry.customType === REQUIRE_SUBMIT_CONTINUATION_ENTRY) {
        continuationCount = Math.max(
          continuationCount,
          Number(entry.data?.continuationCount) || 0,
        );
        if (entry.data?.finalReminder) finalSubmitReminderSent = true;
      }
    }

    const historical = historicalSubmitCalls(branch, ctx.cwd, evaluation);
    if (historical.calls.size > 0) {
      submitCallObserved = true;
      continuationCount = 0;
      finalSubmitReminderSent = false;
    }

    for (const item of historical.results) {
      if (recordedToolCallIds.has(item.entry.message.toolCallId)) continue;
      for (const score of item.scores) {
        submissionOrdinal += 1;
        replayScoredRecord(
          {
            schemaVersion: 1,
            parsedScore: true,
            ordinal: submissionOrdinal,
            toolCallId: item.entry.message.toolCallId,
            command: item.call.command,
            solutionPath: item.call.invocations[0]?.solutionPath,
            status: score.status,
            score: score.score,
            rawScore: score.rawScore,
            comparisonScore: score.comparisonScore,
            codeChars: score.codeChars,
            uuid: score.uuid,
            detail: score.detail,
            metrics: score.metrics,
            code: undefined,
            codeReadError: "Historical submission predates this extension's code snapshot",
            turnOrdinal: 0,
            agentTurnIndex: -1,
          },
          item.entry.id,
        );
      }
    }

    plateauPending =
      !plateauScoreCeilingReached &&
      Boolean(bestRecord?.checkpointEntryId) &&
      noImprovementCount >= patience &&
      rewindCount < plateauMaxRewinds;
    refreshLowScoreRestartPending();
  }

  function restoreThinkingLevelNow(restoredBy) {
    if (!restoreThinkingLevel) {
      continuationTurnPending = false;
      return;
    }
    const restoredThinkingLevel = thinkingLevelBeforeContinuation;
    pi.setThinkingLevel(restoredThinkingLevel);
    pi.appendEntry(`${EXTENSION_ID}-thinking-restored`, {
      restoredThinkingLevel,
      restoredBy,
    });
    thinkingLevelBeforeContinuation = undefined;
    restoreThinkingLevel = false;
    continuationTurnPending = false;
  }

  function queueRequireSubmitContinuation(lastAssistant, trigger) {
    if (
      finalSubmitReminderSent ||
      closeThinkRequestPending ||
      continuationTurnPending
    ) {
      return false;
    }

    // Keep the configured cap as a real last chance: earlier follow-ups use an
    // assistant <tool_call> prefill, while the final one is a normal user
    // instruction that explicitly names the required submission command.
    continuationCount = Math.min(
      continuationCount + 1,
      requireSubmitMaxContinuations,
    );
    const currentThinkingLevel = pi.getThinkingLevel();
    const finalReminder =
      continuationCount >= requireSubmitMaxContinuations;
    const userMessage = continuationPrompt(finalReminder);

    pi.appendEntry(REQUIRE_SUBMIT_CONTINUATION_ENTRY, {
      continuationCount,
      maxContinuations: requireSubmitMaxContinuations,
      trigger,
      stopReason: lastAssistant?.stopReason,
      userMessage,
      assistantPrefill: finalReminder ? undefined : `${unfinishedThinking(lastAssistant) ? "</think>\n" : ""}${TOOL_CALL_PREFILL}`,
      finalReminder,
      thinkingLevelBeforeContinuation: currentThinkingLevel,
      continuationThinkingLevel: finalReminder ? currentThinkingLevel : "off",
    });

    if (finalReminder) {
      finalSubmitReminderSent = true;
      pi.sendUserMessage(userMessage, { deliverAs: "followUp" });
      return true;
    }

    if (currentThinkingLevel !== "off" && !restoreThinkingLevel) {
      thinkingLevelBeforeContinuation = currentThinkingLevel;
      restoreThinkingLevel = true;
      pi.setThinkingLevel("off");
    }
    closeThinkRequestPending = true;
    // Persist a meaningful user instruction. For the first provider call,
    // before_provider_request removes it from the outbound payload and appends
    // <tool_call> to the preceding assistant message. The session itself stays
    // unchanged, so after the generated tool runs the next request contains a
    // valid user instruction, assistant tool call, and normal toolResult.
    pi.sendUserMessage(userMessage, { deliverAs: "followUp" });
    return true;
  }

  function processParsedScore(score, call, snapshot, output, resultIsError) {
    submissionOrdinal += 1;
    const record = {
      schemaVersion: 1,
      parsedScore: true,
      ordinal: submissionOrdinal,
      toolCallId: call.toolCallId,
      invocationIndex: snapshot?.invocationIndex ?? 0,
      command: call.command,
      submitScriptPath: snapshot?.scriptPath,
      solutionArgument: snapshot?.argument,
      solutionPath: snapshot?.solutionPath,
      code: snapshot?.code,
      codeSha256: snapshot?.codeSha256,
      codeReadError: snapshot?.codeReadError,
      codeSnapshotPhase: snapshot?.codeSnapshotPhase,
      codeSha256BeforeTool: snapshot?.codeSha256BeforeTool,
      codeSha256AfterTool: snapshot?.codeSha256AfterTool,
      uuid: score.uuid,
      status: score.status,
      score: score.score,
      rawScore: score.rawScore,
      rawPoints: Number.isFinite(score.rawScore)
        ? score.rawScore
        : score.score * 100,
      unboundedScore: score.unboundedScore,
      comparisonScore: score.comparisonScore,
      codeChars: score.codeChars,
      detail: score.detail,
      metrics: score.metrics,
      resultIsError,
      toolOutput: compactOutput(output),
      agentTurnIndex: call.agentTurnIndex,
      turnOrdinal: call.turnOrdinal,
      assistantEntryIdAtCall: call.assistantEntryIdAtCall,
      observedAt: new Date().toISOString(),
      bestComparisonScoreBefore: bestRecord?.comparisonScore,
      plateauRawScoreCeiling,
    };
    record.isLowScore = record.rawPoints < lowScoreRawThreshold;
    scoredRecordsSinceRestart.push(record);
    const ceilingReached = observePlateauScoreCeiling(record);
    record.plateauScoreCeilingReached = ceilingReached;

    if (
      !bestRecord ||
      record.comparisonScore > bestRecord.comparisonScore + scoreEpsilon
    ) {
      record.isImprovement = true;
      noImprovementCount = 0;
      failedRecordsSinceBest = [];
      plateauPending = false;
      bestRecord = record;
    } else if (!ceilingReached) {
      record.isImprovement = false;
      noImprovementCount += 1;
      record.noImprovementCount = noImprovementCount;
      failedRecordsSinceBest.push(record);
      if (
        noImprovementCount >= patience &&
        rewindCount < plateauMaxRewinds
      ) {
        plateauPending = true;
      }
    } else {
      record.isImprovement = false;
      noImprovementCount = 0;
      failedRecordsSinceBest = [];
      plateauPending = false;
    }

    refreshLowScoreRestartPending();
    pendingSubmissionRecords.push(record);
    return record;
  }

  function flushPendingRecords(ctx, flushedBy) {
    for (const record of pendingSubmissionRecords) {
      record.flushedBy = flushedBy;
      record.patience = patience;
      record.plateauRawScoreCeiling = plateauRawScoreCeiling;
      record.scoreEpsilon = scoreEpsilon;
      record.lowScoreRawThreshold = lowScoreRawThreshold;
      pi.appendEntry(SUBMISSION_ENTRY, record);
      const entryId = ctx.sessionManager.getLeafId();
      record.checkpointEntryId = entryId;
      if (record.isImprovement && bestRecord === record) {
        bestRecord = { ...record, checkpointEntryId: entryId };
      }
      for (const listener of submissionListeners) listener(record, ctx);
    }
    pendingSubmissionRecords = [];

    for (const unparsed of pendingUnparsedResults) {
      pi.appendEntry(`${EXTENSION_ID}-unparsed-result`, {
        ...unparsed,
        flushedBy,
      });
    }
    pendingUnparsedResults = [];

    plateauPending =
      plateauPending &&
      !plateauScoreCeilingReached &&
      Boolean(bestRecord?.checkpointEntryId) &&
      noImprovementCount >= patience &&
      rewindCount < plateauMaxRewinds;
  }

  function originalTaskCheckpoint(branch) {
    const firstUserEntry = branch.find(
      (entry) => entry.type === "message" && entry.message?.role === "user",
    );
    return firstUserEntry ?? branch[0];
  }

  async function performLowScoreRestart(ctx) {
    if (
      rewindInProgress ||
      !lowScoreRestartPending ||
      lowScoreRestartCount >= lowScoreMaxRestarts
    ) {
      return false;
    }
    rewindInProgress = true;

    try {
      const sessionManager = ctx.sessionManager;
      const oldLeafId = sessionManager.getLeafId();
      const branch = sessionManager.getBranch();
      const checkpoint = originalTaskCheckpoint(branch);
      const checkpointIndex = checkpoint
        ? branch.findIndex((entry) => entry.id === checkpoint.id)
        : -1;
      if (!oldLeafId || !checkpoint || checkpointIndex < 0) {
        throw new Error("Could not find the original task checkpoint");
      }
      if (typeof sessionManager.branchWithSummary !== "function") {
        throw new Error(
          "This Pi version does not expose SessionManager.branchWithSummary",
        );
      }

      for (const message of buildSessionContext(
        sessionManager.getEntries(),
        oldLeafId,
      ).messages) {
        abandonedMessageIdentities.add(messageIdentity(message));
      }

      const lowScoreRecords = [...scoredRecordsSinceRestart];
      const summaryPrompt = lowScoreSummaryPrompt(
        lowScoreRecords,
        lowScoreRawThreshold,
      );
      const { summary, usage, request: summaryRequest } =
        await summarizeBranchForTraining(
          pi,
          ctx,
          sessionManager,
          oldLeafId,
          summaryPrompt,
          "low-score branch summary",
          config.value.policy.branchSummaryMaxRetries,
        );
      const bestRaw = recordRawPoints(bestRecord);
      const nextRestartCount = lowScoreRestartCount + 1;
      const details = {
        extension: EXTENSION_ID,
        schemaVersion: 1,
        kind: "low-score-clean-restart",
        prompt: summaryPrompt,
        summaryRequest,
        oldLeafId,
        checkpointEntryId: checkpoint.id,
        rawScoreThreshold: lowScoreRawThreshold,
        bestRawScore: bestRaw,
        submissions: lowScoreRecords.map((record) => ({
          ordinal: record.ordinal,
          score: record.score,
          rawScore: record.rawScore,
          solutionPath: record.solutionPath,
          codeSha256: record.codeSha256,
          snapshotCopy: record.snapshotCopy,
          detail: record.detail,
          metrics: record.metrics,
        })),
      };
      const summaryEntryId = sessionManager.branchWithSummary(
        checkpoint.id,
        summary,
        details,
        true,
        usage,
      );
      contextMustFollowSessionTree = true;
      lowScoreRestartCount = nextRestartCount;
      lowScoreRestartPending = false;
      plateauPending = false;
      plateauScoreCeilingReached = false;
      submitCallObserved = false;
      continuationCount = 0;
      finalSubmitReminderSent = false;
      bestRecord = undefined;
      noImprovementCount = 0;
      failedRecordsSinceBest = [];
      scoredRecordsSinceRestart = [];

      pi.appendEntry(LOW_SCORE_RESTART_ENTRY, {
        ...details,
        lowScoreRestartCount,
        submissionOrdinal,
        summaryEntryId,
      });

      const copiedPaths = lowScoreRecords
        .map((record) => record.snapshotCopy?.path)
        .filter(Boolean);
      const copyText = copiedPaths.length > 0
        ? `Submitted candidates were copied to: ${copiedPaths.join(", ")}.`
        : "The source snapshots could not be copied; inspect the current solution file carefully.";
      pi.sendUserMessage(
        `The best judge result was raw=${bestRaw}/100, below the ${lowScoreRawThreshold}/100 low-score boundary. ` +
          `${copyText} The conversation was rewound to the original task, and the attached compacted summary records the previous errors and failed assumptions. ` +
          "Solve the problem again from first principles. Do not merely patch or repeat the low-scoring approach; re-check the constraints, derive a materially different correct algorithm, rewrite the solution as needed, test it, and submit again.",
        { deliverAs: "followUp" },
      );
      return true;
    } catch (error) {
      lowScoreRestartPending = false;
      lowScoreRestartCount += 1;
      const errorMessage = error instanceof Error ? error.message : String(error);
      pi.appendEntry(`${EXTENSION_ID}-low-score-restart-error`, {
        error: errorMessage,
        rawScoreThreshold: lowScoreRawThreshold,
        bestRawScore: recordRawPoints(bestRecord),
        lowScoreRestartCount,
      });
      pi.sendUserMessage(
        `The best score remains below ${lowScoreRawThreshold}/100. ` +
          "Continue autonomously and solve the task again from first principles instead of repeating the current approach.",
        { deliverAs: "followUp" },
      );
      return true;
    } finally {
      rewindInProgress = false;
    }
  }

  async function performPlateauRewind(ctx) {
    if (
      rewindInProgress ||
      !plateauPending ||
      plateauScoreCeilingReached ||
      rewindCount >= plateauMaxRewinds ||
      !bestRecord?.checkpointEntryId
    ) {
      return false;
    }
    rewindInProgress = true;

    try {
      const sessionManager = ctx.sessionManager;
      const oldLeafId = sessionManager.getLeafId();
      const branch = sessionManager.getBranch();
      const checkpointIndex = branch.findIndex(
        (entry) => entry.id === bestRecord.checkpointEntryId,
      );
      if (checkpointIndex < 0 || !oldLeafId) {
        throw new Error("The best submission checkpoint is not on the active branch");
      }

      for (const message of buildSessionContext(
        sessionManager.getEntries(),
        oldLeafId,
      ).messages) {
        // Keep this cumulative: AgentSession still contains suffixes abandoned
        // by earlier rewinds until Pi reloads its active session state.
        abandonedMessageIdentities.add(messageIdentity(message));
      }

      const summaryPrompt = plateauSummaryPrompt(failedRecordsSinceBest);
      const { summary, usage, request: summaryRequest } =
        await summarizeBranchForTraining(
          pi,
          ctx,
          sessionManager,
          oldLeafId,
          summaryPrompt,
          "score-plateau branch summary",
          config.value.policy.branchSummaryMaxRetries,
        );
      const restoreResult = await restoreBestCode(bestRecord);

      // Extension event contexts intentionally expose SessionManager as read-only,
      // while automatic tree navigation is only exposed to command handlers. At
      // turn_end the current tool batch has completed and event handlers are
      // awaited before the next provider request, so use the public
      // SessionManager tree primitive directly, then make the context hook below
      // source requests from that active tree until Pi next reloads agent state.
      if (typeof sessionManager.branchWithSummary !== "function") {
        throw new Error(
          "This Pi version does not expose SessionManager.branchWithSummary",
        );
      }

      const nextRewindCount = rewindCount + 1;
      const details = {
        extension: EXTENSION_ID,
        schemaVersion: 1,
        kind: "score-plateau-rewind",
        prompt: summaryPrompt,
        summaryRequest,
        oldLeafId,
        checkpointEntryId: bestRecord.checkpointEntryId,
        patience,
        plateauRawScoreCeiling,
        maxRewinds: plateauMaxRewinds,
        noImprovementCount,
        bestSubmission: {
          ordinal: bestRecord.ordinal,
          score: bestRecord.score,
          rawScore: bestRecord.rawScore,
          comparisonScore: bestRecord.comparisonScore,
          solutionPath: bestRecord.solutionPath,
          codeSha256: bestRecord.codeSha256,
          snapshotCopy: bestRecord.snapshotCopy,
        },
        failedSubmissions: failedRecordsSinceBest.map((record) => ({
          ordinal: record.ordinal,
          score: record.score,
          rawScore: record.rawScore,
          solutionPath: record.solutionPath,
          codeSha256: record.codeSha256,
          snapshotCopy: record.snapshotCopy,
          detail: record.detail,
          metrics: record.metrics,
        })),
        restoreResult,
      };

      const summaryEntryId = sessionManager.branchWithSummary(
        bestRecord.checkpointEntryId,
        summary,
        details,
        true,
        usage,
      );
      contextMustFollowSessionTree = true;
      rewindCount = nextRewindCount;
      noImprovementCount = 0;
      failedRecordsSinceBest = [];
      plateauPending = false;

      pi.appendEntry(REWIND_ENTRY, {
        ...details,
        rewindCount,
        summaryEntryId,
      });

      const restoreText = restoreResult.restored
        ? `The best submitted code was restored to ${restoreResult.path}.`
        : `The code snapshot could not be restored (${restoreResult.error}); inspect the target file before changing it.`;
      // This runs at turn_end while the agent loop is still active. Steering
      // delivers the restart instruction before the loop can issue another
      // provider request from the abandoned suffix.
      pi.sendUserMessage(
        `The score plateau policy rewound this session to submission #${bestRecord.ordinal}, ` +
          `the best checkpoint (score=${bestRecord.score}, raw=${bestRecord.rawScore}/100). ` +
          `${restoreText} The attached branch summary records the abandoned non-improving attempts. ` +
          "Continue autonomously from the best checkpoint, avoid repeating those failed approaches, pursue a materially different fix, and submit again when ready.",
        { deliverAs: "steer" },
      );
      return true;
    } catch (error) {
      plateauPending = false;
      const errorMessage = error instanceof Error ? error.message : String(error);
      pi.appendEntry(`${EXTENSION_ID}-rewind-error`, {
        error: errorMessage,
        bestSubmissionOrdinal: bestRecord?.ordinal,
        checkpointEntryId: bestRecord?.checkpointEntryId,
      });
      // Do not let a Pi API/version mismatch terminate a single-shot Harbor run.
      // The full failed branch is still in context, so continue without rewind.
      pi.sendUserMessage(
        `The submission score has failed to improve for ${patience} attempts. ` +
          "Continue autonomously, review the recent failed submissions, and try a materially different approach.",
        { deliverAs: "steer" },
      );
      return true;
    } finally {
      rewindInProgress = false;
    }
  }

  pi.on("session_start", (_event, ctx) => {
    resetRuntimeState();
    config.load(ctx.cwd);
    helperConfig.load(ctx.cwd);
    applyConfiguration();
    evaluation.syncTools(ctx);
    restoreStateFromSession(ctx);
    if (config.value.features.statusUI) ctx.ui.notify("Interactive tasks loaded; /interactive-tasks feature flags", "info");
    pi.appendEntry(`${EXTENSION_ID}-configuration`, {
      patience,
      plateauRawScoreCeiling,
      plateauMaxRewinds,
      scoreEpsilon,
      lowScoreRawThreshold,
      lowScoreMaxRestarts,
      requireSubmitMaxContinuations,
      snapshotDirectory:
        snapshotDirectory ?? ".pi-submit-snapshots beside submitted source",
      copyEveryScoredSubmission: true,
      lowScoreRestartOnlyOnAutonomousStop: true,
      plateauRewindAtTurnEnd: true,
      plateauStopsAtScoreCeiling: true,
      thresholdContinuation: config.value.features.thresholdContinuation,
      requireSubmitContinuation: config.value.features.requireSubmit,
    });
  });

  pi.on("turn_start", (event) => {
    currentAgentTurnIndex = event.turnIndex;
    nextTurnOrdinal += 1;
    currentTurnOrdinal = nextTurnOrdinal;
  });

  pi.on("tool_call", async (event, ctx) => {
    const blocked = evaluation.guardToolCall(event, ctx);
    if (blocked) return blocked;
    const command = event.input?.command;
    const invocations = evaluation.matchToolCall(event, ctx);
    if (invocations.length === 0) return;

    submitCallObserved = true;
    continuationCount = 0;
    finalSubmitReminderSent = false;
    const snapshots = await Promise.all(
      invocations.map(async (invocation, invocationIndex) => ({
        ...(await snapshotInvocation(invocation)),
        invocationIndex,
      })),
    );
    submitCalls.set(event.toolCallId, {
      toolCallId: event.toolCallId,
      command,
      snapshots,
      agentTurnIndex: currentAgentTurnIndex,
      turnOrdinal: currentTurnOrdinal,
      assistantEntryIdAtCall: ctx.sessionManager.getLeafId(),
    });
  });

  pi.on("tool_result", async (event, ctx) => {
    let call = submitCalls.get(event.toolCallId);
    if (!call) {
      const command = event.input?.command;
      if (evaluation.isWaiting()) return;
      const invocations = evaluation.matchToolCall(event, ctx);
      if (invocations.length === 0) return;
      submitCallObserved = true;
      continuationCount = 0;
      finalSubmitReminderSent = false;
      const snapshots = await Promise.all(
        invocations.map(async (invocation, invocationIndex) => ({
          ...(await snapshotInvocation(invocation)),
          invocationIndex,
        })),
      );
      call = {
        toolCallId: event.toolCallId,
        command,
        snapshots,
        agentTurnIndex: currentAgentTurnIndex,
        turnOrdinal: currentTurnOrdinal,
        assistantEntryIdAtCall: ctx.sessionManager.getLeafId(),
      };
    }

    const output = contentText(event.details?.smallModelHelper?.originalContent ?? event.content);
    const scores = evaluation.parseToolResult(event, ctx);
    const snapshotsAfterTool = await Promise.all(
      call.snapshots.map((snapshot) => snapshotInvocation(snapshot)),
    );
    if (scores.length === 0) {
      pendingUnparsedResults.push({
        schemaVersion: 1,
        toolCallId: event.toolCallId,
        command: call.command,
        snapshots: call.snapshots.map((snapshot, index) =>
          chooseSubmittedSnapshot(
            snapshot,
            snapshotsAfterTool[index],
            undefined,
          ),
        ),
        resultIsError: event.isError,
        toolOutput: compactOutput(output),
        agentTurnIndex: call.agentTurnIndex,
        turnOrdinal: call.turnOrdinal,
        observedAt: new Date().toISOString(),
      });
      submitCalls.delete(event.toolCallId);
      return;
    }

    for (let index = 0; index < scores.length; index += 1) {
      const snapshotIndex = Math.min(index, call.snapshots.length - 1);
      const snapshot = chooseSubmittedSnapshot(
        call.snapshots[snapshotIndex],
        snapshotsAfterTool[snapshotIndex],
        scores[index].codeChars,
      );
      const record = processParsedScore(
        scores[index],
        call,
        snapshot,
        output,
        event.isError,
      );
      record.snapshotCopy = await archiveSubmission(
        record,
        snapshotDirectory,
        ctx.cwd,
      );
      // Guard remaining tool calls in this same turn. Persistence/publication
      // still happens at turn_end after Pi has saved the tool result.
      if (service.treeChildStopAfterFirstSubmission) {
        service.treeChildFinished = true;
        break;
      }
    }
    submitCalls.delete(event.toolCallId);
  });

  pi.on("turn_end", async (event, ctx) => {
    flushPendingRecords(ctx, "turn_end");
    if (continuationTurnPending) restoreThinkingLevelNow("turn_end");
    if (evaluation.isWaiting()) {
      // The artifact tool has finished and its result is persisted. Stop before
      // the loop issues another provider request while a human is submitting it.
      ctx.abort();
      return;
    }

    // Plateau is a turn-local decision: all tool results and the submission
    // checkpoint have been persisted by the time turn_end is emitted. Rewind
    // here instead of waiting for agent_end, which may never arrive while the
    // model keeps producing tool calls. Low-score restart intentionally remains
    // in the agent_end handler below.
    if (plateauPending && !isProviderFailure(event.message)) {
      await performPlateauRewind(ctx);
    }
  });

  // After a direct in-process tree rewind, AgentSession's message array still
  // contains the abandoned suffix. Rebuild provider context from SessionManager's
  // active branch. New messages not yet persisted are merged by timestamp.
  pi.on("context", (event, ctx) => {
    if (!contextMustFollowSessionTree) return undefined;
    try {
      const sessionContext = buildSessionContext(
        ctx.sessionManager.getEntries(),
        ctx.sessionManager.getLeafId(),
      );
      const messages = [...sessionContext.messages];
      const identities = new Set(messages.map(messageIdentity));
      for (const message of event.messages) {
        const identity = messageIdentity(message);
        if (
          identities.has(identity) ||
          abandonedMessageIdentities.has(identity)
        ) {
          continue;
        }
        messages.push(message);
        identities.add(identity);
      }
      // Rebuilding from the raw branch also restores helper control records.
      // Normalize again after reconstruction; leave rewind selection unchanged.
      return { messages: findService(pi, "pi-small-model-helper:service")?.normalizeContext?.(messages) ?? messages };
    } catch (error) {
      pi.appendEntry(`${EXTENSION_ID}-context-sync-error`, {
        error: error instanceof Error ? error.message : String(error),
      });
      return undefined;
    }
  });

  pi.on("context", (event, ctx) => {
    if (!closeThinkRequestPending || ctx.model?.api !== "openai-completions") return;
    const messages = materializeThinkingContext(event.messages, { prompts: [continuationPrompt()] });
    if (messages) return { messages };
  });

  // Threshold auto-compaction deliberately does not retry in Pi. Queueing here
  // happens before _runAutoCompaction checks hasQueuedMessages(), so the same
  // single-shot Harbor prompt continues instead of reaching agent_settled.
  pi.on("session_compact", (event, ctx) => {
    contextMustFollowSessionTree = false;
    abandonedMessageIdentities = new Set();
    if (event.reason !== "threshold" || event.willRetry) return;
    const helper = findService(pi, "pi-small-model-helper:service");
    if (!config.value.features.thresholdContinuation || !(helper?.config ?? helperConfig).value.features.compaction || evaluation.isWaiting()) return;

    // A threshold compaction can also run as the preflight for an already
    // submitted user prompt. That prompt is the continuation; starting a nested
    // run here would race it. Harbor's post-agent compaction is non-idle.
    if (ctx.isIdle()) {
      pi.appendEntry(`${EXTENSION_ID}-threshold-continuation-covered`, {
        compactionEntryId: event.compactionEntry.id,
        reason: event.reason,
        coveredBy: "in-flight-user-prompt",
      });
      return;
    }

    if (ctx.hasPendingMessages()) {
      pi.appendEntry(`${EXTENSION_ID}-threshold-continuation-covered`, {
        compactionEntryId: event.compactionEntry.id,
        reason: event.reason,
        coveredBy: "queued-message",
      });
      return;
    }

    const thresholdPrompt = (helper?.config ?? helperConfig).value.compaction.prompt || THRESHOLD_CONTINUATION_PROMPT;
    pi.appendEntry(`${EXTENSION_ID}-threshold-continuation`, {
      compactionEntryId: event.compactionEntry.id,
      reason: event.reason,
      prompt: thresholdPrompt,
    });
    pi.sendUserMessage(thresholdPrompt, {
      deliverAs: "followUp",
    });
  });

  pi.on("before_provider_request", (event, ctx) => {
    if (!closeThinkRequestPending) return undefined;

    const skipPrefill = (reason) => {
      // Fall back to the persisted user instruction instead of leaving the
      // continuation state stuck when a provider uses an unexpected payload.
      closeThinkRequestPending = false;
      continuationTurnPending = true;
      pi.appendEntry(`${EXTENSION_ID}-require-submit-prefill-skipped`, {
        continuationCount,
        reason,
      });
      return undefined;
    };

    if (ctx.model?.api !== "openai-completions") return skipPrefill("provider does not support chat-completions assistant prefill");
    const result = applyAssistantPrefill(event.payload, {
      prompts: [continuationPrompt()],
      suffix: TOOL_CALL_PREFILL,
    });
    if (!result.payload) return skipPrefill(result.reason);
    const { payload, storedUserMessage: exactText } = result;
    closeThinkRequestPending = false;
    continuationTurnPending = true;
    pi.appendEntry(`${EXTENSION_ID}-require-submit-request`, {
      continuationCount,
      storedUserMessage: exactText,
      assistantPrefill: result.assistantPrefill,
      closedThinking: result.closedThinking,
      prefillStrategy: "append-to-previous-assistant",
      removedOutboundUserMessage: true,
      continueFinalMessage: true,
      enableThinking: false,
      preserveThinking: true,
    });
    return payload;
  });

  pi.on("agent_end", async (event, ctx) => {
    flushPendingRecords(ctx, "agent_end-fallback");

    const lastAssistant = lastAssistantMessage(event.messages);
    try { await evaluation.captureAnswer(lastAssistant, ctx); }
    catch (error) { ctx.ui?.notify(`Evaluation artifact: ${error.message}`, "error"); }
    if (evaluation.isWaiting() || findService(pi, "pi-small-model-helper:service")?.isRecovering()) return;
    const manualLowScoreRestart = isManualLowScoreRestartRequest(
      event.messages,
      ctx,
    );
    // A low score only makes the task eligible. Do not restart on the submit
    // tool result itself, a length/error stop, or while a queued continuation
    // still exists. Run the clean re-solve when the assistant voluntarily emits
    // a final stop, or when an operator uses the exact manual trigger marker.
    if (
      lowScoreRestartPending &&
      (isAutonomousAssistantStop(lastAssistant, ctx) || manualLowScoreRestart)
    ) {
      if (manualLowScoreRestart) {
        pi.appendEntry(`${EXTENSION_ID}-manual-low-score-restart-request`, {
          prompt: MANUAL_LOW_SCORE_RESTART_PROMPT,
          stopReason: lastAssistant?.stopReason,
          bestRawScore: recordRawPoints(bestRecord),
          rawScoreThreshold: lowScoreRawThreshold,
        });
      }
      if (await performLowScoreRestart(ctx)) return;
    }
    // Plateau rewind is handled at turn_end, immediately after the scored
    // submission is persisted. Keep this handler focused on the original
    // low-score/agent-end policy and the require-submit continuation.

    // Pi owns context/length recovery; the helper owns thinking-budget recovery.
    // Do not start manual compaction or queue a no-submit continuation that
    // would bypass Pi's bounded recovery, including when native compaction fails.
    if (lastAssistant?.stopReason === "length") return;

    // Preserve the reference extension's behavior: if the agent stopped before
    // ever invoking submit.sh, continue it with tools. The configured final
    // follow-up is a plain-language submission reminder rather than a prefill.
    if (!config.value.features.requireSubmit || submitCallObserved || isProviderFailure(lastAssistant)) return;
    if (
      closeThinkRequestPending ||
      continuationTurnPending
    ) {
      return;
    }
    if (
      continuationCount >= requireSubmitMaxContinuations
    ) {
      pi.appendEntry(`${EXTENSION_ID}-require-submit-limit-reached`, {
        continuationCount,
        maxContinuations: requireSubmitMaxContinuations,
        stopReason: lastAssistant?.stopReason,
        finalReminderSent: true,
      });
      return;
    }
    queueRequireSubmitContinuation(lastAssistant, "agent-end:no-submit");
  });

  pi.on("agent_settled", () => {
    restoreThinkingLevelNow("agent_settled");
  });
  return service;
}
