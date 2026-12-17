import { findService, publishService } from "./continuation.js";
/**
 * Shared continuation for threshold compaction and explicitly delegated compactions.
 *
 * Usage:
 *   pi -e ./configs/extensions/pi-small-model-helper/index.js ...
 *
 * Configuration:
 *   --compaction-max-continuations 10
 *   PI_COMPACTION_MAX_CONTINUATIONS=10
 *   PI_THRESHOLD_CONTINUATION_PROMPT="..."
 *
 * The limit counts only follow-ups sent by this extension. Continuations that
 * Pi already provides (overflow retry, an in-flight prompt, or a queued message)
 * are not counted. The count is persisted in the active session branch.
 */

const EXTENSION_ID = "compaction-continuation";
const CONTINUATION_ENTRY = EXTENSION_ID;
const DEFAULT_MAX_CONTINUATIONS = 2;
const DEFAULT_CONTINUATION_PROMPT =
  "Context compaction has completed. Continue executing the original task autonomously from the compacted context. Inspect the current files and state, then keep using tools; do not merely summarize what remains.";

function parseNonNegativeInteger(value, fallback) {
  const text = String(value ?? "").trim();
  if (!/^\d+$/.test(text)) return fallback;
  const parsed = Number(text);
  return Number.isSafeInteger(parsed) ? parsed : fallback;
}

function configuredMaxContinuations(pi) {
  return parseNonNegativeInteger(
    pi.getFlag("compaction-max-continuations") ??
      process.env.PI_COMPACTION_MAX_CONTINUATIONS,
    DEFAULT_MAX_CONTINUATIONS,
  );
}

function restoreContinuationCount(ctx) {
  let count = 0;
  for (const entry of ctx.sessionManager.getBranch()) {
    if (
      entry.type === "custom" &&
      entry.customType === CONTINUATION_ENTRY
    ) {
      count = Math.max(
        count,
        parseNonNegativeInteger(entry.data?.continuationCount, 0),
      );
    }
  }
  return count;
}

export default function compactionContinuation(pi, getConfig) {
  const existing = findService(pi, "pi-small-model-helper:compaction");
  if (existing) return existing;
  // Explicit callers invoke this only after their compaction has fully completed,
  // not during session_compact while Pi's event subscription is disconnected.
  const service = { continueAfterCompaction: (event, ctx) => continueCompaction(event, ctx, true) };
  publishService(pi, "pi-small-model-helper:compaction", service);
  pi.registerFlag("compaction-max-continuations", {
    description:
      "Maximum helper follow-ups after threshold or delegated compaction; 0 disables them (default: 2)",
    type: "string",

  });

  let continuationCount = 0;
  let maxContinuations = DEFAULT_MAX_CONTINUATIONS;

  pi.on("session_start", (_event, ctx) => {
    maxContinuations = configuredMaxContinuations(pi);
    continuationCount = restoreContinuationCount(ctx);
  });

  function continueCompaction(event, ctx, requested = false) {
    const config = findService(pi, "pi-small-model-helper:service")?.config.value ?? getConfig?.();
    if (config && !config.features.compaction) return;
    const interactive = findService(pi, "pi-interactive-tasks:service");
    if (interactive?.isWaiting?.() || findService(pi, "pi-small-model-helper:service")?.isRecovering?.()) return;
    if (!requested && interactive?.handlesThreshold) return;
    if (config) maxContinuations = parseNonNegativeInteger(pi.getFlag("compaction-max-continuations"), config.compaction.maxContinuations);
    // User-requested /compact never auto-resumes. A plugin may explicitly hand
    // off its own completed compaction; Pi's native retry always takes priority.
    if ((!requested && event.reason !== "threshold") || event.willRetry) return;

    // Threshold compaction may be preflight for a user prompt, or another
    // extension may already have queued work. In either case Pi will continue.
    if ((!requested && ctx.isIdle()) || ctx.hasPendingMessages()) return;

    if (continuationCount >= maxContinuations) {
      pi.appendEntry(`${EXTENSION_ID}-limit-reached`, {
        continuationCount,
        maxContinuations,
        compactionEntryId: event.compactionEntry?.id,
        reason: event.reason,
      });
      return;
    }

    continuationCount += 1;
    const prompt =
      config?.compaction.prompt?.trim() ||
      process.env.PI_THRESHOLD_CONTINUATION_PROMPT?.trim() ||
      DEFAULT_CONTINUATION_PROMPT;
    pi.appendEntry(CONTINUATION_ENTRY, {
      continuationCount,
      maxContinuations,
      compactionEntryId: event.compactionEntry?.id,
      reason: event.reason,
      trigger: requested ? "delegated-compaction" : "threshold",
      prompt,
    });
    pi.sendUserMessage(prompt, { deliverAs: "followUp" });
  }
  pi.on("session_compact", (event, ctx) => continueCompaction(event, ctx));
  return service;
}
