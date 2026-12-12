import { estimateTokens } from "@earendil-works/pi-coding-agent";
import { findService } from "./continuation.js";

const AUDIT = "small-model-helper-stream-error-compaction";
const TOKEN_FIELDS = ["input", "output", "cacheRead", "cacheWrite", "totalTokens"];

function allZero(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value) &&
    Object.values(value).every((part) => typeof part === "object" ? allZero(part) : part === 0);
}

export function isEmptyStreamError(message) {
  if (message?.role !== "assistant" || message.stopReason !== "error" ||
      !message.errorMessage?.includes("Stream ended without finish_reason")) return false;
  const content = message.content;
  const empty = content === "" || (Array.isArray(content) && content.every((part) =>
    (part.type === "text" && part.text === "") || (part.type === "thinking" && part.thinking === "")));
  return empty && TOKEN_FIELDS.every((key) => message.usage?.[key] === 0) && allZero(message.usage);
}

/** Take over only a repeated, empty transport failure with evidence of a full context. */
export function registerStreamErrorCompaction(pi, getConfig, continuation) {
  let candidate;
  let toolKey;
  let failures = 0;
  let attempted = false;
  let pending;
  let generation = 0;

  function reset() {
    candidate = undefined;
    toolKey = undefined;
    failures = 0;
    attempted = false;
    pending = undefined;
    generation++;
  }
  function blocked() {
    const interactive = findService(pi, "pi-interactive-tasks:service");
    return interactive?.isWaiting?.() || interactive?.treeSucceeded;
  }
  for (const event of ["session_start", "session_switch", "session_tree", "session_fork", "session_shutdown", "model_select"]) {
    pi.on(event, reset);
  }
  pi.on("input", (event) => { if (event.source !== "extension") reset(); });
  pi.on("session_compact", () => {
    // Keep our in-flight operation alive until compact() has fully completed.
    if (!pending) reset();
  });

  pi.on("context", (event, ctx) => {
    candidate = undefined;
    if (!getConfig().features.streamErrorCompaction || pending) return;
    // Native retries remove the failed assistant from live context. A resumed
    // session may still contain it; ignore only this exact empty error shape.
    let index = event.messages.length - 1;
    while (index >= 0 && isEmptyStreamError(event.messages[index])) index--;
    const previous = event.messages[index];
    if (previous?.role !== "toolResult") return;
    const usage = ctx.getContextUsage?.();
    const tokens = Number.isFinite(usage?.tokens) ? usage.tokens
      : event.messages.reduce((sum, message) => sum + estimateTokens(message), 0);
    candidate = {
      key: previous.toolCallId ?? previous,
      toolCallId: previous.toolCallId,
      toolName: previous.toolName,
      toolResultTokens: estimateTokens(previous),
      contextTokens: tokens,
      contextWindow: usage?.contextWindow ?? ctx.model?.contextWindow,
      outputTokenBudget: 0,
    };
  });

  pi.on("before_provider_request", (event) => {
    if (!candidate || pending) return;
    const payload = event.payload;
    const budget = payload?.max_completion_tokens ?? payload?.max_tokens ?? payload?.max_output_tokens;
    candidate.outputTokenBudget = Number.isFinite(budget) && budget > 0 ? budget : 0;
  });

  pi.on("message_end", (event, ctx) => {
    const message = event.message;
    if (message?.role !== "assistant" || pending) return;
    const config = getConfig();
    const settings = config.streamErrorCompaction;
    if (!config.features.streamErrorCompaction || blocked() || ctx.signal?.aborted ||
        ctx.hasPendingMessages() || !isEmptyStreamError(message) || !candidate ||
        candidate.toolResultTokens < settings.minToolResultTokens ||
        !Number.isFinite(candidate.contextWindow) || candidate.contextWindow <= 0 ||
        candidate.contextTokens + candidate.outputTokenBudget < candidate.contextWindow * settings.contextThreshold) {
      failures = 0;
      // A completed response starts a new episode; failures after an attempted
      // compaction must not launch another compaction for the same tool result.
      if (!["error", "aborted"].includes(message.stopReason)) { attempted = false; toolKey = undefined; }
      return;
    }
    if (toolKey !== candidate.key) { failures = 0; attempted = false; toolKey = candidate.key; }
    if (attempted) return;
    failures++;
    const { key, ...evidence } = candidate;
    pi.appendEntry(`${AUDIT}-match`, { ...evidence, failures, errorThreshold: settings.errorThreshold });
    if (failures < settings.errorThreshold) return;

    attempted = true;
    pending = { generation, ...evidence, failures, phase: "queued" };
    pi.appendEntry(`${AUDIT}-request`, { ...evidence, failures, errorThreshold: settings.errorThreshold,
      originalStopReason: message.stopReason, errorMessage: message.errorMessage, usage: message.usage });
    // abort() alone cannot stop Pi's post-run error retry. Mark our intercepted
    // response as aborted, keeping its diagnostic, and compact at the first idle
    // event. Awaiting compact here would deadlock on the active agent run.
    ctx.abort();
    return { message: { ...message, stopReason: "aborted" } };
  });

  pi.on("agent_settled", async (_event, ctx) => {
    const request = pending;
    if (!request || request.phase !== "queued") return;
    if (!getConfig().features.streamErrorCompaction || blocked() || ctx.hasPendingMessages() || !ctx.isIdle()) {
      pending = undefined;
      return;
    }
    request.phase = "compacting";
    const current = () => pending === request && request.generation === generation;
    await new Promise((resolve) => {
      const onError = (error) => {
        if (current()) {
          pending = undefined;
          pi.appendEntry(`${AUDIT}-failed`, { error: error.message });
          ctx.ui?.notify(`Stream error compaction failed: ${error.message}`, "warning");
        }
        resolve();
      };
      try {
        ctx.compact({
          onComplete: (result) => {
            if (current()) {
              pending = undefined;
              candidate = undefined;
              failures = 0;
              pi.appendEntry(`${AUDIT}-complete`, { tokensBefore: result.tokensBefore });
              continuation.continueAfterCompaction({ reason: "manual", willRetry: false }, ctx);
            }
            resolve();
          },
          onError,
        });
      } catch (error) { onError(error); }
    });
  });

  return { isRecovering: () => Boolean(pending) };
}
