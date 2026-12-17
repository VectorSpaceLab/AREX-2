import { randomUUID } from "node:crypto";
import { createHelperConfig, FEATURE_ROWS } from "./defaults.js";
import { registerBashTimeout } from "./bash-timeout.js";
import registerCompaction from "./compaction.js";
import { registerStreamErrorCompaction } from "./stream-error-compaction.js";
import { registerSummaryRetry } from "./summary-hooks.js";
import { findService, publishService } from "./continuation.js";
import { THINKING_RECOVERY, normalizeThinkingHistory, thinkingRecoveryRequest } from "./thinking-recovery.js";
import { registerSettingsCommand } from "./settings-ui.js";
import { assistantText, normalizeSchema, parseTextToolCalls, validateCall } from "./tool-recovery.js";
import { capThinkingRequest, truncatedThinking } from "./thinking.js";

const CHANNEL = "pi-small-model-helper:service";

export default function smallModelHelper(pi) {
  const existing = findService(pi, CHANNEL);
  if (existing) return existing;
  const config = createHelperConfig();
  let pendingThinking;
  let thinkingRetries = 0;
  let recoveries = 0;
  let unsupportedNotified = false;
  let preserveRecoveredThinking = false;
  let streamErrorCompaction;
  const service = { config, isRecovering: () => Boolean(pendingThinking) || Boolean(streamErrorCompaction?.isRecovering()), normalizeContext: normalizeContextMessages };
  publishService(pi, CHANNEL, service);

  function restoreThinking() {
    if (pendingThinking?.previousLevel !== undefined) pi.setThinkingLevel(pendingThinking.previousLevel);
    pendingThinking = undefined;
  }
  function reset() { restoreThinking(); thinkingRetries = 0; recoveries = 0; unsupportedNotified = false; preserveRecoveredThinking = false; }
  pi.on("session_start", (_event, ctx) => {
    reset();
    config.load(ctx.cwd);
    if (config.value.features.statusUI) ctx.ui.notify("Small-model helper loaded; /small-model-helper feature flags", "info");
  });
  for (const event of ["session_switch", "session_tree", "session_fork", "session_shutdown"]) pi.on(event, reset);
  pi.on("input", (event) => { if (event.source !== "extension") reset(); });
  registerSettingsCommand(pi, "small-model-helper", config, FEATURE_ROWS, () => {
    if (!config.value.features.thinkingBudget) restoreThinking();
  });
  registerBashTimeout(pi, () => config.value);
  const compaction = registerCompaction(pi, () => config.value);
  registerSummaryRetry(pi, () => config.value);

  function normalizeContextMessages(messages) {
    preserveRecoveredThinking = messages.some((message) => message.role === "custom" && message.customType === THINKING_RECOVERY);
    return normalizeThinkingHistory(messages);
  }
  pi.on("context", (event) => ({ messages: normalizeContextMessages(event.messages) }));

  pi.on("before_provider_request", (event, ctx) => {
    let payload = event.payload;
    const settings = config.value;
    if (preserveRecoveredThinking && ctx.model?.api === "openai-completions" && Array.isArray(payload?.messages)) {
      // Keep historical reasoning visible to templates on every later request,
      // including when the budget feature has subsequently been disabled.
      payload = { ...payload, chat_template_kwargs: { ...payload.chat_template_kwargs, preserve_thinking: true } };
    }
    if (settings.features.schemaNormalization && Array.isArray(payload?.tools)) {
      payload = { ...payload, tools: payload.tools.map((tool) => tool.function?.parameters
        ? { ...tool, function: { ...tool.function, parameters: normalizeSchema(tool.function.parameters) } }
        : tool.input_schema ? { ...tool, input_schema: normalizeSchema(tool.input_schema) } : tool) };
    }
    if (!settings.features.thinkingBudget) return payload === event.payload ? undefined : payload;
    const compatible = ctx.model?.api === "openai-completions" && Array.isArray(payload?.messages);
    if (!compatible) {
      if (!unsupportedNotified) {
        unsupportedNotified = true;
        pi.appendEntry("small-model-helper-thinking-unsupported", { api: ctx.model?.api });
        ctx.ui?.notify("Thinking budget requires an OpenAI chat-completions endpoint with assistant prefill support", "warning");
      }
      restoreThinking();
      return payload;
    }
    if (pendingThinking?.phase === "queued") {
      try {
        const result = thinkingRecoveryRequest(payload, pendingThinking.trace);
        pendingThinking.phase = "requested";
        return result;
      } catch (error) {
        pi.appendEntry("small-model-helper-thinking-prefill-skipped", { reason: error.message });
        restoreThinking();
        // Pi reports hook exceptions but otherwise continues with the old payload.
        // Explicitly abort before throwing so no invalid fallback request is sent.
        ctx.abort();
        throw error;
      }
    }
    if (pi.getThinkingLevel() === "off") return payload;
    return capThinkingRequest(payload, settings.thinkingBudget.maxTokens);
  });

  pi.on("message_end", async (event, ctx) => {
    const message = event.message;
    if (findService(pi, "pi-interactive-tasks:service")?.isWaiting?.()) return;
    if (message?.role !== "assistant" || ["error", "aborted"].includes(message.stopReason)) return;
    const settings = config.value;
    const trace = truncatedThinking(message);
    // A length stop can exhaust the context window before the thinking budget.
    // Only reported output tokens qualify; totalTokens includes input/cache.
    const outputTokens = message.usage?.output;
    const exceededBudget = Number.isFinite(outputTokens) && outputTokens > settings.thinkingBudget.maxTokens;
    if (settings.features.thinkingBudget && trace && ctx.model?.api === "openai-completions" &&
        exceededBudget && !pendingThinking && thinkingRetries < settings.thinkingBudget.maxRetries && !ctx.hasPendingMessages()) {
      thinkingRetries++;
      pendingThinking = { trace, phase: "queued", previousLevel: pi.getThinkingLevel() };
      pi.setThinkingLevel("off");
      pi.appendEntry("small-model-helper-thinking-retry", {
        retry: thinkingRetries, maxTokens: settings.thinkingBudget.maxTokens, outputTokens,
        trace, stopReason: message.stopReason,
      });
      pi.sendMessage({ customType: THINKING_RECOVERY, content: [], display: false,
        details: { version: 1, sourceTimestamp: message.timestamp },
      }, { triggerTurn: true, deliverAs: "followUp" });
      return;
    }
    // Pi intentionally rejects incomplete native calls on length; preserve that behavior.
    if (message.stopReason === "length") return;
    const blocks = Array.isArray(message.content) ? message.content : [];
    const nativeCalls = blocks.filter((part) => part.type === "toolCall");
    if (settings.features.argumentRepair && nativeCalls.length) {
      let changed = false;
      const content = await Promise.all(blocks.map(async (part) => {
        if (part.type !== "toolCall") return part;
        try {
          const fixed = await validateCall(pi, part, true);
          changed = true;
          return fixed;
        } catch (error) {
          pi.appendEntry("small-model-helper-argument-invalid", { tool: part.name, error: error.message });
          return part; // Pi returns its native validation error and never executes invalid args.
        }
      }));
      if (changed) return { message: { ...message, content } };
      return;
    }
    if (!settings.features.textToolRecovery || nativeCalls.length || recoveries >= settings.recovery.maxRecoveries) return;
    const text = assistantText(message);
    if (!text.trimStart().startsWith("<tool_call>")) return;
    try {
      const calls = parseTextToolCalls(text, settings.features.argumentRepair);
      if (!calls.length) return;
      const validated = await Promise.all(calls.map((call) => validateCall(pi, call, settings.features.argumentRepair)));
      recoveries++;
      pi.appendEntry("small-model-helper-text-tool-recovery", { originalText: text, tools: calls.map((call) => call.name), recovery: recoveries });
      return { message: { ...message, stopReason: "toolUse", content: [
        ...blocks.filter((part) => part.type !== "text"),
        ...validated.map((call) => ({ ...call, type: "toolCall", id: `recovered_${randomUUID().replaceAll("-", "")}` })),
      ] } };
    } catch (error) {
      recoveries++;
      pi.appendEntry("small-model-helper-text-tool-invalid", { error: error.message, recovery: recoveries });
      if (!ctx.hasPendingMessages()) pi.sendUserMessage(
        `The text tool call was not executed: ${error.message}. Retry using a native tool call with arguments matching its JSON Schema.`,
        { deliverAs: "followUp" },
      );
    }
  });

  pi.on("tool_result", (event) => {
    if (!config.value.features.errorFormatting || !event.isError) return;
    const original = event.content ?? [];
    const text = original.filter((part) => part.type === "text").map((part) => part.text).join("\n");
    return { content: [{ type: "text", text: JSON.stringify({
      error: { type: /validat|schema|argument/i.test(text) ? "tool_argument_validation" : "tool_execution",
        tool: event.toolName, message: text, retry: "Correct the arguments or underlying failure before retrying." },
    }) }, ...original.filter((part) => part.type !== "text")], isError: true,
      details: { ...event.details, smallModelHelper: { originalContent: original } } };
  });
  pi.on("turn_end", () => { if (pendingThinking?.phase === "requested") restoreThinking(); });
  pi.on("agent_settled", () => { if (pendingThinking?.phase === "requested") restoreThinking(); });
  // Observe the request after this helper has applied its thinking/output cap.
  streamErrorCompaction = registerStreamErrorCompaction(pi, () => config.value, compaction);
  return service;
}
