import { createAssistantMessageEventStream, retryAssistantCall } from "@earendil-works/pi-ai";
import { compact, generateBranchSummary, SettingsManager } from "@earendil-works/pi-coding-agent";
import { findService } from "./continuation.js";
import { retrySummaryOutput } from "./summary-retry.js";
import { streamSimpleCompat } from "./summary-stream.js";

/** Await all generation inside Pi's existing operation, never start another compact(). */
export function registerSummaryRetry(pi, getConfig) {
  async function summarize(event, ctx, kind) {
    const config = getConfig();
    if (!config.features.summaryRetry) return;
    if (findService(pi, "pi-interactive-tasks:service")?.treeSucceeded) return { cancel: true };
    const signal = event.signal; // ctx.signal can already be aborted during overflow recovery.
    const audit = (suffix, data) => {
      if (!signal.aborted) pi.appendEntry(`small-model-helper-summary-${suffix}`, { kind, reason: event.reason, ...data });
    };
    try {
      signal.throwIfAborted();
      if (!ctx.model) throw new Error("Summary requires an active model");
      const settings = SettingsManager.create(ctx.cwd, undefined, { projectTrusted: ctx.isProjectTrusted?.() ?? true });
      const providerRetry = settings.getProviderRetrySettings();
      const auth = await ctx.modelRegistry.getApiKeyAndHeaders(ctx.model);
      if (!auth.ok) throw new Error(auth.error);
      signal.throwIfAborted();
      const model = auth.baseUrl ? { ...ctx.model, baseUrl: auth.baseUrl } : ctx.model;
      const streamFn = async (requestModel, context, options) => {
        // Keep the exact SDK prompt and request fixed across output retries.
        const idleTimeout = settings.getHttpIdleTimeoutMs();
        const requestOptions = { ...options,
          timeoutMs: options.timeoutMs ?? providerRetry.timeoutMs ?? (idleTimeout === 0 ? 2147483647 : idleTimeout),
          websocketConnectTimeoutMs: options.websocketConnectTimeoutMs ?? settings.getWebSocketConnectTimeoutMs(),
          maxRetries: options.maxRetries ?? providerRetry.maxRetries,
          maxRetryDelayMs: options.maxRetryDelayMs ?? providerRetry.maxRetryDelayMs,
        };
        const result = await retrySummaryOutput(() => retryAssistantCall(
          async () => (await streamSimpleCompat(ctx.modelRegistry, requestModel, context, requestOptions)).result(),
          settings.getRetrySettings(), signal,
          { onRetryScheduled: (attempt, maxRetries, delayMs, error) => audit("transport-retry", { attempt, maxRetries, delayMs, error }) },
        ), { ...config.summaryRetry, signal, label: kind,
          onInvalid: (data) => audit("invalid-output", data) });
        // Native compaction consumes only the final result; rejected output never
        // becomes an agent message or a tool execution. Strip textual thinking.
        const response = { ...result.response, content: [{ type: "text", text: result.summary }] };
        const stream = createAssistantMessageEventStream();
        stream.push({ type: "done", reason: response.stopReason, message: response });
        stream.end();
        return stream;
      };
      // Transport retries are inside the producer above, so an exhausted output
      // retry must not start another outer retry loop.
      const retry = { enabled: false };
      if (kind === "compaction") {
        const result = await compact(event.preparation, model, auth.apiKey, auth.headers,
          event.customInstructions, signal, pi.getThinkingLevel(), streamFn, auth.env, retry,
          undefined, ctx.sessionManager.getSessionId());
        signal.throwIfAborted();
        return { compaction: result };
      }
      const preparation = event.preparation;
      const result = await generateBranchSummary(preparation.entriesToSummarize, {
        model, apiKey: auth.apiKey, headers: auth.headers, env: auth.env, signal,
        customInstructions: preparation.customInstructions, replaceInstructions: preparation.replaceInstructions,
        reserveTokens: settings.getBranchSummarySettings().reserveTokens, streamFn, retry,
      });
      signal.throwIfAborted();
      if (result.aborted || result.error) throw new Error(result.error || "Branch summary aborted");
      return { summary: { summary: result.summary, usage: result.usage,
        details: { readFiles: result.readFiles ?? [], modifiedFiles: result.modifiedFiles ?? [] } } };
    } catch (error) {
      // Pi catches hook exceptions and would fall back to its default summarizer.
      // Explicit cancellation prevents an extra unvalidated request on failure.
      audit("failed", { error: error.message });
      if (!signal.aborted) ctx.ui?.notify(`${kind} failed: ${error.message}`, "warning");
      return { cancel: true };
    }
  }
  pi.on("session_before_compact", (event, ctx) => summarize(event, ctx, "compaction"));
  pi.on("session_before_tree", (event, ctx) => {
    if (event.preparation.userWantsSummary && event.preparation.entriesToSummarize.length) {
      return summarize(event, ctx, "branch-summary");
    }
  });
}
