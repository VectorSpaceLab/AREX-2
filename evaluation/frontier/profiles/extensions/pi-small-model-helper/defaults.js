import { createConfigStore, positiveInteger, validateFeatures } from "./config.js";

export const DEFAULTS = {
  features: {
    compaction: true, streamErrorCompaction: true, summaryRetry: true, bashTimeout: true, thinkingBudget: false, textToolRecovery: false,
    argumentRepair: false, schemaNormalization: false, errorFormatting: false, statusUI: false,
  },
  compaction: { maxContinuations: 2, prompt: "" },
  streamErrorCompaction: { errorThreshold: 2, minToolResultTokens: 4096, contextThreshold: 0.9 },
  summaryRetry: { minChars: 50, maxRetries: 3 },
  bashTimeout: { defaultSeconds: 600, maxSeconds: 3600 },
  thinkingBudget: { maxTokens: 4096, maxRetries: 2 },
  recovery: { maxRecoveries: 2 },
};

export const FEATURE_ROWS = [
  ["compaction", "Compaction continuation", "Continue after threshold compaction"],
  ["streamErrorCompaction", "Stream error compaction", "Compact after repeated empty stream failures near the context window"],
  ["summaryRetry", "Summary output retry", "Retry tool-only, incomplete or too-short summaries inside the current operation"],
  ["bashTimeout", "Bash timeout", "Default timeout and maximum timeout for bash calls"],
  ["thinkingBudget", "Thinking budget", "Cap generation; preserve truncated reasoning and retry with thinking off"],
  ["textToolRecovery", "Text tool recovery", "Recover complete <tool_call> blocks through native tool execution"],
  ["argumentRepair", "Tool argument repair", "Repair JSON formatting and validate against the original tool schema"],
  ["schemaNormalization", "JSON Schema normalization", "Normalize object schemas without removing validation constraints"],
  ["errorFormatting", "Tool error formatting", "Return structured errors with the original diagnostics"],
  ["statusUI", "Status UI", "Show startup notices"],
];

export function createHelperConfig() {
  const env = {};
  const timeout = Number(process.env.PI_BASH_TIMEOUT_SECONDS);
  if (Number.isFinite(timeout) && timeout > 0) env.bashTimeout = { defaultSeconds: Math.min(timeout, 3600) };
  const count = process.env.PI_COMPACTION_MAX_CONTINUATIONS;
  if (/^\d+$/.test(count ?? "")) env.compaction = { maxContinuations: Number(count) };
  if (process.env.PI_THRESHOLD_CONTINUATION_PROMPT?.trim()) env.compaction = { ...env.compaction, prompt: process.env.PI_THRESHOLD_CONTINUATION_PROMPT.trim() };
  return createConfigStore("small-model-helper", DEFAULTS, (config) => {
    validateFeatures(config.features, DEFAULTS.features);
    positiveInteger(config.compaction.maxContinuations, "compaction.maxContinuations", true);
    positiveInteger(config.streamErrorCompaction.errorThreshold, "streamErrorCompaction.errorThreshold");
    positiveInteger(config.streamErrorCompaction.minToolResultTokens, "streamErrorCompaction.minToolResultTokens");
    const contextThreshold = config.streamErrorCompaction.contextThreshold;
    if (!Number.isFinite(contextThreshold) || contextThreshold <= 0 || contextThreshold > 1) {
      throw new Error("streamErrorCompaction.contextThreshold must be > 0 and <= 1");
    }
    positiveInteger(config.summaryRetry.minChars, "summaryRetry.minChars");
    positiveInteger(config.summaryRetry.maxRetries, "summaryRetry.maxRetries", true);
    if (typeof config.compaction.prompt !== "string") throw new Error("compaction.prompt must be a string");
    for (const key of ["defaultSeconds", "maxSeconds"]) {
      const value = config.bashTimeout[key];
      if (!Number.isFinite(value) || value <= 0 || value > 3600) throw new Error(`bashTimeout.${key} must be > 0 and <= 3600`);
    }
    positiveInteger(config.thinkingBudget.maxTokens, "thinkingBudget.maxTokens");
    positiveInteger(config.thinkingBudget.maxRetries, "thinkingBudget.maxRetries", true);
    positiveInteger(config.recovery.maxRecoveries, "recovery.maxRecoveries", true);
  }, env);
}
