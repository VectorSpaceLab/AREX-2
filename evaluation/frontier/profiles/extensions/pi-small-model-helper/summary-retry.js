/** Validate only generated visible text, before SDK preambles/file lists are added. */
export function inspectSummary(response, minChars = 50) {
  const content = Array.isArray(response.content) ? response.content : [];
  const text = content.filter((part) => part.type === "text").map((part) => part.text ?? "").join("");
  const summary = text.replace(/<think\b[^>]*>[\s\S]*?(?:<\/think\s*>|$)/gi, "");
  const bodyChars = Array.from(summary.trim()).length;
  const toolCall = content.some((part) => part.type === "toolCall") || /<\/?tool_call\b[^>]*>/i.test(text);
  const reason = toolCall ? "attempted to call a tool"
    : response.stopReason === "length" ? "returned an incomplete summary (length)"
      : !bodyChars ? "returned no summary"
        : bodyChars < minChars ? `returned a short summary (${bodyChars} < ${minChars} characters)` : undefined;
  return { summary, bodyChars, reason };
}

/** Retry generation, never compaction/agent turns. The producer owns transport retries. */
export async function retrySummaryOutput(produce, { minChars = 50, maxRetries = 3, signal,
  label = "Summary", onInvalid } = {}) {
  if (!Number.isSafeInteger(minChars) || minChars < 1) throw new Error("summaryRetry.minChars must be a positive integer");
  if (!Number.isSafeInteger(maxRetries) || maxRetries < 0) throw new Error("summaryRetry.maxRetries must be a non-negative integer");
  for (let outputRetries = 0; ; outputRetries++) {
    signal?.throwIfAborted();
    const response = await produce();
    // Disposal can invalidate extension APIs before the provider returns its aborted result.
    signal?.throwIfAborted();
    if (["aborted", "error"].includes(response.stopReason)) {
      throw new Error(response.errorMessage || `${label} ${response.stopReason}`);
    }
    const inspected = inspectSummary(response, minChars);
    if (!inspected.reason) return { response, summary: inspected.summary, outputRetries };
    const willRetry = outputRetries < maxRetries;
    await onInvalid?.({ attempt: outputRetries + 1, maxRetries, minChars,
      bodyChars: inspected.bodyChars, reason: inspected.reason, stopReason: response.stopReason,
      content: response.content, usage: response.usage, willRetry });
    if (!willRetry) throw new Error(`${label} ${inspected.reason}; exhausted ${maxRetries} summary retries`);
  }
}
