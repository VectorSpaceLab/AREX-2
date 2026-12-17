export function prefillText(content) {
  return typeof content === "string" ? content : Array.isArray(content)
    ? content.filter((part) => part?.type === "text").map((part) => part.text ?? "").join("") : "";
}

/** Textual think tags describe the serialized state; reasoning fields alone do not. */
export function thinkingIsOpen(content) {
  const text = prefillText(content);
  let open = false;
  for (const match of text.matchAll(/<think>|<\/think>/g)) open = match[0] === "<think>";
  return open;
}

export function unfinishedThinking(message) {
  if (!message || ["error", "aborted"].includes(message.stopReason)) return undefined;
  if (message.content?.some?.((part) => part.type === "toolCall")) return undefined;
  const text = prefillText(message.content);
  if (thinkingIsOpen(message.content)) return text;
  // A completed structured reasoning block does not imply an open <think>.
  // Only a reasoning-only length truncation supplies evidence to materialize it.
  if (message.stopReason !== "length") return undefined;
  const thinking = (Array.isArray(message.content) ? message.content : [])
    .filter((part) => part.type === "thinking").map((part) => part.thinking ?? "").join("\n");
  if (thinking.trim() && !text.trim()) return `<think>\n${thinking}`;
  return undefined;
}

export function truncatedThinking(message) {
  return message?.stopReason === "length" ? unfinishedThinking(message) : undefined;
}

/** OpenAI-compatible local servers: a hard first-pass token cap, no tokenizer estimate. */
export function capThinkingRequest(payload, maxTokens) {
  const result = { ...payload };
  const key = Object.hasOwn(result, "max_completion_tokens") ? "max_completion_tokens" : "max_tokens";
  const current = result[key];
  result[key] = Number.isFinite(current) && current > 0 ? Math.min(current, maxTokens) : maxTokens;
  return result;
}
