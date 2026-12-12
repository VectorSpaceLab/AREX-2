import { truncatedThinking, thinkingIsOpen } from "./thinking.js";

export const THINKING_RECOVERY = "small-model-helper-thinking-recovery";

export function closeThinking(trace) {
  return trace + (thinkingIsOpen(trace) ? `${/\s$/.test(trace) ? "" : "\n"}</think>\n` : "");
}

function concatenateContent(first, second) {
  const content = first.map((part) => ({ ...part }));
  for (const part of second) {
    const last = content.at(-1);
    if (last?.type === "text" && part.type === "text") last.text += part.text;
    else content.push({ ...part });
  }
  return content;
}

/** Reconstruct from durable control records, even after reload, fork or feature disable.
 * Never mutate stored messages, and never turn control records into user content.
 */
export function normalizeThinkingHistory(messages) {
  const result = [];
  let continuation = false;
  for (const message of messages) {
    if (message.role === "custom" && message.customType === THINKING_RECOVERY) {
      const previous = result.at(-1);
      const trace = previous?.role === "assistant" && truncatedThinking(previous);
      continuation = Boolean(trace && message.details?.version === 1 &&
        message.details.sourceTimestamp === previous.timestamp);
      if (continuation) result[result.length - 1] = {
        ...previous, content: [{ type: "text", text: closeThinking(trace) }],
      };
      continue;
    }
    if (continuation && message.role === "assistant" && !["error", "aborted"].includes(message.stopReason)) {
      const previous = result.at(-1);
      result[result.length - 1] = {
        ...message, content: concatenateContent(previous.content, message.content),
      };
    } else result.push(message);
    continuation = false;
  }
  return result;
}

export function thinkingRecoveryRequest(payload, trace) {
  const last = payload?.messages?.at(-1);
  const text = typeof last?.content === "string" ? last.content
    : Array.isArray(last?.content) ? last.content.filter((part) => part.type === "text").map((part) => part.text).join("") : undefined;
  if (last?.role !== "assistant" || text !== closeThinking(trace)) {
    // Fail closed: never send a made-up user prompt or continue the wrong assistant.
    throw new Error("Thinking recovery context no longer ends with the saved assistant prefill");
  }
  return { ...payload, continue_final_message: true,
    chat_template_kwargs: { ...payload.chat_template_kwargs, enable_thinking: false, preserve_thinking: true } };
}
