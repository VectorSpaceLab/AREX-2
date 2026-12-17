import { prefillText, thinkingIsOpen, unfinishedThinking } from "./thinking.js";

/** Pi drops reasoning-only assistants during serialization. Change outbound context only. */
export function materializeThinkingContext(messages, { prompts, assistantContent }) {
  const last = messages.at(-1), previous = messages.at(-2);
  if (last?.role !== "user" || !prompts.includes(prefillText(last.content)) || previous?.role !== "assistant") return;
  if (prefillText(previous.content).trim()) return;
  const trace = unfinishedThinking(previous);
  if (!trace || (assistantContent !== undefined && assistantContent !== trace)) return;
  return [...messages.slice(0, -2), { ...previous, content: [{ type: "text", text: trace }] }, last];
}

/** Shared outbound-only assistant continuation. Never rewrites stored history. */
export function applyAssistantPrefill(payload, { prompts, suffix, assistantContent }) {
  if (!payload || typeof payload !== "object") return { reason: "provider payload is not an object" };
  const messages = Array.isArray(payload.messages) ? [...payload.messages] : [];
  const last = messages.at(-1);
  const content = last?.role === "user" ? last.content : undefined;
  const exactText = typeof content === "string" ? content
    : Array.isArray(content) && content.length === 1 && content[0]?.type === "text"
      ? content[0].text : undefined;
  if (!prompts.includes(exactText)) return { reason: "final outbound message is not the continuation prompt" };
  const previous = messages.at(-2);
  if (previous?.role !== "assistant") return { reason: "continuation prompt is not preceded by an assistant message" };
  const previousContent = assistantContent ?? previous.content;
  const closedThinking = thinkingIsOpen(previousContent);
  const assistantPrefill = `${closedThinking ? "</think>\n" : ""}${suffix}`;
  let continuedContent;
  if (typeof previousContent === "string") {
    const separator = previousContent && !/\s$/.test(previousContent) ? "\n" : "";
    continuedContent = `${previousContent}${separator}${assistantPrefill}`;
  } else if (Array.isArray(previousContent)) {
    const lastPart = previousContent.at(-1);
    const separator = typeof lastPart?.text === "string" && lastPart.text && !/\s$/.test(lastPart.text) ? "\n" : "";
    continuedContent = [...previousContent, { type: "text", text: `${separator}${assistantPrefill}` }];
  } else if (previousContent == null) continuedContent = assistantPrefill;
  else return { reason: "previous assistant content has an unsupported shape" };
  const assistant = { ...previous, content: continuedContent };
  if (assistantContent !== undefined) {
    // The saved reasoning is now explicitly represented by <think>...</think>.
    delete assistant.reasoning_content;
    delete assistant.reasoning;
  }
  messages.splice(-2, 2, assistant);
  return {
    storedUserMessage: exactText,
    assistantPrefill,
    closedThinking,
    payload: {
      ...payload, messages, continue_final_message: true,
      chat_template_kwargs: { ...(payload.chat_template_kwargs ?? {}), enable_thinking: false, preserve_thinking: true },
    },
  };
}

export const COMPACTION_PROMPT = "Context compaction has completed. Continue executing the original task autonomously from the compacted context. Inspect the current files and state, then keep using tools; do not merely summarize what remains.";

export function canContinueCompaction(event, ctx) {
  return event.reason === "threshold" && !event.willRetry && !ctx.isIdle() && !ctx.hasPendingMessages();
}

/** Synchronous event-bus service lookup also works across distinct extension APIs. */
export function findService(pi, channel) {
  const request = {};
  pi.events?.emit(channel, request);
  return request.service;
}

export function publishService(pi, channel, service) {
  pi.events?.on(channel, (request) => { request.service = service; });
}
