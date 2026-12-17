import { EventEmitter } from "node:events";

export function createHarness(cwd, SessionManager, flags = {}) {
  const handlers = new Map(), commands = new Map(), tools = new Map();
  const events = new EventEmitter();
  const sent = [], notices = [], compacted = [];
  let level = "medium", idle = false, active = ["bash", "read"];
  const sessionManager = SessionManager.inMemory(cwd);
  sessionManager.appendMessage({ role: "user", content: [{ type: "text", text: "Solve the original task" }], timestamp: Date.now() });
  tools.set("bash", { name: "bash", description: "Run bash", parameters: { type: "object", properties: { command: { type: "string" }, timeout: { type: "number", minimum: 1 } }, required: ["command"], additionalProperties: false } });
  tools.set("read", { name: "read", description: "Read", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } });
  const pi = {
    events: { emit: (name, data) => events.emit(name, data), on: (name, fn) => { events.on(name, fn); return () => events.off(name, fn); } },
    on: (name, fn) => { handlers.set(name, [...(handlers.get(name) ?? []), fn]); },
    registerFlag() {}, getFlag: (name) => flags[name],
    registerCommand: (name, command) => { if (commands.has(name)) throw new Error(`Duplicate command: ${name}`); commands.set(name, command); },
    registerTool: (tool) => { tools.set(tool.name, tool); active.push(tool.name); },
    getActiveTools: () => [...active], setActiveTools: (next) => { active = [...next]; }, getAllTools: () => [...tools.values()],
    getThinkingLevel: () => level, setThinkingLevel: (next) => { level = next; },
    appendEntry: (customType, data) => sessionManager.appendCustomEntry(customType, structuredClone(data)),
    sendUserMessage: (message, options) => sent.push({ message, options }),
    sendMessage: (message, options) => sent.push({ message, options }),
  };
  const ctx = {
    cwd, sessionManager, mode: "tui", hasUI: true,
    model: { api: "openai-completions", provider: "test", id: "test", maxTokens: 8192 },
    modelRegistry: { getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "local-test" }) },
    signal: new AbortController().signal,
    getSystemPrompt: () => "Original coding system prompt",
    isIdle: () => idle, hasPendingMessages: () => sent.length > 0,
    compact: (options) => compacted.push(options),
    abort() {},
    ui: { notify: (message, type) => notices.push({ message, type }), setStatus() {}, editor: async () => undefined },
  };
  async function emit(type, values = {}) {
    const event = { type, ...values };
    let result;
    for (const handler of handlers.get(type) ?? []) {
      const next = await handler(event, ctx);
      if (next === undefined) continue;
      result = next;
      if (type === "before_provider_request") event.payload = next;
      if (type === "context" && next.messages) event.messages = next.messages;
      if (type === "message_end" && next.message) event.message = next.message;
      if (type === "tool_result") Object.assign(event, next);
      if (type === "tool_call" && next.block) break;
    }
    return result;
  }
  return { pi, ctx, sent, notices, compacted, handlers, commands, tools, emit,
    setIdle: (value) => { idle = value; }, entries: (type) => sessionManager.getEntries().filter((entry) => entry.customType === type) };
}
