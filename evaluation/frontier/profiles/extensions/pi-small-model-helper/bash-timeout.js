import { findService, publishService } from "./continuation.js";

const CHANNEL = "pi-small-model-helper:bash-timeout";
export function normalizeBashTimeout(input, configured = 600, maximum = 3600) {
  const requested = input.timeout;
  input.timeout = typeof requested === "number" && Number.isFinite(requested) && requested > 0
    ? Math.min(requested, maximum) : Math.min(configured, maximum);
}

export function registerBashTimeout(pi, getConfig) {
  const existing = findService(pi, CHANNEL);
  if (existing) { existing.getConfig = getConfig; return existing; }
  const service = { getConfig };
  publishService(pi, CHANNEL, service);
  pi.on("tool_call", (event) => {
    const config = findService(pi, "pi-small-model-helper:service")?.config.value ?? service.getConfig();
    if (!config.features.bashTimeout || event.toolName !== "bash" || !event.input) return;
    normalizeBashTimeout(event.input, config.bashTimeout.defaultSeconds, config.bashTimeout.maxSeconds);
  });
  return service;
}
