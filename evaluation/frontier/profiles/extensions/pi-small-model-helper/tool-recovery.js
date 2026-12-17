/** Repair syntax only: never eval, invent required fields, or edit string contents. */
export function repairJson(value) {
  if (typeof value !== "string") return value;
  let text = value.trim().replace(/^```(?:json)?\s*\n?([\s\S]*?)\n?```$/i, "$1").trim();
  try {
    const parsed = JSON.parse(text);
    return typeof parsed === "string" && /^[\s]*[\[{]/.test(parsed) ? JSON.parse(parsed) : parsed;
  } catch { /* Try trailing commas outside quoted strings. */ }
  let output = "", quoted = false, escaped = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      output += char;
      if (escaped) escaped = false;
      else if (char === "\\") escaped = true;
      else if (char === '"') quoted = false;
    } else {
      if (char === '"') quoted = true;
      if (char === "," && /^\s*[}\]]/.test(text.slice(i + 1))) continue;
      output += char;
    }
  }
  return JSON.parse(output);
}

export function normalizeSchema(schema) {
  if (!schema || typeof schema !== "object" || Array.isArray(schema)) return schema;
  const result = { ...schema };
  if (!result.type && result.properties) result.type = "object";
  for (const key of ["properties", "$defs", "definitions", "patternProperties", "dependentSchemas"]) {
    if (result[key]) result[key] = Object.fromEntries(Object.entries(result[key]).map(([name, child]) => [name, normalizeSchema(child)]));
  }
  for (const key of ["items", "additionalProperties", "contains", "not", "if", "then", "else", "unevaluatedProperties"]) {
    if (result[key]) result[key] = Array.isArray(result[key]) ? result[key].map(normalizeSchema) : normalizeSchema(result[key]);
  }
  for (const key of ["allOf", "anyOf", "oneOf", "prefixItems"]) {
    if (Array.isArray(result[key])) result[key] = result[key].map(normalizeSchema);
  }
  return result;
}

export function assistantText(message) {
  return typeof message?.content === "string" ? message.content
    : (message?.content ?? []).filter((part) => part.type === "text").map((part) => part.text).join("\n");
}

/** Only an entire visible response consisting of complete calls may execute. */
export function parseTextToolCalls(text, repair = false) {
  const source = text.trim();
  const matches = [...source.matchAll(/<tool_call>([\s\S]*?)<\/tool_call>/g)];
  if (!matches.length || source.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, "").trim()) return [];
  const parse = repair ? repairJson : JSON.parse;
  return matches.map((match) => {
    const body = match[1].trim();
    if (body.startsWith("<function=")) {
      const fn = body.match(/^<function=([A-Za-z0-9_.-]+)>([\s\S]*?)<\/function>$/);
      if (!fn) throw new Error("Malformed function wrapper");
      const parameters = [...fn[2].matchAll(/<parameter=([A-Za-z0-9_.-]+)>([\s\S]*?)<\/parameter>/g)];
      if (fn[2].replace(/<parameter=[A-Za-z0-9_.-]+>[\s\S]*?<\/parameter>/g, "").trim()) throw new Error("Malformed parameter wrapper");
      const entries = parameters.map((part) => {
        const value = part[2].trim();
        let parsed;
        try { parsed = parse(value); } catch { parsed = value; }
        return [part[1], parsed];
      });
      if (new Set(entries.map(([key]) => key)).size !== entries.length) throw new Error("Duplicate parameter");
      return { name: fn[1], arguments: Object.fromEntries(entries) };
    }
    const parsed = parse(body);
    const fn = parsed?.function ?? parsed;
    if (typeof fn?.name !== "string") throw new Error("Missing tool name");
    const args = fn.arguments ?? fn.parameters;
    return { name: fn.name, arguments: typeof args === "string" ? parse(args) : args };
  });
}

export async function validateCall(pi, call, repair) {
  if (!pi.getActiveTools().includes(call.name)) throw new Error(`Tool ${call.name} is not active`);
  const tool = pi.getAllTools().find((item) => item.name === call.name);
  if (!tool) throw new Error(`Tool ${call.name} not found`);
  const args = repair ? repairJson(call.arguments) : call.arguments;
  if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error(`Arguments for ${call.name} must be an object`);
  // Reuse Pi's complete validator (including refs/unions), never a partial schema checker.
  const { validateToolArguments } = await import("@earendil-works/pi-ai");
  return { ...call, arguments: validateToolArguments(tool, { ...call, arguments: args }) };
}
