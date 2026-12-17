import { isAbsolute, resolve } from "node:path";

export const DEFAULT_SOLUTION_PATH = "/app/solution.cpp";

function pushShellToken(tokens, current) {
  if (current.value.length > 0) {
    tokens.push({ type: "word", value: current.value });
    current.value = "";
  }
}

/**
 * Small shell lexer for literal command invocations and their first argument.
 * It deliberately does not evaluate variables or substitutions.
 */
export function tokenizeShell(command) {
  if (typeof command !== "string") return [];

  const tokens = [];
  const current = { value: "" };
  let quote;
  let escaped = false;

  for (let index = 0; index < command.length; index += 1) {
    const character = command[index];

    if (escaped) {
      current.value += character;
      escaped = false;
      continue;
    }

    if (quote === "'") {
      if (character === "'") quote = undefined;
      else current.value += character;
      continue;
    }

    if (quote === '"') {
      if (character === '"') {
        quote = undefined;
      } else if (character === "\\") {
        const next = command[index + 1];
        if (next === '"' || next === "\\" || next === "$" || next === "`") {
          escaped = true;
        } else {
          current.value += character;
        }
      } else {
        current.value += character;
      }
      continue;
    }

    if (character === "\\") {
      escaped = true;
      continue;
    }
    if (character === "'" || character === '"') {
      quote = character;
      continue;
    }
    if (character === "\n" || character === "\r") {
      pushShellToken(tokens, current);
      if (tokens[tokens.length - 1]?.value !== ";") {
        tokens.push({ type: "operator", value: ";" });
      }
      continue;
    }
    if (/\s/.test(character)) {
      pushShellToken(tokens, current);
      continue;
    }
    if (";&|<>()".includes(character)) {
      pushShellToken(tokens, current);
      let operator = character;
      const next = command[index + 1];
      if (
        (character === "&" && next === "&") ||
        (character === "|" && next === "|") ||
        (character === ">" && next === ">") ||
        (character === "<" && next === "<")
      ) {
        operator += next;
        index += 1;
      }
      tokens.push({ type: "operator", value: operator });
      continue;
    }
    current.value += character;
  }

  if (escaped) current.value += "\\";
  pushShellToken(tokens, current);
  return tokens;
}

function stripAtPrefix(value) {
  return typeof value === "string" && value.startsWith("@")
    ? value.slice(1)
    : value;
}

function isLiteralPath(value) {
  return (
    typeof value === "string" &&
    value.length > 0 &&
    !/[\0\n\r$`*?{}[\]]/.test(value)
  );
}

export function resolveSubmittedCodePath(argument, cwd) {
  const literal = stripAtPrefix(argument);
  if (!isLiteralPath(literal)) return undefined;
  return isAbsolute(literal) ? resolve(literal) : resolve(cwd, literal);
}

const CONTROL_OPERATORS = new Set([";", "&&", "||", "|", "&", "(", ")"]);
const SHELL_RUNNERS = new Set(["bash", "sh", "dash", "zsh", "source", "."]);

function commandWordIndexes(tokens, tokenIndex) {
  let start = tokenIndex;
  while (start > 0) {
    const previous = tokens[start - 1];
    if (previous.type === "operator" && CONTROL_OPERATORS.has(previous.value)) break;
    start -= 1;
  }
  let end = tokenIndex + 1;
  while (end < tokens.length) {
    const next = tokens[end];
    if (next.type === "operator" && CONTROL_OPERATORS.has(next.value)) break;
    end += 1;
  }
  return tokens
    .slice(start, end)
    .map((token, offset) => ({ token, index: start + offset }))
    .filter(({ token }) => token.type === "word");
}

function basename(value) {
  return String(value).split("/").pop();
}

function skipOptions(words, position) {
  let next = position;
  while (next < words.length && words[next].token.value.startsWith("-")) {
    next += 1;
  }
  return next;
}

function executableWordPosition(words) {
  let position = 0;
  while (
    position < words.length &&
    /^[A-Za-z_][A-Za-z0-9_]*=/.test(words[position].token.value)
  ) {
    position += 1;
  }

  // Unwrap the command prefixes commonly emitted by agents.
  for (let depth = 0; depth < 8 && position < words.length; depth += 1) {
    const executable = basename(words[position].token.value);
    if (executable === "env") {
      position = skipOptions(words, position + 1);
      while (
        position < words.length &&
        /^[A-Za-z_][A-Za-z0-9_]*=/.test(words[position].token.value)
      ) {
        position += 1;
      }
      continue;
    }
    if (["sudo", "command", "exec", "nohup"].includes(executable)) {
      position = skipOptions(words, position + 1);
      continue;
    }
    if (executable === "timeout") {
      position = skipOptions(words, position + 1);
      if (position < words.length) position += 1; // duration
      continue;
    }
    if (executable === "nice") {
      position += 1;
      if (words[position]?.token.value === "-n") position += 2;
      else position = skipOptions(words, position);
      continue;
    }
    if (executable === "stdbuf") {
      position = skipOptions(words, position + 1);
      continue;
    }
    break;
  }
  return position;
}

function isExecutableToken(tokens, tokenIndex) {
  const words = commandWordIndexes(tokens, tokenIndex);
  const submitPosition = words.findIndex(({ index }) => index === tokenIndex);
  const executablePosition = executableWordPosition(words);
  if (submitPosition < 0 || executablePosition >= words.length) return false;
  if (submitPosition === executablePosition) return true;

  const executable = basename(words[executablePosition].token.value);
  if (!SHELL_RUNNERS.has(executable)) return false;
  let scriptPosition = executablePosition + 1;
  while (
    scriptPosition < words.length &&
    words[scriptPosition].token.value.startsWith("-")
  ) {
    scriptPosition += 1;
  }
  return submitPosition === scriptPosition;
}

/** Shell structure is generic; script matching and omitted paths come from configuration. */
export function parseShellInvocations(command, cwd, matchesScript, defaultSolutionPath) {
  const tokens = tokenizeShell(command);
  const invocations = [];
  let shellCwd = cwd;

  for (let index = 0; index < tokens.length; index += 1) {
    const token = tokens[index];
    if (token.type !== "word") continue;

    // Handle the common `cd dir && bash /app/submit.sh relative.cpp` form.
    if (token.value === "cd" && tokens[index + 1]?.type === "word") {
      const directory = stripAtPrefix(tokens[index + 1].value);
      const separator = tokens[index + 2];
      if (
        isLiteralPath(directory) &&
        separator?.type === "operator" &&
        (separator.value === "&&" || separator.value === ";")
      ) {
        shellCwd = isAbsolute(directory)
          ? resolve(directory)
          : resolve(shellCwd, directory);
      }
      continue;
    }

    if (
      !matchesScript(stripAtPrefix(token.value)) ||
      !isExecutableToken(tokens, index)
    ) {
      continue;
    }

    const next = tokens[index + 1];
    let argument = next?.type === "word" ? next.value : undefined;
    // `2>/dev/null` is a redirection, not a solution named "2".
    if (
      /^\d+$/.test(argument ?? "") &&
      tokens[index + 2]?.type === "operator" &&
      (tokens[index + 2].value.startsWith(">") ||
        tokens[index + 2].value.startsWith("<"))
    ) {
      argument = undefined;
    }
    invocations.push({
      scriptPath: stripAtPrefix(token.value),
      argument,
      solutionPath: resolveSubmittedCodePath(argument ?? defaultSolutionPath, shellCwd),
    });
  }

  return invocations;
}

export function contentText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((part) => part?.type === "text" && typeof part.text === "string")
    .map((part) => part.text)
    .join("\n");
}
