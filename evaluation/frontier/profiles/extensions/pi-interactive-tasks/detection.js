import { parseShellInvocations, resolveSubmittedCodePath } from "./parsers.js";

export function compileMatcher(spec, label = "regex") {
  if (spec === null || spec === undefined) throw new Error(`${label} is required; no built-in pattern is used`);
  const source = typeof spec === "string" ? spec : spec.source;
  const flags = typeof spec === "string" ? "m" : (spec.flags ?? "m");
  if (typeof source !== "string" || !source.trim().length || typeof flags !== "string") throw new Error(`${label} requires a non-empty source and string flags`);
  try { return new RegExp(source, flags); }
  catch (error) { throw new Error(`${label}: ${error.message}`); }
}
function matches(text, spec) {
  const regex = compileMatcher(spec);
  if (typeof text !== "string") return [];
  return [...text.matchAll(new RegExp(regex.source, regex.flags.includes("g") ? regex.flags : `${regex.flags}g`))];
}

export function detectInvocations(command, cwd, detection = {}) {
  const regex = compileMatcher(detection.invocationRegex, "detection.invocationRegex");
  if (detection.invocationMode === "shell") {
    return parseShellInvocations(command, cwd, (token) => {
      regex.lastIndex = 0;
      return regex.test(token);
    }, detection.defaultSolutionPath);
  }
  return matches(command, detection.invocationRegex).map((match) => {
    const argument = match.groups?.path ?? match.groups?.answer ?? match[1];
    return {
      scriptPath: match.groups?.script ?? "configured-submission",
      argument, solutionPath: argument === undefined ? undefined : resolveSubmittedCodePath(argument, cwd),
    };
  });
}

export function detectScores(output, detection = {}) {
  compileMatcher(detection.feedbackRegex, "detection.feedbackRegex");
  const records = detection.feedbackMode === "lines"
    ? (typeof output === "string" ? output.split(/\r?\n/).flatMap((line) => matches(line.trim(), detection.feedbackRegex)) : [])
    : matches(output, detection.feedbackRegex);
  const results = [];
  let currentUuid, currentResult;
  for (const match of records) {
    const groups = match.groups ?? {};
    if (groups.uuid !== undefined) {
      currentUuid = groups.uuid;
      currentResult = undefined;
    }
    const raw = groups.rawScore ?? groups.raw;
    const normalized = groups.score ?? (!match.groups && raw === undefined ? match[1] : undefined);
    if (raw !== undefined || normalized !== undefined) {
      const rawScore = raw === undefined ? Number(normalized) * 100 : Number(raw);
      const score = normalized === undefined ? rawScore / 100 : Number(normalized);
      const comparisonScore = Number.isFinite(rawScore) ? rawScore / 100 : score;
      if (!Number.isFinite(score) || !Number.isFinite(comparisonScore)) { currentResult = undefined; continue; }
      currentResult = { uuid: currentUuid, status: groups.status ?? "unknown", score, rawScore,
        comparisonScore,
        codeChars: groups.codeChars === undefined ? undefined : Number(groups.codeChars) };
      results.push(currentResult);
    }
    if (currentResult) {
      for (const key of ["detail", "metrics"]) if (groups[key] !== undefined) currentResult[key] = groups[key];
      if (groups.unboundedScore !== undefined) currentResult.unboundedScore = Number(groups.unboundedScore);
    }
  }
  return results;
}

export function detectAnswer(text, cwd, detection = {}) {
  // Artifact auto-handoff is optional for non-regex evaluators.
  if (detection.answerRegex === undefined) return undefined;
  const match = matches(text, detection.answerRegex).at(-1);
  const path = match?.groups?.path ?? match?.groups?.answer ?? match?.[1];
  return path === undefined ? undefined : resolveSubmittedCodePath(path, cwd);
}
