import { findService, publishService } from "../pi-small-model-helper/continuation.js";

/**
 * @typedef {{score?: number, rawScore?: number, status?: string, detail?: string,
 *   metrics?: string, uuid?: string, codeChars?: number}} EvaluationResult
 * @typedef {{status: 'completed', results: EvaluationResult[], output?: string} |
 *   {status: 'pending', message: string}} EvaluationOutcome
 * @typedef {{config: object, ctx: object}} EvaluationContext
 * @typedef {{id: string, label: string,
 *   submit?: (artifact: object, context: EvaluationContext) => Promise<EvaluationOutcome>,
 *   feedback?: (text: string, artifact: object, context: EvaluationContext) => Promise<EvaluationOutcome>,
 *   matchToolCall?: (event: object, context: EvaluationContext) => object[],
 *   parseToolResult?: (event: object, context: EvaluationContext) => EvaluationResult[],
 *   guardToolCall?: (event: object, context: EvaluationContext) => object | undefined,
 *   instructions?: (context: EvaluationContext) => string,
 *   continuationPrompt?: (final: boolean, context: EvaluationContext) => string | undefined
 * }} Evaluator
 *
 * An evaluator either observes existing tool calls/results or accepts artifacts
 * through submit(). Completed results always enter the same scoring pipeline.
 * Pending artifacts are persisted by the controller and routed back to the
 * evaluator that created them. Implementations own judge calls and feedback
 * parsing; they never manipulate score policy, snapshots, or the session tree.
 */

const CHANNEL = "pi-interactive-tasks:evaluators";
export function evaluatorRegistry(pi) {
  let registry = findService(pi, CHANNEL);
  if (!registry) { registry = new Map(); publishService(pi, CHANNEL, registry); }
  return registry;
}

/** Register during extension initialization, in either loading order. */
export function registerEvaluator(pi, evaluator) {
  if (!/^[a-z][a-z0-9-]*$/.test(evaluator?.id ?? "") || typeof evaluator.label !== "string") throw new Error("Evaluator requires id and label");
  if (typeof evaluator.submit !== "function" &&
      !(typeof evaluator.matchToolCall === "function" && typeof evaluator.parseToolResult === "function")) {
    throw new Error("Evaluator requires submit() or matchToolCall() + parseToolResult()");
  }
  const registry = evaluatorRegistry(pi);
  if (registry.has(evaluator.id)) throw new Error(`Evaluator already registered: ${evaluator.id}`);
  registry.set(evaluator.id, Object.freeze({ ...evaluator }));
}

export function normalizeEvaluationResults(results) {
  if (!Array.isArray(results) || !results.length) throw new Error("Evaluation requires at least one scored result");
  return results.map((result) => {
    if (!result || typeof result !== "object") throw new Error("Invalid evaluation result");
    if (result.score !== undefined && !Number.isFinite(result.score)) throw new Error("Evaluation score must be finite");
    if (result.rawScore !== undefined && !Number.isFinite(result.rawScore)) throw new Error("Evaluation rawScore must be finite");
    const rawScore = result.rawScore ?? result.score * 100;
    const score = result.score ?? rawScore / 100;
    if (!Number.isFinite(score) || !Number.isFinite(rawScore)) throw new Error("Evaluation requires a numeric score or rawScore");
    return { ...result, status: result.status ?? "unknown", score, rawScore, comparisonScore: rawScore / 100 };
  });
}
