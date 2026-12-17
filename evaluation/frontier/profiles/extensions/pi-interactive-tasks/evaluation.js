import { readFile } from "node:fs/promises";
import { createHash, randomUUID } from "node:crypto";
import { resolve } from "node:path";
import { evaluatorRegistry, registerEvaluator, normalizeEvaluationResults } from "./evaluators.js";
import { regexEvaluator } from "./regex.js";
import { manualEvaluator } from "./manual.js";
import { detectAnswer } from "./detection.js";
import { contentText } from "./parsers.js";

const PENDING = "harbor-submit-score-plateau-evaluation-pending";
const COMPLETE = "harbor-submit-score-plateau-evaluation-complete";

/** Owns evaluator selection, artifact handoff, waiting and result delivery. */
export function registerEvaluation(pi, config, acceptEvaluation) {
  const registry = evaluatorRegistry(pi);
  for (const evaluator of [regexEvaluator, manualEvaluator]) registerEvaluator(pi, evaluator);
  let pending, accepting = false;
  const observationOwners = new Map();
  const get = (id = config.value.evaluation.method) => {
    const evaluator = registry.get(id);
    if (!evaluator) throw new Error(`Unknown evaluator: ${id}. Register it before selecting evaluation.method.`);
    return evaluator;
  };
  const context = (ctx) => ({ config: config.value, ctx });
  function show(ctx) {
    ctx.ui?.setStatus?.("manual-submission", pending && config.value.features.statusUI ? `Awaiting ${pending.evaluatorId} feedback: ${pending.solutionPath}` : undefined);
  }
  function syncTools(ctx) {
    const evaluator = get();
    const active = pi.getActiveTools();
    const next = active.filter((name) => name !== "submit_artifact");
    if (evaluator.submit) next.push("submit_artifact");
    if (next.join("\0") !== active.join("\0")) pi.setActiveTools(next);
    show(ctx);
  }
  const restore = (_event, ctx) => {
    pending = undefined;
    observationOwners.clear();
    for (const entry of ctx.sessionManager.getBranch()) {
      if (entry.type !== "custom") continue;
      if (entry.customType === PENDING) pending = { ...entry.data };
      if (entry.customType === COMPLETE && entry.data?.id === pending?.id) pending = undefined;
    }
    show(ctx);
  };
  for (const event of ["session_start", "session_switch", "session_tree", "session_fork"]) pi.on(event, restore);

  async function record(artifact, outcome, ctx, flush) {
    if (outcome?.status !== "completed") throw new Error("Evaluator must return completed results or a pending handoff");
    if (outcome.output !== undefined && typeof outcome.output !== "string") throw new Error("Evaluation output must be a string");
    const results = normalizeEvaluationResults(outcome.results);
    const afterRecorded = await acceptEvaluation(artifact, results, outcome.output ?? JSON.stringify(results), ctx, flush);
    return afterRecorded;
  }
  async function submit(path, ctx, flush = false) {
    if (pending || accepting) throw new Error("An evaluation is already pending; use /submit-feedback before submitting another artifact");
    const evaluator = get();
    if (!evaluator.submit) throw new Error(`Evaluator ${evaluator.id} observes submission commands; it does not accept submit_artifact`);
    accepting = true;
    try {
      const solutionPath = resolve(ctx.cwd, path);
      const code = await readFile(solutionPath, "utf8");
      const artifact = { id: randomUUID(), evaluatorId: evaluator.id, solutionPath, argument: solutionPath,
        scriptPath: evaluator.id, code, codeSha256: createHash("sha256").update(code).digest("hex"),
        codeSnapshotPhase: `${evaluator.id}-handoff`, createdAt: new Date().toISOString() };
      const outcome = await evaluator.submit(structuredClone(artifact), context(ctx));
      ctx.signal?.throwIfAborted();
      if (outcome?.status === "pending") {
        if (typeof evaluator.feedback !== "function" || typeof outcome.message !== "string") throw new Error("Pending evaluators require feedback() and a handoff message");
        pending = artifact;
        pi.appendEntry(PENDING, artifact);
        show(ctx);
        return { message: outcome.message, artifact, awaitingFeedback: true };
      }
      const afterRecorded = await record(artifact, outcome, ctx, flush);
      if (flush) await afterRecorded?.();
      return { message: outcome.output ?? JSON.stringify(outcome.results), artifact, awaitingFeedback: false };
    } finally { accepting = false; }
  }
  pi.registerTool({
    name: "submit_artifact", label: "Submit artifact for evaluation",
    description: "Provide the finished source file to the configured evaluator. Inspect completed feedback, or stop and wait when the evaluator returns a pending handoff.",
    parameters: { type: "object", properties: { path: { type: "string", minLength: 1 } }, required: ["path"], additionalProperties: false },
    async execute(_id, args, _signal, _onUpdate, ctx) {
      const result = await submit(args.path, ctx);
      return { content: [{ type: "text", text: result.message }], details: {
        id: result.artifact.id, path: result.artifact.solutionPath, evaluator: result.artifact.evaluatorId, awaitingFeedback: result.awaitingFeedback,
      } };
    },
  });
  pi.registerCommand("submit-artifact", {
    description: "Submit a source path to the configured evaluator",
    handler: async (args, ctx) => {
      try {
        if (!args.trim()) throw new Error("Usage: /submit-artifact <path>");
        if (!ctx.isIdle()) throw new Error("Wait for the current turn before submitting an artifact");
        const result = await submit(args.trim(), ctx, true);
        ctx.ui.notify(result.message, "info");
      } catch (error) { ctx.ui.notify(error.message, "error"); }
    },
  });
  pi.registerCommand("submit-feedback", {
    description: "Deliver feedback to the evaluator owning the pending artifact and resume",
    handler: async (args, ctx) => {
      try {
        if (!pending) throw new Error("No artifact is awaiting feedback");
        if (accepting) throw new Error("Feedback is already being recorded");
        if (!ctx.isIdle()) throw new Error("Wait for the current turn before recording feedback");
        accepting = true;
        let output = args.trim();
        if (!output && (ctx.mode === "tui" || ctx.hasUI)) output = await ctx.ui.editor("Paste evaluator feedback", "");
        if (!output?.trim()) return;
        const evaluator = get(pending.evaluatorId);
        const outcome = await evaluator.feedback(output, structuredClone(pending), context(ctx));
        const afterRecorded = await record(pending, outcome, ctx, true);
        pi.appendEntry(COMPLETE, { id: pending.id, evaluatorId: pending.evaluatorId, output, receivedAt: new Date().toISOString() });
        pending = undefined;
        show(ctx);
        if (await afterRecorded?.()) return;
        pi.sendUserMessage(`The prepared artifact was evaluated by ${evaluator.id}. Judge feedback:\n${outcome.output ?? output}\nContinue the original task using this feedback.`, { deliverAs: "followUp" });
      } catch (error) { ctx.ui.notify(error.message, "error"); }
      finally { accepting = false; }
    },
  });
  pi.registerCommand("evaluation-method", {
    description: "Select an evaluation method, or list registered methods",
    handler: async (args, ctx) => {
      try {
        let id = args.trim();
        if (id === "list") { ctx.ui.notify([...registry.values()].map((item) => `${item.id}: ${item.label}`).join("\n"), "info"); return; }
        if (!ctx.isIdle() || pending || accepting) throw new Error("Finish the active evaluation before switching methods");
        if (!id) {
          if (ctx.hasUI === false || (ctx.mode && ctx.mode !== "tui")) throw new Error("Usage: /evaluation-method <id>");
          id = await ctx.ui.select("Evaluation method", [...registry.keys()]);
        }
        if (!id) return;
        get(id);
        config.save({ evaluation: { method: id } });
        syncTools(ctx);
        ctx.ui.notify(`Evaluation method: ${id}`, "info");
      } catch (error) { ctx.ui.notify(error.message, "error"); }
    },
  });
  pi.on("before_agent_start", (event, ctx) => {
    const evaluator = get(pending?.evaluatorId);
    const instructions = evaluator.instructions?.(context(ctx)) ?? (evaluator.submit ? `Submit the finished source using submit_artifact for ${evaluator.label}. Inspect the returned evaluation or wait if it is pending.` : "");
    if (!instructions && !pending) return;
    return { systemPrompt: `${event.systemPrompt}\n\n${instructions}${pending ? ` Feedback is pending for ${pending.solutionPath}; stop and wait.` : ""}` };
  });
  return {
    syncTools, isWaiting: () => Boolean(pending),
    matchToolCall(event, ctx) {
      const evaluator = get();
      const evaluationContext = context(ctx);
      const invocations = evaluator.matchToolCall?.(event, evaluationContext) ?? [];
      if (invocations.length && event.toolCallId) observationOwners.set(event.toolCallId, { evaluator, config: evaluationContext.config });
      return invocations;
    },
    parseToolResult(event, ctx) {
      const owner = observationOwners.get(event.toolCallId);
      observationOwners.delete(event.toolCallId);
      const evaluator = owner?.evaluator ?? get();
      const results = evaluator.parseToolResult?.(event, { config: owner?.config ?? config.value, ctx }) ?? [];
      return results.length ? normalizeEvaluationResults(results) : [];
    },
    guardToolCall(event, ctx) {
      if (pending) return { block: true, terminate: true, reason: "Waiting for evaluator feedback; use /submit-feedback before continuing." };
      return get().guardToolCall?.(event, context(ctx));
    },
    continuationPrompt(final) {
      const evaluator = get();
      return evaluator.continuationPrompt?.(final, context()) ?? (evaluator.submit
        ? `${final ? "This is the final automatic reminder. " : ""}Finish the source and call submit_artifact for ${evaluator.label}. Inspect completed feedback, or stop and wait if pending.`
        : `${final ? "This is the final automatic reminder. " : ""}Continue the original task and submit it using ${evaluator.label}. Inspect the evaluation feedback.`);
    },
    async captureAnswer(message, ctx) {
      if (!get().submit || pending || message?.stopReason !== "stop") return;
      const path = detectAnswer(contentText(message.content), ctx.cwd, config.value.detection);
      if (path) await submit(path, ctx, true);
    },
  };
}
