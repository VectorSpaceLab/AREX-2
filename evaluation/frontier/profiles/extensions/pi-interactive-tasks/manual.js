import { detectScores } from "./detection.js";
import { regexEvaluator } from "./regex.js";

/** Human submission is a peer evaluator, not a regex feature flag. */
export const manualEvaluator = {
  id: "manual", label: "Human submission and feedback",
  async submit(artifact) {
    return { status: "pending", message: `Artifact ready for human submission: ${artifact.solutionPath}\nSHA-256: ${artifact.codeSha256}\nSubmit it, then enter /submit-feedback <judge output>. Stop and wait for feedback.` };
  },
  async feedback(text, _artifact, { config }) {
    // Structured feedback needs no command/output regex at all.
    if (text.trimStart().startsWith("{") || text.trimStart().startsWith("[")) {
      const value = JSON.parse(text);
      return { status: "completed", results: Array.isArray(value) ? value : [value], output: text };
    }
    // Text feedback is available only with an explicitly configured matcher.
    const results = detectScores(text, config.detection);
    if (!results.length) throw new Error("Feedback does not match detection.feedbackRegex; provide JSON with score/rawScore or matching judge output");
    return { status: "completed", results, output: text };
  },
  instructions() {
    return "Manual submission mode: finish the source file, call submit_artifact with its path, then stop and wait for human judge feedback. Do not run automatic submission commands.";
  },
  guardToolCall(event, context) {
    if (context.config.detection.invocationRegex === undefined) return;
    if (regexEvaluator.matchToolCall(event, context).length) return {
      block: true, reason: "Use submit_artifact for the manual evaluator instead of an automatic submission command.",
    };
  },
  continuationPrompt(final) {
    return final
      ? "This is the final automatic reminder. Finish the source file, call submit_artifact with its path, then stop and wait for the human to submit it and provide judge feedback."
      : "Continue the original task with tools. Finish the source file and call submit_artifact with its path. A human will submit it and provide judge feedback; stop and wait after handing off the artifact.";
  },
};
