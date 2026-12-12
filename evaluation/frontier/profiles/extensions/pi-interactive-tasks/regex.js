import { detectInvocations, detectScores } from "./detection.js";
import { contentText } from "./parsers.js";

/** Observes a submission command and its judge output; never submits itself. */
export const regexEvaluator = {
  id: "regex", label: "Submission command and regex feedback",
  matchToolCall(event, { config, ctx }) {
    return event.toolName === "bash" ? detectInvocations(event.input?.command, ctx.cwd, config.detection) : [];
  },
  parseToolResult(event, { config }) {
    return detectScores(contentText(event.details?.smallModelHelper?.originalContent ?? event.content), config.detection);
  },
  continuationPrompt(final, { config }) {
    return final ? config.prompts.finalReminder : config.prompts.continuation;
  },
};
