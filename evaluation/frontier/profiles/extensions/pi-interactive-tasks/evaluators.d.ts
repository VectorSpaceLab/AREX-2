import type { ExtensionAPI, ExtensionContext, ToolCallEvent, ToolResultEvent } from "@earendil-works/pi-coding-agent";

export interface EvaluationResult {
  /** Normalized score. Supply score or rawScore; the other is derived. */
  score?: number;
  /** Score out of 100, used by the existing score policy. */
  rawScore?: number;
  status?: string;
  detail?: string;
  metrics?: string;
  uuid?: string;
  codeChars?: number;
}

export interface Artifact {
  id: string;
  evaluatorId: string;
  solutionPath: string;
  argument: string;
  scriptPath: string;
  /** Frozen source at handoff; use this instead of rereading the file. */
  code: string;
  codeSha256: string;
  codeSnapshotPhase: string;
  createdAt: string;
}

export type EvaluationOutcome =
  | { status: "completed"; results: EvaluationResult[]; output?: string }
  | { status: "pending"; message: string };

export interface EvaluationContext {
  config: {
    evaluation: { method: string; options: Record<string, unknown> };
    detection: Record<string, unknown>;
    [key: string]: unknown;
  };
  /** submit/feedback receive a live context including ctx.signal. */
  ctx: ExtensionContext;
}

export interface SubmissionInvocation {
  solutionPath?: string;
  argument?: string;
  scriptPath?: string;
}

export interface ObservationContext {
  config: EvaluationContext["config"];
  /** Historical replay supplies cwd only. Live events supply the full context. */
  ctx: Pick<ExtensionContext, "cwd"> & Partial<ExtensionContext>;
}

/** Implement submit, or the pair matchToolCall/parseToolResult. */
export interface Evaluator {
  id: string;
  label: string;
  submit?(artifact: Artifact, context: EvaluationContext): Promise<EvaluationOutcome>;
  /** Required when submit returns pending. Must return a completed outcome. */
  feedback?(text: string, artifact: Artifact, context: EvaluationContext): Promise<EvaluationOutcome>;
  /** Also used to replay history; historical context only provides ctx.cwd. */
  matchToolCall?(event: Partial<ToolCallEvent>, context: ObservationContext): SubmissionInvocation[];
  parseToolResult?(event: Partial<ToolResultEvent>, context: ObservationContext): EvaluationResult[];
  guardToolCall?(event: ToolCallEvent, context: EvaluationContext): { block: boolean; reason: string; terminate?: boolean } | undefined;
  instructions?(context: EvaluationContext): string;
  /** Prompt generation does not require a live ctx. */
  continuationPrompt?(final: boolean, context: Pick<EvaluationContext, "config">): string | undefined;
}

export function registerEvaluator(pi: ExtensionAPI, evaluator: Evaluator): void;
export function evaluatorRegistry(pi: ExtensionAPI): Map<string, Evaluator>;
export function normalizeEvaluationResults(results: EvaluationResult[]): Array<EvaluationResult & { score: number; rawScore: number; comparisonScore: number }>;
