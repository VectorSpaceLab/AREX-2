import { createConfigStore, positiveInteger, validateFeatures } from "../pi-small-model-helper/config.js";
import { compileMatcher } from "./detection.js";

export const DEFAULTS = {
  features: { requireSubmit: true, thresholdContinuation: true, treeJoin: false, treeJoinFreeExplore: true, statusUI: false },
  treeJoin: { branches: 3, mergeAfterSeconds: 7200, mergeAfterSubmissions: 0, minExploreSeconds: 0, successScoreThreshold: 0.99, compactionExtraReserveTokens: 8192, workRoot: "", submitScript: "" },
  evaluation: { method: "regex", options: {} },
  detection: {},
  prompts: {},
  policy: {
    patience: 4, plateauScoreCeiling: 95, plateauMaxRewinds: 5, scoreEpsilon: 1e-3,
    lowScoreThreshold: 60, lowScoreMaxRestarts: 2, requireSubmitMaxContinuations: 10,
    branchSummaryMaxRetries: 3,
    snapshotDirectory: "",
  },
};
export const FEATURE_ROWS = [
  ["treeJoin", "Initial tree exploration", "Explore independent branches, merge at the time/submission limit, and compact the winner with discarded-branch lessons"],
  ["treeJoinFreeExplore", "Tree branch free exploration", "Allow repeated submissions and configured restarts until each branch finishes; off stops at its first scored submission"],
  ["requireSubmit", "Require submission", "Continue until a submission is observed or the existing cap is reached"],
  ["thresholdContinuation", "Threshold continuation", "Resume after threshold compaction using the existing policy"],
  ["statusUI", "Status UI", "Show startup notices and evaluation status"],
];

export function createInteractiveConfig(validateEvaluator = () => {}) {
  const mapping = {
    patience: "PLATEAU_PATIENCE", plateauScoreCeiling: "PLATEAU_SCORE_CEILING",
    plateauMaxRewinds: "PLATEAU_MAX_REWINDS", scoreEpsilon: "SCORE_EPSILON",
    lowScoreThreshold: "LOW_SCORE_THRESHOLD", lowScoreMaxRestarts: "LOW_SCORE_MAX_RESTARTS",
    requireSubmitMaxContinuations: "REQUIRE_SUBMIT_MAX_CONTINUATIONS",
    branchSummaryMaxRetries: "BRANCH_SUMMARY_MAX_RETRIES",
  };
  const policy = {};
  for (const [key, suffix] of Object.entries(mapping)) {
    const raw = process.env[`PI_SUBMIT_${suffix}`];
    if (raw === undefined) continue;
    const number = ["scoreEpsilon", "plateauScoreCeiling", "lowScoreThreshold"].includes(key) ? Number(raw) : Number.parseInt(raw, 10);
    if (Number.isFinite(number) && number >= 0 && (!["patience", "requireSubmitMaxContinuations"].includes(key) || number > 0)) policy[key] = number;
  }
  if (process.env.PI_SUBMIT_SNAPSHOT_DIR) policy.snapshotDirectory = process.env.PI_SUBMIT_SNAPSHOT_DIR;
  const treeJoin = {};
  for (const [key, name] of [["branches", "PI_TREE_BRANCHES"], ["mergeAfterSeconds", "PI_TREE_BRANCH_TIMEOUT_SECONDS"], ["mergeAfterSubmissions", "PI_TREE_JOIN_MERGE_AFTER_SUBMISSIONS"], ["minExploreSeconds", "PI_TREE_JOIN_MIN_EXPLORE_SECONDS"], ["compactionExtraReserveTokens", "PI_TREE_JOIN_COMPACTION_EXTRA_RESERVE_TOKENS"]]) {
    const value = Number(process.env[name]);
    if (process.env[name] !== undefined && Number.isSafeInteger(value) && value >= (["mergeAfterSubmissions", "minExploreSeconds", "compactionExtraReserveTokens"].includes(key) ? 0 : 1)) treeJoin[key] = value;
  }
  if (process.env.PI_TREE_JOIN_WORK_ROOT) treeJoin.workRoot = process.env.PI_TREE_JOIN_WORK_ROOT;
  if (process.env.PI_TREE_JOIN_SUCCESS_SCORE_THRESHOLD !== undefined)
    treeJoin.successScoreThreshold = Number(process.env.PI_TREE_JOIN_SUCCESS_SCORE_THRESHOLD);
  if (process.env.PI_TREE_JOIN_SUBMIT_SCRIPT) treeJoin.submitScript = process.env.PI_TREE_JOIN_SUBMIT_SCRIPT;
  return createConfigStore("interactive-tasks", DEFAULTS, (config) => {
    validateFeatures(config.features, DEFAULTS.features);
    positiveInteger(config.treeJoin?.branches, "treeJoin.branches");
    if (config.treeJoin.branches > 8) throw new Error("treeJoin.branches must be at most 8");
    positiveInteger(config.treeJoin.mergeAfterSeconds, "treeJoin.mergeAfterSeconds");
    if (config.treeJoin.mergeAfterSeconds > 86400) throw new Error("treeJoin.mergeAfterSeconds must be at most 86400");
    positiveInteger(config.treeJoin.mergeAfterSubmissions, "treeJoin.mergeAfterSubmissions", true);
    if (config.treeJoin.mergeAfterSubmissions > config.treeJoin.branches) throw new Error("treeJoin.mergeAfterSubmissions must not exceed treeJoin.branches (0 waits for all branches)");
    positiveInteger(config.treeJoin.minExploreSeconds, "treeJoin.minExploreSeconds", true);
    positiveInteger(config.treeJoin.compactionExtraReserveTokens, "treeJoin.compactionExtraReserveTokens", true);
    if (!Number.isFinite(config.treeJoin.successScoreThreshold) || config.treeJoin.successScoreThreshold < 0 || config.treeJoin.successScoreThreshold > 1)
      throw new Error("treeJoin.successScoreThreshold must be a number between 0 and 1");
    if (config.treeJoin.minExploreSeconds > config.treeJoin.mergeAfterSeconds) throw new Error("treeJoin.minExploreSeconds must not exceed treeJoin.mergeAfterSeconds");
    for (const key of ["workRoot", "submitScript"]) if (typeof config.treeJoin[key] !== "string") throw new Error(`treeJoin.${key} must be a string`);
    if (!/^[a-z][a-z0-9-]*$/.test(config.evaluation?.method ?? "")) throw new Error("evaluation.method must be an evaluator ID");
    validateEvaluator(config.evaluation.method);
    if (!config.evaluation.options || typeof config.evaluation.options !== "object" || Array.isArray(config.evaluation.options)) throw new Error("evaluation.options must be an object");
    if (!config.detection || typeof config.detection !== "object" || Array.isArray(config.detection)) throw new Error("detection must be an object");
    const regexMode = config.evaluation.method === "regex";
    for (const key of ["invocationRegex", "feedbackRegex", "answerRegex"]) {
      if (regexMode || config.detection[key] !== undefined) compileMatcher(config.detection[key], `detection.${key}`);
    }
    for (const [key, choices] of [["invocationMode", ["text", "shell"]], ["feedbackMode", ["text", "lines"]]]) {
      if (config.detection[key] !== undefined && !choices.includes(config.detection[key])) throw new Error(`detection.${key} must be ${choices.join(" or ")}`);
    }
    if (config.detection.invocationMode === "shell" &&
        (typeof config.detection.defaultSolutionPath !== "string" || !config.detection.defaultSolutionPath.trim())) {
      throw new Error("detection.defaultSolutionPath is required for shell invocation mode");
    }
    for (const key of ["patience", "requireSubmitMaxContinuations"]) positiveInteger(config.policy[key], `policy.${key}`);
    for (const key of ["plateauMaxRewinds", "lowScoreMaxRestarts", "branchSummaryMaxRetries"]) positiveInteger(config.policy[key], `policy.${key}`, true);
    for (const key of ["plateauScoreCeiling", "scoreEpsilon", "lowScoreThreshold"]) {
      if (!Number.isFinite(config.policy[key]) || config.policy[key] < 0) throw new Error(`policy.${key} must be non-negative`);
    }
    if (typeof config.policy.snapshotDirectory !== "string") throw new Error("policy.snapshotDirectory must be a string");
    if (!config.prompts || typeof config.prompts !== "object" || Array.isArray(config.prompts)) throw new Error("prompts must be an object");
    for (const key of ["continuation", "finalReminder"]) {
      if ((regexMode || config.prompts[key] !== undefined) &&
          (typeof config.prompts[key] !== "string" || !config.prompts[key].trim())) throw new Error(`prompts.${key} must be a non-empty string`);
    }
  }, { policy, treeJoin });
}
