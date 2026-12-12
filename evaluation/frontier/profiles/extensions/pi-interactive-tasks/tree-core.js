// Pure tree selection, workspace and summary helpers. Evaluation lives in interactive-tasks.
export { contentText } from "./parsers.js";

/** Display only: never round the score used for winner selection or early exit. */
export function formatTreeScore(value) {
  return Number.isFinite(value) ? `${value.toPrecision(4)}/100` : "unscored";
}

export function formatBranchLesson(branch, summary, maxChars = LOSER_SUMMARY_CHARS_PER_BRANCH) {
  // The model supplies the prose, but branch identity and score come from the
  // persisted evaluation, not from the model's formatting or recollection.
  const body = String(summary ?? "").trim()
    .replace(/^(?:[-*•]|\d+[.)])\s+/, "")
    .replace(/^(?:\*\*)?(?:Branch\s+|B)\d+(?:\*\*)?\s*(?:\([^\n)]*\))?\s*:(?:\*\*)?\s*/i, "");
  return compactOneLine(`- B${branch.index} (raw score ${formatTreeScore(branch.submission?.rawScore)}): ${body}`, maxChars);
}

export function chooseWinningBranch(branches) {
  if (!Array.isArray(branches) || branches.length === 0) return undefined;
  return branches.reduce((best, candidate) => {
    const bestScore = Number.isFinite(best?.submission?.rawScore)
      ? best.submission.rawScore
      : Number.NEGATIVE_INFINITY;
    const candidateScore = Number.isFinite(candidate?.submission?.rawScore)
      ? candidate.submission.rawScore
      : Number.NEGATIVE_INFINITY;
    if (candidateScore > bestScore) return candidate;
    if (candidateScore < bestScore) return best;

    // A branch that actually reached submit wins an unscored tie. Otherwise
    // preserve declaration order for deterministic joins.
    if (candidate.reachedBarrier && !best.reachedBarrier) return candidate;
    return best;
  });
}

function withoutTrailingSeparator(value) {
  if (value === "/") return value;
  return value.replace(/[\\/]+$/, "");
}

export function remapAbsolutePath(value, parentRoot, branchRoot) {
  if (typeof value !== "string") return value;
  const parent = withoutTrailingSeparator(parentRoot);
  const branch = withoutTrailingSeparator(branchRoot);
  if (!parent || parent === "/") return value;
  if (branch.startsWith(`${parent}/`) && (value === branch || value.startsWith(`${branch}/`))) return value;
  if (value === parent) return branch;
  if (value.startsWith(`${parent}/`)) return `${branch}${value.slice(parent.length)}`;
  return value;
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function rewriteCommandRoot(command, parentRoot, branchRoot) {
  if (typeof command !== "string") return command;
  const parent = withoutTrailingSeparator(parentRoot);
  const branch = withoutTrailingSeparator(branchRoot);
  if (!parent || parent === "/") return command;

  // Replace only complete path prefixes. In particular, /app must not rewrite
  // an unrelated token such as /application.
  const boundary = `(?=\\/|[\\s'\";&|()<>=]|$)`;
  const prefixes = [parent, branch].sort((a, b) => b.length - a.length).map(escapeRegExp).join("|");
  const paths = new RegExp(`(?:${prefixes})${boundary}`, "g");
  return command.replace(paths, (path) => path === parent ? branch : path);
}

export function replaceStringsDeep(value, from, to) {
  if (typeof value === "string") return value.split(from).join(to);
  if (Array.isArray(value)) {
    return value.map((item) => replaceStringsDeep(item, from, to));
  }
  if (!value || typeof value !== "object") return value;

  return Object.fromEntries(
    Object.entries(value).map(([key, item]) => [
      key,
      replaceStringsDeep(item, from, to),
    ]),
  );
}

function compactOneLine(value, limit) {
  const compact = String(value ?? "")
    .replace(/\s+/g, " ")
    .trim();
  if (compact.length <= limit) return compact;
  return `${compact.slice(0, Math.max(0, limit - 1))}…`;
}

export const LOSER_SUMMARY_CHARS_PER_BRANCH = 1200;
export const LOSER_SUMMARY_TOTAL_CHARS = 9600;

export function deterministicLoserSummary(losers, perBranchLimit = LOSER_SUMMARY_CHARS_PER_BRANCH) {
  if (!Array.isArray(losers) || losers.length === 0) return "- No discarded branches.";
  return losers
    .map((branch) => {
      const raw = formatTreeScore(branch?.submission?.rawScore);
      const evidence =
        branch?.submission?.detail ||
        branch?.failure ||
        branch?.error ||
        branch?.stderr ||
        "No reliable judge diagnosis was returned.";
      const interpretation = raw === "unscored" ? "No graded evidence of correctness." : "Use this judge evidence when revisiting the attempt.";
      return formatBranchLesson(branch, `${interpretation} ${evidence}`, perBranchLimit);
    })
    .join("\n");
}

export function clampSummary(summary, maxChars = 1200) {
  const compact = String(summary ?? "")
    .replace(/^```[^\n]*\n?|```$/gm, "")
    .trim();
  if (compact.length <= maxChars) return compact;
  return `${compact.slice(0, Math.max(0, maxChars - 1)).trimEnd()}…`;
}

export function normalizeBulletSummary(
  summary,
  expectedCount,
  perBulletLimit = LOSER_SUMMARY_CHARS_PER_BRANCH,
  totalLimit = LOSER_SUMMARY_TOTAL_CHARS,
) {
  if (typeof summary !== "string" || expectedCount <= 0) return undefined;
  const bullets = [];
  for (const rawLine of summary
    .replace(/^```[^\n]*\n?|```$/gm, "")
    .split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const match = line.match(/^(?:[-*•]|\d+[.)])\s+(.+)$/);
    if (match) {
      bullets.push(match[1]);
    } else if (bullets.length > 0) {
      bullets[bullets.length - 1] += ` ${line}`;
    }
  }
  if (bullets.length !== expectedCount) return undefined;
  const normalized = bullets
    .map((bullet) => `- ${compactOneLine(bullet, perBulletLimit - 2)}`)
    .join("\n");
  return clampSummary(normalized, totalLimit);
}

/** Free exploration counts finished scored branches; scores can still end the run early. */
export function createJoinBarrier({ branchCount, mergeAfterSubmissions, minExploreSeconds = 0,
  successScoreThreshold = 0.99, freeExplore = false, onJoin }) {
  const submitted = new Set();
  const threshold = mergeAfterSubmissions || branchCount;
  let minimumElapsed = minExploreSeconds === 0;
  let reason;
  let successfulBranch;
  function join(nextReason) {
    if (reason) return;
    reason = nextReason;
    onJoin(reason);
  }
  function checkThreshold() {
    // In free exploration only finished branches enter this set.
    if (submitted.size >= threshold && (minimumElapsed || submitted.size === branchCount)) join("submission-threshold");
  }
  return {
    get reason() { return reason; },
    get submittedCount() { return submitted.size; },
    get successfulBranch() { return successfulBranch; },
    observe(branch) {
      if (reason || !Number.isFinite(branch.submission?.comparisonScore)) return;
      if (branch.submission.comparisonScore > successScoreThreshold) {
        successfulBranch = branch;
        join("success-threshold");
        return;
      }
      if (!freeExplore) submitted.add(branch.index);
      checkThreshold();
    },
    complete(branch) {
      if (reason || !Number.isFinite(branch.submission?.comparisonScore)) return;
      submitted.add(branch.index);
      checkThreshold();
    },
    allowThresholdMerge() { minimumElapsed = true; checkThreshold(); },
    expire() { join("deadline"); },
    abort() { join("aborted"); },
  };
}
