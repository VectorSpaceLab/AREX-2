import assert from "node:assert/strict";
import test from "node:test";

import {
  chooseWinningBranch,
  clampSummary,
  deterministicLoserSummary,
  normalizeBulletSummary,
  remapAbsolutePath,
  rewriteCommandRoot,
} from "./core.js";

test("selects highest raw score deterministically", () => {
  const branches = [
    { index: 1, reachedBarrier: true, submission: { rawScore: 20 } },
    { index: 2, reachedBarrier: true, submission: { rawScore: 91 } },
    { index: 3, reachedBarrier: true, submission: { rawScore: 60 } },
  ];
  assert.equal(chooseWinningBranch(branches).index, 2);
  assert.equal(
    chooseWinningBranch([
      { index: 1, reachedBarrier: false },
      { index: 2, reachedBarrier: true },
    ]).index,
    2,
  );
});

test("redirects only complete parent path prefixes", () => {
  assert.equal(
    rewriteCommandRoot(
      "cd /app && bash /app/submit.sh /app/solution.cpp; ls /application",
      "/app",
      "/tmp/tree/b1",
    ),
    "cd /tmp/tree/b1 && bash /tmp/tree/b1/submit.sh /tmp/tree/b1/solution.cpp; ls /application",
  );
  assert.equal(
    remapAbsolutePath("/app/solution.cpp", "/app", "/tmp/tree/b1"),
    "/tmp/tree/b1/solution.cpp",
  );
  assert.equal(
    remapAbsolutePath("relative.cpp", "/app", "/tmp/tree/b1"),
    "relative.cpp",
  );

});

test("fallback loser memory is concise and bounded", () => {
  const summary = deterministicLoserSummary(
    [
      {
        index: 1,
        submission: { rawScore: 15, detail: "x".repeat(1000) },
      },
      { index: 3, error: "process stopped" },
    ],
    100,
  );
  assert.equal(summary.split("\n").length, 2);
  assert.ok(summary.split("\n").every((line) => line.length <= 100));
  assert.equal(clampSummary("a".repeat(2000), 80).length, 80);
  assert.equal(
    normalizeBulletSummary(
      "Discarded branches:\n- B1: bad invariant; score 10; exclude it.\n  extra detail\n- B3: overflow; score 20; use int64.",
      2,
    ),
    "- B1: bad invariant; score 10; exclude it. extra detail\n- B3: overflow; score 20; use int64.",
  );
  assert.equal(normalizeBulletSummary("one paragraph", 2), undefined);
});

test("loser lessons keep conclusions past 180 characters and truncate only at 1200", () => {
  const lesson = "- B2: " + "Judge evidence and hypotheses. ".repeat(16) + "Unscored does not imply incorrect.";
  assert.ok(lesson.length > 180 && lesson.length < 1200);
  assert.equal(normalizeBulletSummary(lesson, 1), lesson);
  const long = normalizeBulletSummary("- B4: " + "x".repeat(2000), 1);
  assert.equal(long.length, 1200);
  assert.equal(long.at(-1), "…");
  assert.equal(normalizeBulletSummary("- B1: " + "x".repeat(1194), 1).length, 1200);
});
