import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { detectInvocations, detectScores, detectAnswer } from "./detection.js";
import { createInteractiveConfig } from "./config.js";
import { submissionConfig } from "../test-support/submission-fixture.js";

const { detection } = submissionConfig;

test("configured shell matching retains wrappers, redirections, quoting, and cwd tracking", () => {
  for (const prefix of ["", "bash ", "bash -e ", "/bin/sh ", "source ", ". ", "env X=1 bash ",
    "sudo -n bash ", "command bash ", "exec bash ", "nohup bash ", "timeout 20 bash ", "nice -n 5 bash ", "stdbuf -oL bash "]) {
    assert.deepEqual(detectInvocations(`${prefix}submit.sh 'a b.cpp'`, "/work", detection), [
      { scriptPath: "submit.sh", argument: "a b.cpp", solutionPath: "/work/a b.cpp" },
    ], prefix);
  }
  for (const command of ['echo submit.sh', 'cat submit.sh', 'printf "bash submit.sh solution.cpp"',
    'bash /other/submit.sh solution.cpp', 'bash environment/not-submit.sh solution.cpp']) {
    assert.deepEqual(detectInvocations(command, "/work", detection), [], command);
  }
  assert.deepEqual(detectInvocations('cd /tmp && bash /app/submit.sh a\\ b.cpp; cd sub; bash ./submit.sh @c.cpp', "/work", detection), [
    { scriptPath: "/app/submit.sh", argument: "a b.cpp", solutionPath: "/tmp/a b.cpp" },
    { scriptPath: "./submit.sh", argument: "@c.cpp", solutionPath: "/tmp/sub/c.cpp" },
  ]);
  for (const script of ["submit.sh", "./submit.sh", "/app/submit.sh", "environment/submit.sh", "/tmp/environment/submit.sh"]) {
    assert.equal(detectInvocations(`bash ${script} 2>/dev/null`, "/work", detection)[0].solutionPath, "/app/solution.cpp");
  }
  for (const path of ["$SOURCE", "*.cpp", "`pwd`", "{a,b}.cpp"]) {
    assert.equal(detectInvocations(`bash submit.sh '${path}'`, "/work", detection)[0].solutionPath, undefined);
  }
});

test("configured line feedback retains UUID grouping, metadata, and raw-score comparison", () => {
  const output = [
    "  [submit] uuid=first  ", "compiler noise", "[submit] status=AC score=0.123 (raw=7.5e1 / 100) code_chars=17",
    "[submit] detail: initial", "stderr noise", "[submit] detail: replaced", "[submit] metrics: time=1 memory=2",
    "[submit] unbounded=+1.2e2", "[submit] status=WA score=.2 (raw=20 / 100)",
    "[submit] uuid=second", "[submit] detail: before score is ignored",
    "[submit] status=AC score=1 (raw=100 / 100)", "[submit] detail: complete",
  ].join("\r\n");
  assert.deepEqual(detectScores(output, detection), [
    { uuid: "first", status: "AC", score: .123, rawScore: 75, comparisonScore: .75, codeChars: 17,
      detail: "replaced", metrics: "time=1 memory=2", unboundedScore: 120 },
    { uuid: "first", status: "WA", score: .2, rawScore: 20, comparisonScore: .2, codeChars: undefined },
    { uuid: "second", status: "AC", score: 1, rawScore: 100, comparisonScore: 1, codeChars: undefined, detail: "complete" },
  ]);
  assert.deepEqual(detectScores("[submit] status=AC score=NaN (raw=99 / 100)", detection), []);
});

test("no hard-coded submission matcher or implicit solution path survives configured overrides", () => {
  const custom = { ...detection, invocationRegex: "^judge\\.sh$", defaultSolutionPath: "/work/main.py",
    feedbackRegex: "^result=(?<status>\\w+) points=(?<rawScore>\\d+)$" };
  assert.deepEqual(detectInvocations("bash submit.sh solution.cpp", "/app", custom), []);
  assert.equal(detectInvocations("bash judge.sh", "/app", custom)[0].solutionPath, "/work/main.py");
  assert.deepEqual(detectScores("[submit] status=AC score=1 (raw=100 / 100)", custom), []);
  assert.equal(detectScores("result=AC points=95", custom)[0].rawScore, 95);
  assert.equal(detectAnswer("Done\nArtifact: solution.cpp", "/work", detection), "/work/solution.cpp");
  assert.throws(() => detectInvocations("bash submit.sh", "/app"), /invocationRegex is required/);
  assert.throws(() => detectScores("[submit] status=AC score=1 (raw=100 / 100)"), /feedbackRegex is required/);
});

test("regex configuration requires every matcher and prompt, while manual JSON feedback is independent", () => {
  const cwd = mkdtempSync(join(tmpdir(), "pi-required-regex-"));
  const previous = process.env.PI_CODING_AGENT_DIR;
  try {
    process.env.PI_CODING_AGENT_DIR = join(cwd, "global");
    mkdirSync(join(cwd, ".pi"));
    const path = join(cwd, ".pi", "interactive-tasks.json");
    const load = (config) => {
      writeFileSync(path, JSON.stringify(config));
      return createInteractiveConfig().load(cwd);
    };
    for (const key of ["invocationRegex", "feedbackRegex", "answerRegex"]) {
      for (const value of [undefined, null, "", "   ", { source: "[" }]) {
        const config = structuredClone(submissionConfig);
        config.detection[key] = value;
        assert.throws(() => load(config), new RegExp(`detection.${key}`));
      }
    }
    for (const key of ["continuation", "finalReminder"]) {
      const config = structuredClone(submissionConfig);
      config.prompts[key] = "";
      assert.throws(() => load(config), new RegExp(`prompts.${key}`));
    }
    assert.equal(load(submissionConfig).policy.branchSummaryMaxRetries, 3);
    for (const value of [-1, 1.5, null, "3"]) {
      assert.throws(() => load({ ...submissionConfig, policy: { branchSummaryMaxRetries: value } }), /branchSummaryMaxRetries/);
    }
    assert.equal(load({ ...submissionConfig, policy: { branchSummaryMaxRetries: 0 } }).policy.branchSummaryMaxRetries, 0);
    writeFileSync(join(cwd, ".pi", "settings.json"), JSON.stringify({
      "interactive-tasks": { policy: { branchSummaryMaxRetries: 2 } },
    }));
    assert.equal(load(submissionConfig).policy.branchSummaryMaxRetries, 2);
    const store = createInteractiveConfig();
    store.load(cwd);
    store.save({ policy: { branchSummaryMaxRetries: 1 } });
    assert.equal(createInteractiveConfig().load(cwd).policy.branchSummaryMaxRetries, 1);
    const original = readFileSync(path, "utf8");
    assert.throws(() => store.save({ detection: { feedbackRegex: null } }), /feedbackRegex/);
    assert.equal(readFileSync(path, "utf8"), original);
    load({ evaluation: { method: "manual" } });
    store.load(cwd);
    assert.throws(() => store.save({ evaluation: { method: "regex" } }), /invocationRegex/);
    assert.equal(store.value.evaluation.method, "manual");
  } finally {
    if (previous === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = previous;
    rmSync(cwd, { recursive: true, force: true });
  }
});
