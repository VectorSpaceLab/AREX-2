import assert from "node:assert/strict";
import test from "node:test";
import { existsSync, linkSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readlinkSync, rmSync,
  statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { copyWinnerWorkspace, winnerWorkspaceNotice } from "./tree-workspace.js";

function setup(t) {
  const root = mkdtempSync(join(tmpdir(), "pi-tree-workspace-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const parent = join(root, "app"), runRoot = join(parent, "audit", "run"), workspace = join(runRoot, "branch-2");
  mkdirSync(workspace, { recursive: true });
  const write = (path, contents, mode) => {
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, contents, { mode });
  };
  return { root, parent, runRoot, workspace, write };
}

test("winner workspace overlays nested artifacts without deleting parent files or replacing runtime state", async (t) => {
  const h = setup(t), parentSessionFile = join(h.parent, "sessions", "main.jsonl");
  h.write(join(h.parent, "parent-only.txt"), "keep");
  h.write(join(h.parent, "answer.cpp"), "parent source");
  h.write(join(h.workspace, "answer.cpp"), "branch source");
  h.write(join(h.workspace, "tools", "check.sh"), "#!/bin/sh\nexit 0\n", 0o755);
  h.write(join(h.workspace, "tests", "case.bin"), Buffer.from([0, 1, 254, 255]));
  h.write(join(h.workspace, ".notes"), "winner notes");
  h.write(join(h.parent, "statement.txt"), "unchanged problem", 0o444);
  h.write(join(h.workspace, "statement.txt"), "unchanged problem", 0o444);
  const statementInode = statSync(join(h.parent, "statement.txt")).ino;
  mkdirSync(join(h.workspace, "empty"));
  const submitScript = join(h.parent, "transport", "judge.sh");
  const protectedFiles = [".pi/settings.json", ".git/config", "node_modules/pkg/index.js",
    "answers/.pi-submit-snapshots/old.cpp", "sessions/main.jsonl", "pi-events.jsonl",
    "pi-stderr.log", "submissions.jsonl", "submit.sh", "transport/judge.sh", "audit/run/state.json"];
  for (const path of protectedFiles) {
    h.write(join(h.parent, path), "parent runtime");
    h.write(join(h.workspace, path), "branch runtime");
  }
  const copy = await copyWinnerWorkspace({ workspace: h.workspace }, h.parent,
    { runRoot: h.runRoot, parentSessionFile, submitScript });
  assert.deepEqual(copy.errors, []);
  assert.deepEqual(copy.skipped, []);
  assert.equal(copy.copiedFiles, 4);
  assert.equal(copy.unchangedFiles, 1);
  assert.equal(statSync(join(h.parent, "statement.txt")).ino, statementInode, "do not replace unchanged read-only inputs");
  assert.equal(readFileSync(join(h.parent, "answer.cpp"), "utf8"), "branch source");
  assert.equal(readFileSync(join(h.parent, "parent-only.txt"), "utf8"), "keep");
  assert.equal(readFileSync(join(h.parent, ".notes"), "utf8"), "winner notes");
  assert.deepEqual(readFileSync(join(h.parent, "tests", "case.bin")), Buffer.from([0, 1, 254, 255]));
  assert.equal(statSync(join(h.parent, "tools", "check.sh")).mode & 0o777, 0o755);
  assert.ok(statSync(join(h.parent, "empty")).isDirectory());
  for (const path of protectedFiles) assert.equal(readFileSync(join(h.parent, path), "utf8"), "parent runtime", path);
  assert.equal(readFileSync(join(h.workspace, "answer.cpp"), "utf8"), "branch source", "the audit workspace is retained");
  assert.match(winnerWorkspaceNotice(copy), /Inspect local files directly/);
  assert.ok(winnerWorkspaceNotice(copy).includes(h.parent));
  assert.ok(!winnerWorkspaceNotice(copy).includes(h.workspace), "the prompt directs the model to cwd, not back to branch logs");
});

test("internal links relocate to cwd, while external links and conflicting directories cannot escape the overlay", async (t) => {
  const h = setup(t);
  const external = join(h.root, "external");
  h.write(join(external, "keep.txt"), "outside");
  h.write(join(h.workspace, "data", "input.txt"), "input");
  symlinkSync(join(h.workspace, "data", "input.txt"), join(h.workspace, "absolute-link"));
  symlinkSync("data/input.txt", join(h.workspace, "relative-link"));
  symlinkSync(external, join(h.workspace, "external-link"));
  symlinkSync(external, join(h.parent, "unsafe-directory"));
  h.write(join(h.workspace, "unsafe-directory", "keep.txt"), "must not escape");
  symlinkSync(join(external, "keep.txt"), join(h.parent, "file-alias"));
  h.write(join(h.workspace, "file-alias"), "safe replacement");
  linkSync(join(external, "keep.txt"), join(h.parent, "hardlink-alias"));
  h.write(join(h.workspace, "hardlink-alias"), "safe hardlink replacement");
  h.write(join(h.parent, "directory-conflict", "keep.txt"), "keep directory");
  h.write(join(h.workspace, "directory-conflict"), "must not delete directory");
  h.write(join(h.workspace, ".pi", "settings.json"), "branch config");
  symlinkSync(".pi/settings.json", join(h.workspace, "config-alias"));
  const copy = await copyWinnerWorkspace({ workspace: h.workspace }, h.parent, { runRoot: h.runRoot });
  assert.deepEqual(copy.errors, []);
  assert.equal(copy.copiedSymlinks, 2);
  for (const name of ["absolute-link", "relative-link"]) {
    assert.equal(readlinkSync(join(h.parent, name)), "data/input.txt");
    assert.equal(readFileSync(join(h.parent, name), "utf8"), "input");
  }
  assert.ok(!existsSync(join(h.parent, "external-link")));
  assert.ok(!existsSync(join(h.parent, "config-alias")));
  assert.ok(lstatSync(join(h.parent, "unsafe-directory")).isSymbolicLink());
  assert.ok(lstatSync(join(h.parent, "file-alias")).isFile());
  assert.equal(readFileSync(join(h.parent, "file-alias"), "utf8"), "safe replacement");
  assert.equal(readFileSync(join(h.parent, "hardlink-alias"), "utf8"), "safe hardlink replacement");
  assert.equal(readFileSync(join(external, "keep.txt"), "utf8"), "outside");
  assert.equal(readFileSync(join(h.parent, "directory-conflict", "keep.txt"), "utf8"), "keep directory");
  assert.deepEqual(copy.skipped.map((entry) => entry.path).sort(),
    ["config-alias", "directory-conflict", "external-link", "unsafe-directory"]);
  assert.match(winnerWorkspaceNotice(copy), /partially copied/);
});

test("a missing workspace reports an incomplete copy and custom submit.sh remains an ordinary task file", async (t) => {
  const h = setup(t);
  const missing = await copyWinnerWorkspace({ workspace: join(h.root, "missing") }, h.parent);
  assert.equal(missing.errors.length, 1);
  assert.match(winnerWorkspaceNotice(missing), /partially copied/);
  h.write(join(h.workspace, "submit.sh"), "custom task script");
  // If no real submit transport was found, no branch wrapper was generated.
  const copy = await copyWinnerWorkspace({ workspace: h.workspace }, h.parent, { runRoot: h.runRoot });
  assert.deepEqual(copy.errors, []);
  assert.equal(readFileSync(join(h.parent, "submit.sh"), "utf8"), "custom task script");
  const invalid = await copyWinnerWorkspace({ workspace: h.parent }, h.parent);
  assert.match(invalid.errors[0].error, /must be distinct/);
});
