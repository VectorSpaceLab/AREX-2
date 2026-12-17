import { chmod, copyFile, lstat, mkdir, readFile, readlink, readdir, realpath, rename, symlink, unlink } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { dirname, join, relative, resolve, sep } from "node:path";

const RUNTIME_NAMES = new Set([".git", "node_modules", ".pi", ".pi-submit-snapshots",
  "pi-events.jsonl", "pi-stderr.log", "submissions.jsonl"]);
const inside = (path, root) => path === root || path.startsWith(root + sep);

/** Overlay task artifacts, never delete parent-only files or follow destination links. */
export async function copyWinnerWorkspace(winner, parentRoot, { runRoot, parentSessionFile, submitScript } = {}) {
  const result = { source: resolve(winner.workspace), destination: resolve(parentRoot),
    copiedFiles: 0, copiedSymlinks: 0, unchangedFiles: 0, excluded: [], skipped: [], errors: [] };
  try {
    const sourceRoot = await realpath(result.source), destinationRoot = await realpath(result.destination);
    if (inside(destinationRoot, sourceRoot)) throw new Error("Winner workspace must be distinct from and not contain the parent workspace");
    const sessionDirectory = parentSessionFile && dirname(resolve(parentSessionFile));
    const protectedPaths = [runRoot, submitScript, process.env.PI_CODING_AGENT_DIR,
      sessionDirectory === result.destination ? parentSessionFile : sessionDirectory]
      .filter((path) => path && inside(resolve(path), result.destination))
      .map((path) => resolve(destinationRoot, relative(result.destination, resolve(path))));
    const excluded = (path) => relative(destinationRoot, path).split(sep).some((name) => RUNTIME_NAMES.has(name))
      || (submitScript && path === join(destinationRoot, "submit.sh"))
      || protectedPaths.some((protectedPath) => inside(path, protectedPath));

    async function copyEntry(source, destination) {
      const path = relative(destinationRoot, destination);
      if (excluded(destination)) { result.excluded.push(path); return; }
      let temporary;
      try {
        const sourceStat = await lstat(source);
        let destinationStat;
        try { destinationStat = await lstat(destination); }
        catch (error) { if (error.code !== "ENOENT") throw error; }
        if (sourceStat.isDirectory()) {
          if (destinationStat && !destinationStat.isDirectory()) {
            result.skipped.push({ path, reason: "Destination is not a real directory (possibly a symlink)" });
            return;
          }
          if (!destinationStat) await mkdir(destination);
          // Walk individual entries: the branch can itself be under cwd/runRoot.
          // Copying the entire root with fs.cp would reject this nesting.
          for (const name of await readdir(source)) await copyEntry(join(source, name), join(destination, name));
          return;
        }
        if (destinationStat?.isDirectory()) {
          result.skipped.push({ path, reason: "Would replace an existing parent directory" });
          return;
        }
        if (!sourceStat.isFile() && !sourceStat.isSymbolicLink()) {
          result.skipped.push({ path, reason: "Not a regular file or internal symlink" });
          return;
        }
        if (sourceStat.isFile() && destinationStat?.isFile() && sourceStat.size === destinationStat.size
          && (sourceStat.mode & 0o777) === (destinationStat.mode & 0o777)) {
          const [sourceBytes, destinationBytes] = await Promise.all([readFile(source), readFile(destination)]);
          if (sourceBytes.equals(destinationBytes)) {
            // In Harbor, unchanged statements/configs may be read-only mounts.
            // They are already available in cwd and must not be replaced.
            result.unchangedFiles++;
            return;
          }
        }
        let link;
        if (sourceStat.isSymbolicLink()) {
          const target = resolve(dirname(source), await readlink(source));
          let resolvedTarget = target;
          try { resolvedTarget = await realpath(source); }
          catch (error) { if (error.code !== "ENOENT") throw error; }
          const relocated = resolve(destinationRoot, relative(sourceRoot, target));
          if (!inside(target, sourceRoot) || !inside(resolvedTarget, sourceRoot) || excluded(relocated)) {
            result.skipped.push({ path, reason: "Symlink points outside the winner task files" });
            return;
          }
          link = relative(dirname(destination), relocated) || ".";
        }
        // Atomic replacement also breaks existing hardlinks/symlinks, so copying
        // a file cannot overwrite an unrelated file through a parent alias.
        temporary = join(dirname(destination), `.pi-tree-workspace-${randomUUID()}.tmp`);
        if (link !== undefined) await symlink(link, temporary);
        else {
          await copyFile(source, temporary);
          await chmod(temporary, sourceStat.mode & 0o777);
        }
        await rename(temporary, destination);
        temporary = undefined;
        if (link !== undefined) result.copiedSymlinks++;
        else result.copiedFiles++;
      } catch (error) {
        result.errors.push({ path, error: error instanceof Error ? error.message : String(error) });
      } finally {
        if (temporary) await unlink(temporary).catch(() => {});
      }
    }
    for (const name of await readdir(sourceRoot)) await copyEntry(join(sourceRoot, name), join(destinationRoot, name));
  } catch (error) {
    result.errors.push({ path: ".", error: error instanceof Error ? error.message : String(error) });
  }
  return result;
}

export function winnerWorkspaceNotice(copy) {
  const incomplete = copy.errors.length || copy.skipped.length;
  return [
    `The winner's task workspace has been ${incomplete ? "partially " : ""}copied into the current working directory ${copy.destination} (${copy.copiedFiles} files, ${copy.copiedSymlinks} symlinks).`,
    "Copied source, helper scripts, tests, and data are available at the same relative paths here. Inspect local files directly; there is no need to trace logs or the old branch workspace to locate the winner's files.",
    "Parent-only files, Pi configuration, sessions, audit logs, and the real submit transport were preserved. Other working files reflect the branch's final state; only the separately restored solution is guaranteed to be the evaluated candidate.",
    ...(incomplete ? [`Some entries could not be restored: ${[...copy.errors, ...copy.skipped].slice(0, 5)
      .map((entry) => `${entry.path}: ${entry.error || entry.reason}`).join("; ")}.`] : []),
  ].join("\n\n");
}
