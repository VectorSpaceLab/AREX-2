import { readFileSync, mkdirSync, writeFileSync, renameSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, resolve } from "node:path";
import { randomUUID } from "node:crypto";

function object(value) { return value !== null && typeof value === "object" && !Array.isArray(value); }

export function mergeConfig(base, overlay) {
  const result = { ...base };
  for (const [key, value] of Object.entries(overlay)) {
    if (["__proto__", "constructor", "prototype"].includes(key)) throw new Error(`Invalid config key: ${key}`);
    result[key] = object(value) && object(base[key]) ? mergeConfig(base[key], value) : value;
  }
  return result;
}

function readConfig(path) {
  try {
    const value = JSON.parse(readFileSync(path, "utf8"));
    if (!object(value)) throw new Error("expected a JSON object");
    return value;
  } catch (error) {
    if (error.code === "ENOENT") return {};
    throw new Error(`${path}: ${error.message}`);
  }
}

/** Defaults < environment < global files < project files. Settings namespaces win within each scope. */
export function createConfigStore(name, defaults, validate = () => {}, envDefaults = {}) {
  let value = mergeConfig(defaults, envDefaults);
  let projectPath;
  let useSettings = false;
  const namespace = (settings, path) => {
    if (!Object.hasOwn(settings, name)) return {};
    if (!object(settings[name])) throw new Error(`${path}: ${name} must be a JSON object`);
    return settings[name];
  };
  return {
    get value() { return value; },
    get path() { return projectPath; },
    load(cwd) {
      const globalDir = process.env.PI_CODING_AGENT_DIR || resolve(homedir(), ".pi", "agent");
      const globalSettingsPath = resolve(globalDir, "settings.json");
      const projectSettingsPath = resolve(cwd, ".pi", "settings.json");
      const standalonePath = resolve(cwd, ".pi", `${name}.json`);
      const globalSettings = readConfig(globalSettingsPath);
      const projectSettings = readConfig(projectSettingsPath);
      const next = [envDefaults, readConfig(resolve(globalDir, `${name}.json`)),
        namespace(globalSettings, globalSettingsPath), readConfig(standalonePath),
        namespace(projectSettings, projectSettingsPath)].reduce(mergeConfig, defaults);
      validate(next);
      // Never rewrite a global (possibly mounted read-only) settings file.
      useSettings = Object.hasOwn(projectSettings, name) || (!existsSync(standalonePath) &&
        (existsSync(projectSettingsPath) || Object.hasOwn(globalSettings, name)));
      projectPath = useSettings ? projectSettingsPath : standalonePath;
      value = next;
      return value;
    },
    save(patch) {
      if (!projectPath) throw new Error("Configuration has not been loaded for a session");
      if (!object(patch)) throw new Error("Configuration patch must be a JSON object");
      const next = mergeConfig(value, patch);
      validate(next);
      // Preserve unrelated project keys and use an atomic replacement.
      const current = readConfig(projectPath);
      const disk = useSettings
        ? { ...current, [name]: mergeConfig(namespace(current, projectPath), patch) }
        : mergeConfig(current, patch);
      mkdirSync(dirname(projectPath), { recursive: true });
      const temporary = `${projectPath}.${randomUUID()}.tmp`;
      writeFileSync(temporary, `${JSON.stringify(disk, null, 2)}\n`, { flag: "wx", mode: 0o600 });
      renameSync(temporary, projectPath);
      value = next;
    },
  };
}

export function validateFeatures(features, defaults) {
  if (!object(features)) throw new Error("features must be an object");
  for (const key of Object.keys(defaults)) {
    if (typeof features[key] !== "boolean") throw new Error(`features.${key} must be boolean`);
  }
}

export function positiveInteger(value, label, allowZero = false) {
  if (!Number.isSafeInteger(value) || value < (allowZero ? 0 : 1)) throw new Error(`${label} must be ${allowZero ? "a non-negative" : "a positive"} integer`);
}
