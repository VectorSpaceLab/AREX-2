import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";

const launcher = fileURLToPath(new URL("../../../../../scripts/algorithmic/pi_concurrent.sh", import.meta.url));
const quote = (text) => `'${text.replaceAll("'", "'\\''")}'`;

function fixture(t, mode, credential, models) {
  const dir = mkdtempSync(join(tmpdir(), "pi-launcher-test-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  mkdirSync(join(dir, "skill"));
  writeFileSync(join(dir, "skill", "SKILL.md"), "Test fixture");
  writeFileSync(join(dir, "auth.json"), JSON.stringify({ "openai-codex": credential, other: { type: "api_key", key: "unrelated-secret" } }));
  writeFileSync(join(dir, "models.json"), JSON.stringify(models));
  writeFileSync(join(dir, "settings.json"), "{}");
  const config = join(dir, "run.conf");
  writeFileSync(config, [
    "PROBLEMS=(0)", "CONCURRENCY=1", 'MODEL="openai-codex/gpt-5.6-luna"',
    "AGENT_TIMEOUT=10", `PI_AUTH_MODE=${quote(mode)}`, "PI_PROVIDER_API_KEY_ENV=PI_TEST_API_KEY",
    `PI_AUTH_JSON_PATH=${quote(join(dir, "auth.json"))}`,
    `PI_MODELS_JSON_PATH=${quote(join(dir, "models.json"))}`,
    `PI_SETTINGS_JSON_PATH=${quote(join(dir, "settings.json"))}`,
    'PI_SYSTEM_PROMPT_PATH=""', `PI_EXTENSIONS_PATH=${quote(dir)}`,
    'PI_EXTENSIONS_DOCKER_PATH="/root/.pi/extensions"',
    'PI_LOCAL_PACKAGE_PATHS=()', 'PI_LOCAL_PACKAGES_DOCKER_DIR="/root/.pi/packages"',
    `SKILL_PATH=${quote(join(dir, "skill"))}`, "PI_DOCKER_CLEANUP_ON_SUCCESS=0",
  ].join("\n"));
  return { dir, run: () => spawnSync("bash", [launcher, "-c", config, "--dry-run"], { encoding: "utf8" }) };
}

test("OAuth launcher accepts built-in models, passes an auth path, and never exports secrets", (t) => {
  const { dir, run } = fixture(t, "oauth", { type: "oauth", access: "access-secret", refresh: "refresh-secret", expires: 9999999999999 }, { providers: {} });
  const original = readFileSync(join(dir, "auth.json"), "utf8");
  const result = run();
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /PI_AUTH_JSON_PATH=/);
  assert.doesNotMatch(result.stdout + result.stderr, /access-secret|refresh-secret|unrelated-secret|PI_TEST_API_KEY=/);
  assert.equal(readFileSync(join(dir, "auth.json"), "utf8"), original);
});

test("launcher checks configured extensions before starting Harbor", (t) => {
  const { dir, run } = fixture(t, "oauth", {
    type: "oauth", access: "test", refresh: "test", expires: 9999999999999,
  }, { providers: {} });
  writeFileSync(join(dir, "settings.json"), JSON.stringify({
    extensions: ["/root/.pi/extensions/block-benchmark-access.ts"],
  }));
  const missing = run();
  assert.notEqual(missing.status, 0);
  assert.match(missing.stderr, /Pi extension not found: .*block-benchmark-access\.ts/);
  writeFileSync(join(dir, "block-benchmark-access.ts"), "export default function () {}");
  assert.equal(run().status, 0);
});

test("API-key launcher keeps its environment-reference workflow", (t) => {
  const { run } = fixture(t, "api_key", { type: "api_key", key: "key-secret" }, {
    providers: { "openai-codex": { apiKey: "$PI_TEST_API_KEY", models: [{ id: "gpt-5.6-luna" }] } },
  });
  const result = run();
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /PI_TEST_API_KEY=/);
  assert.doesNotMatch(result.stdout + result.stderr, /key-secret|unrelated-secret/);
});

test("OAuth launcher rejects wrong credentials and API-key model overrides", (t) => {
  for (const [credential, models, error] of [
    [{ type: "api_key", key: "secret" }, {}, /complete oauth credential/],
    [{ type: "oauth", access: "secret", expires: 10 }, {}, /complete oauth credential/],
    [{ type: "oauth", access: "secret", refresh: "secret", expires: 10 }, {
      providers: { "openai-codex": { apiKey: "$PI_TEST_API_KEY", models: [{ id: "gpt-5.6-luna" }] } },
    }, /models.json is inconsistent/],
  ]) {
    const result = fixture(t, "oauth", credential, models).run();
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, error);
  }
});
