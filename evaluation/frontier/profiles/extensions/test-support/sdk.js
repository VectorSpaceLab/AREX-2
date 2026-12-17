import { registerHooks } from "node:module";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

// Optional checkout fallback for repositories that use a globally installed Pi.
if (process.env.PI_TEST_SDK_ROOT) {
  registerHooks({
    resolve(specifier, context, nextResolve) {
      try { return nextResolve(specifier, context); }
      catch (error) {
        const match = specifier.match(/^@earendil-works\/pi-(ai|coding-agent|tui)(?:\/(compat))?$/);
        if (!match) throw error;
        return { shortCircuit: true, url: pathToFileURL(resolve(process.env.PI_TEST_SDK_ROOT, "packages", match[1], "dist", `${match[2] ?? "index"}.js`)).href };
      }
    },
  });
}

export let sdk;
try { sdk = await import("@earendil-works/pi-coding-agent"); }
catch (error) {
  if (process.env.PI_TEST_SDK_ROOT) throw error;
}
