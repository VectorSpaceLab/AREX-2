import { readFileSync } from "node:fs";

// Explicit test configuration, never imported by the plugin at runtime.
export const submissionConfig = JSON.parse(readFileSync(new URL("./submission-config.json", import.meta.url), "utf8"));
