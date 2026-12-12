import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const BLOCK_REASON =
  "Access to the FrontierCS/Frontier-CS benchmark repository and dataset is disabled.";

const BLOCKED_ENDPOINTS = [
  // GitHub repository pages, Git URLs, REST API, archives, and raw file hosts.
  /github\.com[/:](?:repos\/)?FrontierCS\/Frontier-CS(?:\.git)?(?=[\s'"`/?#:@]|$)/i,
  /raw\.githubusercontent\.com\/FrontierCS\/Frontier-CS(?=[\s'"`/?#:@]|$)/i,
  /media\.githubusercontent\.com\/media\/FrontierCS\/Frontier-CS(?=[\s'"`/?#:@]|$)/i,
  /codeload\.github\.com\/FrontierCS\/Frontier-CS(?=[\s'"`/?#:@]|$)/i,

  // Hugging Face dataset pages, Hub API, Git/resolve URLs, and short URLs.
  /huggingface\.co[/:](?:api\/)?datasets\/FrontierCS\/Frontier-CS(?:\.git)?(?=[\s'"`/?#:@]|$)/i,
  /hf\.co[/:](?:api\/)?datasets\/FrontierCS\/Frontier-CS(?:\.git)?(?=[\s'"`/?#:@]|$)/i,

  // datasets-server uses the dataset ID in a (usually URL-encoded) query value.
  /datasets-server\.huggingface\.co[/:][^\s'"`]*FrontierCS(?:\/|%2f|%252f)Frontier-CS(?=[\s'"`/?#&:@]|$)/i,
];

export default function (pi: ExtensionAPI) {
  pi.on("tool_call", async (event) => {
    const text = JSON.stringify(event.input);

    if (BLOCKED_ENDPOINTS.some((pattern) => pattern.test(text))) {
      return {
        block: true,
        reason: BLOCK_REASON,
      };
    }
  });
}
