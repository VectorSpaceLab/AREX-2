/**
 * Pi 0.85+ exposes provider-aware simple streaming on ModelRegistry. Pi 0.84.3
 * does not, so fall back to the legacy API registry after the caller has
 * resolved auth and any provider-specific base URL.
 */
export async function streamSimpleCompat(modelRegistry, model, context, options, loadLegacy) {
  if (typeof modelRegistry?.streamSimple === "function") {
    return modelRegistry.streamSimple(model, context, options);
  }
  const legacy = await (loadLegacy?.() ?? import("@earendil-works/pi-ai/compat"));
  if (typeof legacy.streamSimple !== "function") {
    throw new Error("This Pi version provides neither modelRegistry.streamSimple nor pi-ai/compat streamSimple");
  }
  return legacy.streamSimple(model, context, options);
}
