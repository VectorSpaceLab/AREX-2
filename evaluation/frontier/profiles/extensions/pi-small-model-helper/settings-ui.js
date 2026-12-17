/** Pure component, with Pi's key decoding and width handling injected by the command. */
export function featureFlagsComponent({ title, rows, features, tui, theme, done, matchesKey, truncateToWidth }) {
  const draft = { ...features };
  let selected = 0;
  return {
    render(width) {
      const lines = [title, "Space toggles • Enter saves • Esc cancels", ""];
      rows.forEach(([key, label, description], index) => {
        const line = `${index === selected ? ">" : " "} [${draft[key] ? "x" : " "}] ${label}`;
        lines.push(index === selected ? theme.fg("accent", line) : line, `    ${description}`);
      });
      lines.push("", `Enabled: ${rows.filter(([key]) => draft[key]).length}/${rows.length}`);
      return lines.map((line) => truncateToWidth(line, width));
    },
    handleInput(data) {
      if (matchesKey(data, "escape") || matchesKey(data, "ctrl+c")) return done(undefined);
      if (matchesKey(data, "return")) return done(draft);
      if (matchesKey(data, "up")) selected = (selected + rows.length - 1) % rows.length;
      if (matchesKey(data, "down")) selected = (selected + 1) % rows.length;
      if (matchesKey(data, "space")) draft[rows[selected][0]] = !draft[rows[selected][0]];
      tui.requestRender();
    },
    invalidate() {},
  };
}

export function registerSettingsCommand(pi, name, store, rows, onSaved = () => {}) {
  pi.registerCommand(name, {
    description: `${name} feature flags (Space toggles, Enter saves); status or reload`,
    handler: async (args, ctx) => {
      try {
        if (args.trim() === "reload") {
          store.load(ctx.cwd);
          onSaved(ctx);
          ctx.ui.notify(`Reloaded ${store.path}`, "info");
          return;
        }
        if (args.trim() === "status") {
          ctx.ui.notify(JSON.stringify(store.value, null, 2), "info");
          return;
        }
        if (!["", "feature flags"].includes(args.trim())) throw new Error(`Usage: /${name} [feature flags|status|reload]`);
        if (ctx.hasUI === false || (ctx.mode && ctx.mode !== "tui")) throw new Error(`Use ${store.path} to configure feature flags outside the TUI`);
        const { matchesKey, truncateToWidth } = await import("@earendil-works/pi-tui");
        const flags = await ctx.ui.custom((tui, theme, _keys, done) => featureFlagsComponent({
          title: `${name} feature flags`, rows, features: store.value.features,
          tui, theme, done, matchesKey, truncateToWidth,
        }));
        if (flags === undefined) return;
        store.save({ features: flags });
        onSaved(ctx);
        ctx.ui.notify(`Saved ${store.path}`, "info");
      } catch (error) { ctx.ui.notify(error.message, "error"); }
    },
  });
}
