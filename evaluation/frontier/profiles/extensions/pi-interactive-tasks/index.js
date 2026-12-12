import smallModelHelper from "../pi-small-model-helper/index.js";
import registerInteractiveTasks from "./core.js";
import registerTreeJoin, { registerChildIsolation } from "./tree-join.js";

/** The interactive extension composes the independently usable helper. */
export default function interactiveTasks(pi) {
  smallModelHelper(pi);
  registerChildIsolation(pi);
  const service = registerInteractiveTasks(pi);
  registerTreeJoin(pi, service);
  return service;
}
