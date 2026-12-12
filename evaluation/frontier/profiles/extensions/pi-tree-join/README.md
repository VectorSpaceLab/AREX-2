# Initial tree exploration

Tree exploration now belongs to `pi-interactive-tasks`. Load
`pi-interactive-tasks/index.js` and enable `interactive-tasks.features.treeJoin`.
This directory retains only the compatibility entry and pure-helper exports.

The shared controller handles submission detection, regex feedback, evaluated
source snapshots and score selection. `features.treeJoinFreeExplore` defaults to
`true`: branches can submit repeatedly and use configured low-score and plateau
restarts until they finish. The controller keeps each branch's best evaluated
candidate and merges after enough scored branches finish or the deadline expires.
Set it to `false` to stop each branch at its first score with both restart policies
disabled. A score above the success threshold still ends exploration immediately.
It collects discarded-branch lessons, copies the winning session to the main
session, compacts the winning history with those lessons, and continues there.
The joined main session continues free exploration with both low-score and plateau
restart policies as configured. `treeJoinFreeExplore` only controls pre-join branches.
