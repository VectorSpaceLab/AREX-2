"""Generate Harbor tasks from the local, pinned algorithmic dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .adapter import FrontierCSAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing algorithmic/problems")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    problems = args.source / "algorithmic" / "problems"
    for task_id in args.task_ids:
        if not (problems / str(task_id) / "config.yaml").is_file():
            parser.error(f"Missing problem {task_id} under {problems}. Run python3 evaluate.py download algorithmic")

    FrontierCSAdapter(
        args.source,
        args.output_dir,
        task_ids=args.task_ids,
        overwrite=args.overwrite,
        docker_image=os.environ.get("FRONTIER_CS_MAIN_IMAGE"),
        judge_docker_image=os.environ.get("FRONTIER_CS_JUDGE_IMAGE"),
    ).run()


if __name__ == "__main__":
    main()
