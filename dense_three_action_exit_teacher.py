"""Share one locked teacher run with the dispatcher while CPU captures proceed."""

import subprocess
from dataclasses import replace
from pathlib import Path

import dense_three_action_exit as a

SCRIPT = Path(__file__)


def shared(task):
    if task.key != "portable-exit-teacher":
        raise ValueError("Unexpected teacher job")
    return replace(
        task,
        command=("flock", ".local/exit-teacher.lock", "python3", "-Bu", SCRIPT.name),
    )


def run():
    task = next(job for job in a.jobs() if job.key == "portable-exit-teacher")
    if not all(path.is_file() for path in task.requires):
        raise ValueError("Missing reference inputs")
    a.validate()
    if not task.marker.is_file():
        subprocess.run(task.command, check=True)
    for mode in a.p.ref.MODES:
        for s in a.TEST:
            a.fresh().reference(s).checked(mode)
    print("Verified both budgets and all fresh forms", flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
