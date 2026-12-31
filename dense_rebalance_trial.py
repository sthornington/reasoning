"""Evaluate the reallocated files with the unchanged generation and play engines."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_budget_broad as original
import dense_rebalance_pack as exports
from binding_portable import checksum

parent = exports.parent
base = original.a
t = base.t
PLAY = "play"
SCRIPT = "dense_rebalance_trial.py"


@lru_cache(maxsize=2)
def stages(budget):
    pack = exports.pack(budget)
    tasks = parent.isolated(base)
    tasks.pack = pack
    tasks.ORDER = pack.ARMS
    marker, layout, checked = tasks.marker, tasks.layout, tasks.checked

    def locate(k, panel):
        return base.marker(k, panel) if k == pack.WIDE else marker(k, panel)

    def setup(k, panel):
        cfg, files = layout(k, panel)
        return {**cfg, "procedure": checksum(Path(__file__))}, files

    def check(k, panel, path=None):
        if k == pack.WIDE:
            return base.checked(k, panel, path)
        return checked(k, panel, path)

    tasks.marker, tasks.layout, tasks.checked = locate, setup, check
    play = parent.isolated(original)
    play.pack, play.a = pack, tasks
    play.ARMS = (*pack.KEYS, pack.RESTORE)
    previous = play.layout

    def play_layout(k, study):
        result = previous(k, study)
        result[0]["procedure"] = checksum(Path(__file__))
        return result

    play.layout = play_layout
    return tasks, play


def jobs(budget, panel):
    from campaign import Work

    if panel not in (*t.PANELS, PLAY):
        raise ValueError("Wrong panel")
    tasks, play = stages(budget)
    pack = tasks.pack

    def marker(k):
        return play.marker(k) if panel == PLAY else tasks.marker(k, panel)

    for k in (*pack.KEYS, pack.RESTORE):
        needs = [pack.DONE, marker(pack.WIDE)]
        if panel != PLAY:
            needs.append(base.e.BUILD)
        if panel != t.BOUND:
            needs.append(tasks.marker(k, t.BOUND))
        if k == pack.RESTORE:
            needs.extend(marker(other) for other in pack.KEYS)
        yield Work(
            f"rebalance-{panel}-{budget}-{k}",
            marker(k),
            (*t.d.CMD[:-1], SCRIPT, str(budget), panel, k),
            tuple(needs),
        )


def run(budget, panel, k):
    tasks, play = stages(budget)
    if k not in play.ARMS:
        raise ValueError("Unknown deployment")
    if panel == PLAY:
        return play.run(k)
    return tasks.run(k, panel)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(int(sys.argv[1]), *sys.argv[2:])
