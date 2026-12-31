"""Separate discovery and unseen wording for a two-row order intervention."""

import sys
from functools import cache
from pathlib import Path

import dense_role_capture as source
from binding_portable import checksum
from skills_probe import digest
from width_study import read

probe, donor = source.probe, source.fit
ROOT = probe.ROOT / "rotation"
TRAIN, TEST = ("fit", "unseen")
NAMES = {
    TRAIN: (
        "Rook",
        "Egret",
        "Swift",
        "Eagle",
        "Wren",
        "Gull",
        "Parrot",
        "Heron",
        "Ibis",
        "Robin",
        "Crane",
        "Finch",
    ),
    TEST: (
        "Mars",
        "Venus",
        "Jupiter",
        "Mercury",
        "Saturn",
        "Earth",
        "Neptune",
        "Pluto",
        "Uranus",
        "Titan",
        "Europa",
        "Triton",
    ),
}


@cache
def panel(split):
    if split not in NAMES:
        raise ValueError("Unknown order panel")
    gen = donor.cap.parent.isolated(probe)
    gen.NAMES = NAMES[split]
    gen.SEED = {TRAIN: 684321, TEST: 147991}[split]
    gen.ROOT = ROOT / split
    gen.READY = gen.ROOT / "inputs.json"
    initial = gen.cases

    def cases():
        for q in initial():
            msg = q["user"].replace("2015-", "2012-" if split == TRAIN else "2018-")
            if split == TEST:
                msg = (
                    msg.replace("At station ", "For station ")
                    .replace(
                        "the maximum water depth in the sample month",
                        "the recorded maximum depth for the month on the card",
                    )
                    .replace("-meter mark", "-meter level")
                )
            yield {**q, "user": msg}

    gen.cases = cases

    def cfg():
        return {
            "source": checksum(Path(__file__)),
            "split": split,
            "cases": digest(list(cases())),
            "base": probe.cfg(),
            "original": read(probe.READY)["digest"],
        }

    original = gen.checked
    gen.checked = lambda path=gen.READY: original(path)
    gen.cfg = cfg
    return gen


def inputs():
    sets = [probe, panel(TRAIN), panel(TEST)]
    if len(set.union(*(set(g.NAMES) for g in sets))) != 36:
        raise ValueError("Reused station")
    for g in sets[1:]:
        g.prepare()
    if len({tuple(p) for g in sets for p, _ in g.checked()}) != 3 * probe.N:
        raise ValueError("Reused history")


@cache
def capture():
    module = donor.cap.parent.isolated(source)
    module.probe = panel(TRAIN)
    return module


def jobs():
    from campaign import Work

    for split in (TRAIN, TEST):
        yield Work(
            "rotation-inputs-" + split,
            panel(split).READY,
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--rotation-inputs",
                split,
            ),
            (probe.READY, *(donor.marker(k) for k in donor.FILES)),
        )
    for k in donor.FILES:
        yield Work(
            "rotation-states-" + k,
            capture().study().stage(k).marker(k),
            (*donor.cap.d.CMD[:-1], "dense_rotation_cases.py", k),
            (panel(TRAIN).READY, donor.marker(k), donor.cap.stage(k).marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        k = sys.argv[1]
        if k in (TRAIN, TEST):
            panel(k).prepare()
        elif k == "inputs":
            inputs()
        else:
            capture().study().stage(k).capture(k)
            capture().checked(k)
            print("Verified rotation states", k)
