"""Separate a block's causal effect in the 540 MB and 515 MB contexts."""

import sys
from functools import cache
from pathlib import Path

import dense_three_absorb_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
export, fit = trial.export, trial.fit
pack, states = fit.pack, fit.plan.rank.states
ROOT = export.ROOT / "blocks"
PANEL = "calibration"
READY = ROOT / "manifest.json"
BASE, SMALL, RESET = export.BASE, "plain80", export.RESET
BLOCKS = (1, 2, 3, 4, 6, 9, 10, 11)
REMOVE, ADD, OTHER_REMOVE, OTHER_ADD = METHODS = (
    "remove",
    "return",
    "other-remove",
    "other-return",
)
EDITS = {m + str(i): (m, i) for i in BLOCKS for m in METHODS}
ORDER = (BASE, SMALL, *EDITS, RESET)
DONE = ROOT / PANEL / (RESET + ".json")
ADAPTED = set(fit.plan.old.ADAPTED)


def groups(extra, block):
    """Choose the same number of groups with the same adapter cost in other blocks."""
    same = [x for x in extra if x[0] == block]
    eligible = [
        x for x in extra if x[0] != block and (x[0] in ADAPTED) == (block in ADAPTED)
    ]
    # Round robin in ranking order, exhausting no one block first.
    others = []
    while len(others) < len(same):
        seen = set()
        for item in eligible:
            if item not in others and item[0] not in seen:
                seen.add(item[0])
                others.append(item)
                if len(others) == len(same):
                    break
        if not seen:
            raise ValueError("No byte-matched alternative")
    return same, others


def masks(before, after):
    extra = after[len(before) :]
    if (
        len(before) != 53
        or len(after) != 80
        or after[:53] != before
        or tuple(sorted({i for i, k in extra})) != BLOCKS
    ):
        raise ValueError("Changed starting cut")
    pack.layout(after)
    out = {BASE: before, SMALL: after}
    for i in BLOCKS:
        same, control = groups(extra, i)
        for ids, remove, restore in (
            (same, REMOVE, ADD),
            (control, OTHER_REMOVE, OTHER_ADD),
        ):
            out[remove + str(i)] = before + [item for item in extra if item in ids]
            out[restore + str(i)] = before + [item for item in extra if item not in ids]
    return out


def manifest():
    return masks(fit.start(), fit.checked()[SMALL][0])


def spec():
    return {
        "script": checksum(SCRIPT),
        "export": read(export.READY)["digest"],
        "writer": checksum(pack.SCRIPT),
        "head": checksum(export.head(BASE)),
        "layout": digest(manifest()),
    }


def checked(file=READY):
    files = export.local.STORE.load(file, spec())
    plans = manifest()
    orig = export.checked()["files"]
    if set(files) != set(plans) or any(files[k] != orig[k] for k in (BASE, SMALL)):
        raise ValueError("Wrong reference")
    parent = fit.fit.parent.config()["parent"]
    for a, ids in plans.items():
        fit.fit.validate(files[a], parent, ids)
    for i in BLOCKS:
        for u, v in ((REMOVE, OTHER_REMOVE), (ADD, OTHER_ADD)):
            x, y = [files[m + str(i)] for m in (u, v)]
            if x["model"] == y["model"] or any(
                x[k] != y[k] for k in ("parameters", "bytes")
            ):
                raise ValueError("Unmatched intervention")
    return files


def build():
    if READY.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    files = {a: pack.build(ids) for a, ids in manifest().items()}
    if cfg != spec():
        raise ValueError("Inputs changed during export")
    export.local.STORE.save(READY, cfg, files, checked)
    print("Verified matched masks", len(files), flush=True)


@cache
def inputs():
    seq = states.inputs()[:192]
    if len(seq) != len(states.reasoning()) or any(x[:2] != [0, 0] for x in seq):
        raise ValueError("Not independent calibration prompts")
    return seq


@cache
def stage():
    z = isolated(trial.words.models.parent.base).stage()
    z.ROOT, z.ARMS, z.CROSS = ROOT, {PANEL: ORDER}, PANEL
    z.runner = trial.runner.native(trial.runner.LOGIC)
    z.gain.BASE, z.gain.RESET = BASE, RESET
    z.fit.head = z.gain.head = lambda a: export.head(BASE)
    z.requests = lambda p: inputs()
    files = checked()

    def config(p, a):
        if p != PANEL or a not in ORDER:
            raise ValueError("Unknown arm")
        return {
            "script": checksum(SCRIPT),
            "source": checksum(Path(z.__file__)),
            "native": z.runner.built(),
            "head": checksum(z.fit.head(a)),
            "manifest": read(READY)["digest"],
            "arm": a,
            "panel": p,
            "original": {"model": files[BASE if a == RESET else a]},
            "inputs": digest(inputs()),
            "capture": checksum(states.SCRIPT),
        }

    z.config = config
    return z


def run():
    plans, files = manifest(), checked()
    z = stage()
    for a in ORDER:
        name = BASE if a == RESET else a
        ref = files[name]
        if not z.marker(PANEL, a).exists():
            with export.folder() as paths:
                if pack.build(plans[name], paths) != ref:
                    raise ValueError("Changed physical slice")
                z.fit.deployment = lambda key, paths=paths, ref=ref: (
                    11,
                    ref,
                    paths,
                    key,
                )
                z.run(PANEL, a)
        records, signals, *_ = z.checked(PANEL, a)
        if len(signals) != 192 or len(records) != 192:
            raise ValueError("Missing outputs")
        print(
            "Verified intervention",
            a,
            ref["bytes"] + export.head(BASE).stat().st_size,
            flush=True,
        )
    if z.checked(PANEL, BASE)[:2] != z.checked(PANEL, RESET)[:2] or checked() != files:
        raise ValueError("Rollback failed")


def jobs():
    from campaign import Work

    yield Work(
        "reinstate-export",
        READY,
        ("flock", ".local/absorb.lock", "python3", "-B", SCRIPT.name, "build"),
        (export.READY,),
    )
    yield Work(
        "reinstate-blocks",
        DONE,
        (
            *trial.words.models.parent.base.cut.fit.t.j.c.d.job().command[:-2],
            SCRIPT.name,
            "run",
        ),
        (
            READY,
            states.READY,
            trial.runner.native(trial.runner.LOGIC).BUILD,
            trial.marker(trial.PANELS[0], RESET),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"build": build, "run": run}[sys.argv[1]]()
