"""Freeze successful shared projections before two entirely new teacher comparisons."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_stream_blend_report as screen
import dense_value_draw as previous
from binding_portable import checksum
from width_study import read

t, b, p, c = screen.trial, screen.b, screen.p, screen.c
f = previous.earlier
ROOT = b.ROOT / "replication"
FROZEN, SEAL, INPUTS, TEACHER = (
    ROOT / name
    for name in ("files.json", "registration.json", "inputs.json", "teacher.json")
)
BUTTONS = (("BMU", "GKZ"), ("HNS", "DVY"))
PARENT, REPAIR = "parent", "repair"
CONTROL = (PARENT, REPAIR)
KEY = "residual"
FILE = Path(__file__)
FIELDS = ("model", "adapter", "parameters", "bytes")


def cfg():
    return {
        "source": checksum(FILE),
        "screen": checksum(Path(screen.__file__)),
        "protocol": checksum(Path(previous.__file__)),
        "history": read(previous.SEAL)["digest"],
        "load": read(t.LOAD)["digest"],
        "catalogs": [read(t.marker(a, t.TOOLS))["digest"] for a in t.ORDER],
        "paths": [read(t.tap(a))["digest"] for a in t.ORDER],
        "benchmark": read(b.path.trials.marker(t.CONTROL, b.STATE, t.TOOLS))["digest"],
    }


def select(scores, reference):
    if set(scores) != set(b.ORDER):
        raise ValueError("Incomplete screening")
    keep = tuple(a for a in t.ORDER[:-1] if screen.passes(scores[a], reference))
    if not keep:
        raise ValueError("No eligible projection")
    return CONTROL + keep


def deploy(key, a):
    if key != KEY:
        raise ValueError("Wrong model")
    if a == PARENT:
        files = p.paths(p.BASE)
        data = {
            **c.verify_source(),
            "parameters": p.PARAMS,
            "bytes": sum(x.stat().st_size for x in files),
        }
    elif a == REPAIR:
        files = b.path.trials.paths(t.CONTROL, b.STATE)
        data = b.audit.fold.checked(t.CONTROL)[b.STATE]
    else:
        files = t.pack.paths(a)
        data = t.pack.checked(a)
    if sum(x.stat().st_size for x in files) != data["bytes"]:
        raise ValueError("Inconsistent deployment")
    return {field: data[field] for field in FIELDS}, files


def frozen(file=FROZEN):
    info = c.load(file, cfg())
    arms = tuple(info["order"])
    records = info["files"]
    if (
        arms[:2] != CONTROL
        or len(arms) < 3
        or arms[2:] != tuple(a for a in t.ORDER[:-1] if a in arms)
        or set(records) != {KEY + "-" + a for a in arms}
        or len({v["adapter"] for v in records.values()}) != len(arms)
        or any(set(v) != set(FIELDS) for v in records.values())
    ):
        raise ValueError("Wrong registered set")
    return records


def freeze():
    config = cfg()
    reference = b.path.trials.stage(t.CONTROL).checked(b.STATE, t.TOOLS)
    scores = {}
    for a in t.ORDER:
        hits = t.stage().checked(a, t.TOOLS)
        t.recorder().checked(t.CONTROL, a)
        if a != t.RESTORE:
            scores[a] = hits
    chosen = select(scores, reference)
    files = {}
    for a in chosen:
        record, paths = deploy(KEY, a)
        if any(
            record[q] != checksum(x) for q, x in zip(FIELDS[:2], paths, strict=True)
        ):
            raise ValueError("Changed model bytes")
        files[KEY + "-" + a] = record
    if config != cfg():
        raise ValueError("Changed qualification")
    info = {"order": list(chosen), "files": files}
    if not FROZEN.exists():
        c.save(FROZEN, config, info, frozen)
    if frozen() != files or read(FROZEN)["data"] != info:
        raise ValueError("Qualification changed")
    print("Verified replication cohort", *chosen, flush=True)


@cache
def excluded():
    import fresh_rank
    import rule_budget_panel
    import rule_recover_holdout

    latest = previous.suite().panel(tuple(read(previous.SEAL)["data"]["seeds"]))
    old = (
        f.h.panel(tuple(read(f.h.SEAL)["registration"]["seeds"])),
        ((), f.live.layouts()),
        f.h.repeat.panel(),
        latest,
        f.panel(tuple(read(f.SEAL)["data"]["seeds"])),
        fresh_rank.panel(),
        rule_recover_holdout.panel(),
        rule_budget_panel.panel(),
    )
    keys = {g[0] for _, games in old for g in games}
    keys.update(k for _, labels in f.b.t.f.obs.GAMES for k in labels)
    if len({label for group in BUTTONS for label in group} - keys) != 4:
        raise ValueError("Repeated game keys")
    return previous.excluded() | {q.prompt for questions, _ in old for q in questions}


def listed():
    if not FROZEN.is_file():
        return ()
    return tuple((KEY, a) for a in read(FROZEN)["data"]["order"])


@cache
def draw():
    frozen()
    module = previous.isolate(previous)
    module.ROOT, module.SEAL, module.INPUTS, module.TEACHER = (
        ROOT,
        SEAL,
        INPUTS,
        TEACHER,
    )
    module.BUTTONS, module.excluded = BUTTONS, excluded
    module.files = SimpleNamespace(
        FROZEN=FROZEN, FILES=listed(), frozen=frozen, layout=deploy
    )
    return module


def marker(key, a):
    if key != KEY or a not in (*CONTROL, *b.ORDER):
        raise ValueError("Unknown replication")
    return ROOT / (key + "-" + a + ".json")


def jobs():
    from campaign import Work

    host = (".local/research-tools/bin/python", "-u", FILE.name)
    yield Work(
        "basis-freeze",
        FROZEN,
        (*host, "freeze"),
        (t.tap(t.RESTORE), previous.SEAL, t.LOAD),
    )
    yield Work("basis-register", SEAL, (*host, "register"), (FROZEN, f.p.READY))
    yield Work(
        "basis-prepare", INPUTS, ("./torch-run", FILE.name, "prepare"), (FROZEN, SEAL)
    )
    yield Work(
        "basis-teacher",
        TEACHER,
        ("./vllm-run", "memory_watch.py", FILE.name, "teacher"),
        (FROZEN, SEAL, INPUTS),
    )
    last = TEACHER
    for key, a in listed():
        dest = marker(key, a)
        needs = tuple(dict.fromkeys((last, FROZEN, SEAL, INPUTS, TEACHER, f.p.READY)))
        yield Work(
            "basis-reasoning-" + a,
            dest,
            (*c.d.job().command[:-2], FILE.name, key, a),
            needs,
        )
        last = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "freeze":
            freeze()
        elif sys.argv[1] == "register":
            draw().register()
        elif sys.argv[1] == "prepare":
            draw().suite().seal()
            draw().suite().prepare()
        elif sys.argv[1] == "teacher":
            draw().suite().evaluate()
        else:
            draw().runner().run(*sys.argv[1:])
