"""Seal two fresh native comparisons and evaluate the same offline teacher first."""

import secrets
import sys
from functools import lru_cache
from pathlib import Path

import dense_parallel as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

h, b, c, live = p.h, p.b, p.c, p.live
ROOT = p.ROOT / "fresh"
SEAL, INPUTS, TEACHER = (
    ROOT / name for name in ("registration.json", "inputs.json", "teacher.json")
)
BUTTONS = (("ALM", "PRT"), ("GIS", "WXY"))
LAYOUTS = b.t.a.LAYOUTS
FILES = tuple((k, a) for k in LAYOUTS for a in b.ARMS)


def reference(k, arm):
    if (k, arm) not in FILES:
        raise ValueError("Unregistered deployment")
    return b.source(arm).study.marker(k, arm, b.t.v.TOOLS)


@lru_cache(maxsize=1)
def excluded():
    previous, games = h.panel(tuple(read(h.SEAL)["registration"]["seeds"]))
    used = {keys for keys, _, _ in (*games, *live.layouts(), *h.repeat.panel()[1])}
    used.update(keys for _, labels in b.t.f.obs.GAMES for keys in labels)
    new = [keys for draw in BUTTONS for keys in draw]
    if len(set(new) - used) != 4:
        raise ValueError("Repeated labels")
    return h.excluded() | {q.prompt for q in previous}


@lru_cache(maxsize=4)
def panel(seeds):
    if len(seeds) != 2 or abs(seeds[0] - seeds[1]) < 4:
        raise ValueError("Related draws")
    qs, games = [], []
    for j, (seed, labels) in enumerate(zip(seeds, BUTTONS, strict=True)):
        tasks, play = h.repeat.build_panel(seed, labels, f"draw{j}")
        if any(sum(q.domain == kind for q in tasks) != 16 for kind in h.repeat.DOMAINS):
            raise ValueError("Unbalanced tasks")
        qs.extend(tasks)
        games.extend(play)
    if (
        len(qs) != 224
        or len({q.prompt for q in qs} - excluded()) != 224
        or len({q.uid for q in qs}) != 224
        or len(games) != 24
        or len({(keys, mapping) for keys, mapping, _ in games}) != 24
    ):
        raise ValueError("Overlapping tasks")
    for left, right in zip(qs[::2], qs[1::2], strict=True):
        if (
            left.uid.rsplit("-", 1)[0] != right.uid.rsplit("-", 1)[0]
            or left.domain != right.domain
            or left.answer == right.answer
        ):
            raise ValueError("Unmatched questions")
    return qs, games


def registration(seeds):
    qs, games = panel(seeds)
    files = {}
    for k, a in FILES:
        doc = read(reference(k, a))
        if doc["digest"] != digest(doc["data"]):
            raise ValueError("Bad tool record")
        cfg = doc["config"]
        files[k + "-" + a] = {name: cfg[name] for name in ("model", "adapter")}
    if (
        len({f["adapter"] for f in files.values()}) != 6
        or len({f["model"] for f in files.values()}) != 3
    ):
        raise ValueError("Wrong set of frozen files")
    return {
        "driver": checksum(Path(__file__)),
        "seeds": list(seeds),
        "files": files,
        "teacher": live.spec(h.TEACHER, "ordinary")["model"],
        "binary": read(p.READY)["data"]["binary"],
        "tools": [read(reference(*pair))["digest"] for pair in FILES],
        "questions": digest(qs),
        "games": digest((live.GAME, games)),
        "budget": 768,
        "order": digest(b.indices(b.CHANGED)),
    }


def seal(file=SEAL):
    doc = read(file)
    if (
        doc["data"] != registration(tuple(doc["data"]["seeds"]))
        or digest(doc["data"]) != doc["digest"]
    ):
        raise ValueError("Changed comparison")
    return doc


def dataset(path=INPUTS):
    reg = seal()
    qs, games = panel(tuple(reg["data"]["seeds"]))
    ps = live.pr.prompts(qs, games)
    data = read(path)
    ids = data["ids"]
    if (
        data["seal"] != reg["digest"]
        or digest((ps, ids)) != data["digest"]
        or len(ps) != len(ids)
        or len(set(map(tuple, ids))) != len(ids)
        or any(not 0 < len(x) < 768 or x[-1] != 34 for x in ids)
    ):
        raise ValueError("Unmatched inputs")
    return (qs, games, dict(zip(ps, ids, strict=True))), reg, data["digest"]


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    if not SEAL.exists():
        excluded()
        for _ in range(64):
            seeds = secrets.randbits(32), secrets.randbits(32)
            try:
                panel(seeds)
            except ValueError:
                continue
            data = registration(seeds)
            tmp = SEAL.with_suffix(".pending")
            write(tmp, {"data": data, "digest": digest(data)})
            seal(tmp)
            tmp.replace(SEAL)
            break
        else:
            raise ValueError("No disjoint draws")
    reg = seal()
    if not INPUTS.exists():
        tmp = INPUTS.with_suffix(".pending")
        encoded = h.repeat.tokenize(panel(tuple(reg["data"]["seeds"])))
        write(tmp, {"seal": reg["digest"], **encoded})
        dataset(tmp)
        tmp.replace(INPUTS)
    tasks, _, _ = dataset()
    print(
        "Verified two fresh draws",
        len(tasks[0]),
        "questions",
        len(tasks[1]),
        "games",
        flush=True,
    )


def teacher_plan(study):
    inputs, reg, encoded = study
    r = reg["data"]
    cfg = live.spec(h.TEACHER, "ordinary")
    if cfg["model"] != r["teacher"] or cfg["budget"] != r["budget"]:
        raise ValueError("Changed teacher")
    cfg.update(
        inputs=encoded,
        cases=r["questions"],
        layouts=r["games"],
        registration=reg["digest"],
    )
    live.verify_panel_inputs(cfg, inputs)
    return cfg


def teacher(study, file=TEACHER):
    cfg = teacher_plan(study)
    return b.results(read(file), cfg, study[0], list(range(24)))[0]


def evaluate():
    study = dataset()
    if TEACHER.exists():
        return teacher(study)
    cfg = teacher_plan(study)
    tmp = TEACHER.with_suffix(".pending.json")
    live.run_plan(tmp, cfg, panel_inputs=study[0])
    scores = teacher(dataset(), tmp)
    tmp.replace(TEACHER)
    print("Verified 120B", {key: len(v) for key, v in scores.items()}, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "fresh-prepare",
        INPUTS,
        ("./torch-run", "dense_fresh.py", "prepare"),
        (p.READY, h.SEAL, *(reference(*pair) for pair in FILES)),
    )
    yield Work(
        "fresh-120b",
        TEACHER,
        ("./vllm-run", "memory_watch.py", "dense_fresh.py", "teacher"),
        (INPUTS, SEAL, *(p.marker(a) for a in b.ARMS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"prepare": prepare, "teacher": evaluate}[sys.argv[1]]()
