"""Draw disjoint, offline paired problems only after the seven exports are fixed."""

import secrets
import sys
from functools import cache
from pathlib import Path

import dense_fresh as earlier
import dense_fresh_trial as previous
import dense_value_files as files
from binding_portable import checksum
from skills_probe import digest
from width_study import read

isolate = files.lesson.cap.parent.isolated
ROOT = files.ROOT / "draws"
SEAL, INPUTS, TEACHER = (
    ROOT / name for name in ("seal.json", "inputs.json", "teacher.json")
)
BUTTONS = (("CJU", "HPX"), ("NRZ", "VQT"))
SCRIPT = "dense_value_draw.py"


@cache
def excluded():
    import fresh_rank
    import rule_budget_panel
    import rule_recover_holdout

    older = earlier.panel(tuple(read(earlier.SEAL)["data"]["seeds"]))
    previous_sets = (
        older,
        fresh_rank.panel(),
        rule_recover_holdout.panel(),
        rule_budget_panel.panel(),
    )
    old_keys = {g[0] for _, games in previous_sets for g in games}
    if any(label in old_keys for group in BUTTONS for label in group):
        raise ValueError("Reused control labels")
    return earlier.excluded() | {q.prompt for qs, _ in previous_sets for q in qs}


def registration(seeds):
    pins = files.frozen()
    questions, games = suite().panel(seeds)
    return {
        "driver": checksum(Path(__file__)),
        "suite": checksum(Path(earlier.__file__)),
        "trial": checksum(Path(previous.__file__)),
        "frozen": read(files.FROZEN)["digest"],
        "seeds": list(seeds),
        "files": {
            k: {field: v[field] for field in ("model", "adapter")}
            for k, v in pins.items()
        },
        "teacher": earlier.live.spec(earlier.h.TEACHER, "ordinary")["model"],
        "binary": read(earlier.p.READY)["data"]["binary"],
        "questions": digest(questions),
        "games": digest((earlier.live.GAME, games)),
        "budget": 768,
        "order": digest(earlier.b.indices(earlier.b.CHANGED)),
    }


@cache
def suite():
    # Reuse scoring and tokenization verbatim, rebinding all private destinations.
    m = isolate(earlier)
    m.ROOT, m.SEAL, m.INPUTS, m.TEACHER = ROOT, SEAL, INPUTS, TEACHER
    m.BUTTONS, m.FILES = BUTTONS, files.FILES
    m.excluded, m.registration = excluded, registration
    seal, dataset, teacher = m.seal, m.dataset, m.teacher
    m.seal = lambda file=SEAL: seal(file)
    m.dataset = lambda path=INPUTS: dataset(path)
    m.teacher = lambda study, file=TEACHER: teacher(study, file)
    return m


def marker(k, arm):
    if (k, arm) not in files.FILES:
        raise ValueError("Unregistered comparison model")
    return ROOT / (k + "-" + arm + ".json")


def layout(k, arm, study=None):
    bench = suite()
    study = study or bench.dataset()
    bench.teacher(study)
    info, (model, adapter) = files.layout(k, arm)
    if info != files.frozen()[k + "-" + arm]:
        raise ValueError("Changed deployment after drawing problems")
    orders, ids = previous.views(k, arm, study)
    config = {
        "driver": checksum(Path(previous.__file__)),
        "runtime": bench.p.runtime(),
        "comparison": checksum(Path(__file__)),
        "registration": study[1]["digest"],
        "plans": {mode: inputs[0] for mode, inputs in orders.items()},
        "teacher": read(TEACHER)["checksum"],
        **info,
    }
    return config, orders, ids, model, adapter


@cache
def runner():
    module = isolate(previous)
    module.f = suite()
    module.marker, module.layout = marker, layout
    return module


def register():
    bench = suite()
    files.frozen()
    if SEAL.is_file():
        return bench.seal()
    ROOT.mkdir(exist_ok=True, parents=True)
    for _ in range(128):
        seeds = secrets.randbits(32), secrets.randbits(32)
        try:
            bench.panel(seeds)
        except ValueError:
            continue
        data = registration(seeds)
        tmp = SEAL.with_suffix(".pending")
        earlier.write(tmp, {"data": data, "digest": digest(data)})
        bench.seal(tmp)
        tmp.replace(SEAL)
        print("Registered disjoint draws and fixed deployment identities")
        return bench.seal()
    raise ValueError("No two disjoint draws")


def jobs():
    from campaign import Work

    yield files.job()
    yield Work(
        "value-draw-register",
        SEAL,
        (".local/research-tools/bin/python", "-u", SCRIPT, "register"),
        (files.FROZEN, earlier.SEAL, earlier.p.READY),
    )
    yield Work(
        "value-draw-prepare",
        INPUTS,
        ("./torch-run", SCRIPT, "prepare"),
        (files.FROZEN, SEAL, earlier.SEAL, earlier.p.READY),
    )
    yield Work(
        "value-draw-teacher",
        TEACHER,
        ("./vllm-run", "memory_watch.py", SCRIPT, "teacher"),
        (files.FROZEN, SEAL, INPUTS),
    )
    for k, arm in files.FILES:
        yield Work(
            "value-draw-" + k + "-" + arm,
            marker(k, arm),
            (*files.lesson.cap.d.CMD[:-1], SCRIPT, k, arm),
            (files.FROZEN, SEAL, INPUTS, TEACHER, earlier.p.READY, files.prior(k, arm)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "register":
            register()
        elif sys.argv[1] == "prepare":
            suite().seal()
            suite().prepare()
        elif sys.argv[1] == "teacher":
            suite().evaluate()
        else:
            runner().run(*sys.argv[1:])
