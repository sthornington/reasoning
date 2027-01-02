"""Free generation on new tasks with the same bodies, gate, and output policy."""

import sys
from functools import cache
from pathlib import Path

import dense_three_blind_teacher as teacher
from binding_portable import checksum
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit, panel = teacher.fit, teacher.panel
plan, trial, export = fit.plan, fit.trial, fit.export
ROOT = teacher.ROOT / "student"
OFF = "disabled"
SETUP = ROOT / "control.json"
CONTROL = ROOT / "disabled.head"
MODELS = (plan.BASE, *fit.MODELS)
# Replaying an unchanged file explicitly closes each sequence.
ORDER = (fit.BASE, fit.BOTH, fit.WEIGHT, OFF, fit.RESET)


def silence(raw):
    if len(raw) != fit.export.reader.SIZE:
        raise ValueError("Wrong controller size")
    return raw[: fit.OFFSET] + bytes(fit.ROW.size) + raw[fit.OFFSET + fit.ROW.size :]


def control():
    raw = fit.head(fit.BASE).read_bytes()
    cfg = {
        "script": checksum(SCRIPT),
        "index": read(fit.READY)["digest"],
        "head": checksum(fit.head(fit.BASE)),
        "challenge": checksum(panel.SCRIPT),
        "tasks": digest(panel.panel()),
    }
    return raw, cfg


def setup(file=SETUP):
    raw, cfg = control()
    if teacher.STORE.load(file, cfg) != checksum(
        CONTROL
    ) or CONTROL.read_bytes() != silence(raw):
        raise ValueError("Uncontrolled detector edit")


def write():
    if SETUP.is_file():
        return setup()
    raw, cfg = control()
    ROOT.mkdir(parents=True, exist_ok=True)
    CONTROL.write_bytes(silence(raw))
    teacher.STORE.save(SETUP, cfg, checksum(CONTROL), setup)


def head(a):
    return CONTROL if a == OFF else fit.head(a)


def marker(c, a):
    if c not in MODELS or a not in ORDER:
        raise ValueError("Unknown transfer")
    return ROOT / c / (a + ".json")


def path(c, a, turn):
    return marker(c, a).with_name(f"{a}-{turn}.bin")


def config(c, a):
    setup()
    fit.weights()
    return {
        "program": checksum(SCRIPT),
        "steps": checksum(teacher.SCRIPT),
        "panel": checksum(panel.SCRIPT),
        "tasks": digest(panel.panel()),
        "freeze": read(SETUP)["digest"],
        "export": read(export.READY)["digest"],
        "body": export.engine().deployment(c)[1],
        "model": c,
        "arm": a,
        "native": fit.binary(a).built(),
        "head": checksum(head(a)),
        "driver": checksum(trial.SCRIPT),
        "budget": 24,
    }


def collect(dest, n):
    if n < 1:
        raise ValueError("Missing turns")
    decoded, sec, rss = trial.stage.b.parse(dest.read_bytes(), n)
    tokens = [
        list(map(int, s.split()))
        for s in dest.with_suffix(".ids").read_text().splitlines()
    ]
    rep = trial.stage.b.d.source.repeats(n)
    if (
        len(tokens) != n + len(rep)
        or tokens[n:] != [tokens[i] for i in rep]
        or any(
            not 6 < len(v) < 488 or v[:2] != [1, 17] or min(v) < 0 or max(v) >= 131072
            for v in tokens
        )
        or len(set(map(tuple, tokens[:n]))) != n
    ):
        raise ValueError("Bad independent prefix or repeats")
    return (
        [(text, len(ids), ids[-1] == 2) for ids, text in decoded],
        tokens[:n],
        decoded,
        sec,
        rss,
    )


def generate(c, a, turn, prompts, files):
    dest = path(c, a, turn)
    if not prompts:
        return []
    seq = [trial.prior.cap.old.old.ids({"system": s, "user": u}) for s, u in prompts]
    seq += [seq[i] for i in trial.stage.b.d.source.repeats(len(prompts))]
    prepare_student([SCRIPT.name])
    tmp, _ = trial.prior.parent.prior.h.s.old.t.t.execute(
        11, files, seq, fit.binary(a).EXE, dest, head(a)
    )
    Path(str(tmp) + ".ids").replace(dest.with_suffix(".ids"))
    tmp.replace(dest)
    return collect(dest, len(prompts))[0]


def parse(c, a):
    cases = panel.panel()
    first = panel.first(cases)
    inputs = []
    outputs = []
    stats = []
    turns = []
    manifest = []
    prompts = first
    for turn in (0, 1):
        if turn:
            prompts = panel.advance(cases, turns[0])
        if not prompts:
            turns.append([])
            continue
        dest = path(c, a, turn)
        values, seq, data, sec, rss = collect(dest, len(prompts))
        inputs.extend(seq)
        outputs.extend(data)
        turns.append(values)
        stats.append((sec, rss))
        manifest.append([digest(prompts), *trial.hashes(dest)])
    scores = panel.score(cases, *turns)
    return manifest, (
        scores,
        *turns,
        sum(t for t, _ in stats),
        max(r for _, r in stats),
        inputs,
        outputs,
    )


@cache
def checked(c, a, file=None):
    expected = teacher.STORE.load(file or marker(c, a), config(c, a))
    hashes, result = parse(c, a)
    if expected != hashes:
        raise ValueError("Changed sequential generation")
    if (c, a) != (plan.BASE, fit.BASE):
        ref = checked(plan.BASE, fit.BASE)
        n = len(panel.first(panel.panel()))
        if result[5][:n] != ref[5][:n]:
            raise ValueError("Prompt tokenization changed")
    if a == fit.RESET and result[5:] != checked(c, fit.BASE)[5:]:
        raise ValueError("Independent restoration failed")
    return result


def run(c, a):
    dest = marker(c, a)
    if dest.is_file():
        return checked(c, a)
    cfg = config(c, a)
    dest.parent.mkdir(exist_ok=True, parents=True)
    cases = panel.panel()
    with export.engine().active(c) as files:
        initial = generate(c, a, 0, panel.first(cases), files)
        follow = panel.advance(cases, initial)
        generate(c, a, 1, follow, files)
    manifest, _ = parse(c, a)
    teacher.STORE.save(dest, cfg, manifest, lambda f: checked(c, a, f))
    print("Verified independent model", c, a, len(cases), len(follow), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "blind-register",
        SETUP,
        ("flock", ".local/subsets.lock", "python3", "-B", SCRIPT.name, "write"),
        (fit.READY, fit.native.BUILD, export.READY),
    )
    cmd = trial.prior.job().command[:-2]
    for c in MODELS:
        deps = [SETUP]
        if c != plan.BASE:
            deps.extend([marker(plan.BASE, fit.BASE), fit.marker(c, fit.RESET)])
        for a in ORDER:
            dest = marker(c, a)
            yield Work(f"blind-{c}-{a}", dest, (*cmd, SCRIPT.name, c, a), tuple(deps))
            deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["write"]:
            write()
        else:
            run(*sys.argv[1:])
