"""Autonomous generation on unseen comparisons, evidence histories and short questions."""

import sys
from functools import cache
from pathlib import Path

import dense_three_compare_fit as e
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, base = e.c, e.base
f, b, t, j = base.f, base.b, base.t, base.j
MAIN, TOOLS = base.MAIN, base.TOOLS
ROOT = e.ROOT
SCRIPT = Path(__file__)
HEADER = SCRIPT.with_name("dense_three_compare.h")
BUILD = ROOT / "decision.json"
N = c.TRAIN + 384 + 192 + 72 + 384


def program(mode):
    text = base.program(mode)
    for old, new in (
        (base.HEADER.read_text(), HEADER.read_text()),
        (
            'const bool address=!std::strcmp(t->name,head.layer==6 ? "l_out-6" : "l_out-12");',
            'const int address=!std::strcmp(t->name,"l_out-0") ? 1 : (!std::strcmp(t->name,"l_out-12") ? 2 : 0);',
        ),
        ("bridge.scores.clear();", "bridge.scores.clear(); bridge.values.clear();"),
    ):
        if text.count(old) != 1:
            raise ValueError("Changed decoder template")
        text = text.replace(old, new)
    return text


def binary(mode):
    if mode not in (MAIN, TOOLS):
        raise ValueError("Unknown decision mode")
    return ROOT / ("decision-" + mode)


def spec():
    return {
        "driver": checksum(SCRIPT),
        "source": [digest(program(m)) for m in (MAIN, TOOLS)],
        "base": base.built(),
    }


def built(file=BUILD):
    doc = j.c.load(file, spec())
    for mode in (MAIN, TOOLS):
        exe = binary(mode)
        if doc[mode] != checksum(exe) or exe.with_suffix(".cpp").read_text() != program(
            mode
        ):
            raise ValueError("Changed decision binary")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    doc = {}
    for mode in (MAIN, TOOLS):
        exe = binary(mode)
        src = exe.with_suffix(".cpp")
        src.write_text(program(mode))
        b.d.source.f.d.h.stage().z.RUNNER.build(src, exe)
        doc[mode] = checksum(exe)
    j.c.save(BUILD, cfg, doc, built)


@cache
def inputs():
    new = [x for x, _ in c.checked()[c.TRAIN :]]
    actions = [x for x, y in c.s.checked()[384:]]
    old = base.inputs()
    seq = new + actions + old[720::2] + old[72:144] + old[336:720]
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or max(map(len, seq)) >= 488
        or N + len(b.d.source.repeats(N)) > 1440
        or set(map(tuple, seq)) & set(map(tuple, e.trace.training_ids()))
        or [actions[q["index"] - 384] for q in base.prior.commands()] != old[288:336]
    ):
        raise ValueError("Missing or overlapping evaluation prompts")
    return seq


def overlap(items):
    if len(items) != N:
        raise ValueError("Wrong panel")
    return (
        items[768:840]
        + [items[192 + q["index"] - 384] for q in base.prior.commands()]
        + items[840:]
        + items[576:768]
    )


def marker(arm):
    if arm not in e.ORDER:
        raise ValueError("Unknown intervention")
    return ROOT / ("decision-" + arm + ".json")


def config(arm):
    return {
        "runner": built(),
        "model": e.config()["model"],
        "arm": arm,
        "weights": e.checked()["files"][e.BASE if arm == e.RESET else arm],
        "fit": read(e.READY)["digest"],
        "panel": digest(inputs()),
        "restore": read(base.marker(f.RESET))["digest"],
    }


def checked(arm, file=None):
    path = marker(arm)
    doc = j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Damaged generation")
    out = b.parse(raw.read_bytes(), N)
    if arm == e.BASE:
        old = base.checked(f.BASE)[0]
        if overlap(out[0]) != old[72:144] + old[288:720] + old[720::2]:
            raise ValueError("Zero gain changed prior outputs")
    if arm == e.RESET and out[0] != checked(e.BASE)[0]:
        raise ValueError("Restoration changed replies")
    return out


def run(arm):
    path = marker(arm)
    if path.is_file():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, _ = base.word.deployment(base.word.PLUS)
    verify = t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.execute(
        n,
        files,
        seq + [seq[i] for i in b.d.source.repeats(N)],
        binary(MAIN),
        path,
        e.path(arm),
    )
    verify(ref, files)
    record = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, record, lambda file: checked(arm, file))
    print("Verified decisions", arm, N, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "compare-decoder",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (base.BUILD, c.READY),
    )
    deps = [BUILD, e.READY, base.marker(f.RESET)]
    for arm in e.ORDER:
        path = marker(arm)
        yield Work(
            "compare-decide-" + arm,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
