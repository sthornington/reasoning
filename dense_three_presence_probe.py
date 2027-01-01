"""Probe counterfactual source choices from pooled month and observation evidence."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_presence_trial as trial
from binding_portable import checksum
from skills_probe import digest

e, t, d = trial.edit, trial.t, trial.edit.d
ROOT = trial.ROOT
SCRIPT = Path(__file__)
EXE = ROOT / "observe"
BUILD = ROOT / "observer.json"
READY = ROOT / "scores.json"
N = 2 * d.EXAM
POINT = struct.Struct("<2f5i")
REPEAT = tuple(range(1, N, 17))


def program():
    code = trial.program(t.MAIN)
    a = code.index("            best=bridge.choose(p,best);")
    b = code.index("        check(bool(raw)", a)
    return (
        code[:a]
        + """
            check(step==0 && bridge.mode==6,"Wrong measurement mode");
            const float scores[]={bridge.margin(2),bridge.margin(4)};
            const int32_t ids[]={int(bridge.pick(2)),int(bridge.pick(4)),bridge.slot,
                                  int(bridge.decision[24]>=0.7f),bridge.choose(p,best)};
            raw.write(reinterpret_cast<const char*>(scores),sizeof(scores));
            raw.write(reinterpret_cast<const char*>(ids),sizeof(ids));
            break;
        }
"""
        + code[b:]
    )


def spec():
    return {
        "script": checksum(SCRIPT),
        "source": digest(program()),
        "parent": trial.stage().built(),
    }


def built(file=BUILD):
    doc = t.j.c.load(file, spec())
    if checksum(EXE) != doc["sha"] or EXE.with_suffix(".cpp").read_text() != program():
        raise ValueError("Different observation executable")
    return doc


def build():
    if BUILD.exists():
        return built()
    cfg = spec()
    src = EXE.with_suffix(".cpp")
    src.write_text(program())
    t.b.d.source.f.d.h.stage().z.RUNNER.build(src, EXE)
    t.j.c.save(BUILD, cfg, {"sha": checksum(EXE)}, built)


@cache
def inputs():
    return trial.prev.inputs()[:N]


def config():
    return {
        "observer": built(),
        "file": e.checked()["files"][e.VOTE],
        "prompts": digest(inputs()),
        "model": t.base.word.deployment(t.base.word.PLUS)[1],
    }


def parse(raw, seq, repeat):
    count = len(seq) + len(repeat)
    if len(raw) != count * POINT.size + t.b.STATS.size:
        raise ValueError("Bad trace length")
    rows = []
    for i, k in enumerate([*range(len(seq)), *repeat]):
        a, b, u, v, slot, gate, first = POINT.unpack_from(raw, POINT.size * i)
        if (
            not math.isfinite(a)
            or not math.isfinite(b)
            or not 0 <= u < len(seq[k])
            or not 0 <= v < len(seq[k])
            or not -1 <= slot < 23
            or gate not in (0, 1)
            or not 0 <= first < 131072
        ):
            raise ValueError("Invalid location or score")
        for val, pos in ((a, u), (b, v)):
            if (val >= 0) != (pos != len(seq[k]) - 1):
                raise ValueError("Margin is inconsistent with winning position")
        rows.append((a, b, u, v, slot, gate, first))
    sec, kib = t.b.STATS.unpack(raw[count * POINT.size :])
    if (
        not 0 < sec < 7200
        or not 1 < kib < 128 * 2**20
        or rows[len(seq) :] != [rows[i] for i in repeat]
    ):
        raise ValueError("Changed repeated measurement")
    return rows[: len(seq)]


def checked(file=READY):
    doc = t.j.c.load(file, config())
    path = READY.with_suffix(".bin")
    if checksum(path) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed measurement")
    return parse(path.read_bytes(), inputs(), REPEAT)


def run():
    if READY.exists():
        return checked()
    cfg = config()
    n, ref, files, _ = t.base.word.deployment(t.base.word.PLUS)
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.t.execute(
        n, files, seq + [seq[i] for i in REPEAT], EXE, READY, e.path(e.VOTE)
    )
    verify(ref, files)
    doc = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(READY.with_suffix(".bin"))
    t.j.c.save(READY, cfg, doc, checked)
    print("Verified held opening probes", N, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "three-presence-probe-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (trial.BUILD,),
    )
    yield Work(
        "three-presence-probe",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name, "probe"),
        (BUILD, e.READY, d.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        elif sys.argv[1] == "probe":
            run()
        else:
            raise ValueError("Invalid probe")
