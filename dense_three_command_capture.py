"""Remeasure the tool head's input after pruning using independent synthetic histories."""

import array
import math
import sys
from functools import cache
from pathlib import Path
from random import Random

import dense_three_blend_capture as single
import dense_three_command_probe as probe
import dense_three_compare_fit as source
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest

SCRIPT = Path(__file__)
ROOT = probe.ROOT / "queries"
tr = source.f.tr
fit, t = probe.fit, probe.t
W = source.D
N = tr.N + 384
STRIDE = W * 4
REPEATS = tuple(range(1, N, 43))


def program(kind):
    if kind != probe.runner.LOGIC:
        raise ValueError("Expected training histories")
    code = probe.runner.program(kind)
    start = code.index("            best=bridge.choose(p,best);")
    end = code.index("        check(bool(raw)", start)
    code = (
        code[:start]
        + """
            check(step==0 && bridge.mode==4,"Wrong measurement position");
            raw.write(reinterpret_cast<const char*>(bridge.state.data()),sizeof(bridge.state));
            break;
        }
"""
        + code[end:]
    )
    for before, after in (
        ("    int slot=-2;", "    int slot=-2; std::array<float,8448> state;"),
        (
            "            decision=project(v.data(),queries);",
            "            decision=project(v.data(),queries); state=v;",
        ),
    ):
        if code.count(before) != 1:
            raise ValueError("Changed query readout")
        code = code.replace(before, after)
    return code


backend = isolated(probe.runner.base.base)
backend.ROOT, backend.SCRIPT, backend.program = ROOT, SCRIPT, program
native = backend.native(probe.runner.LOGIC)


def marker(c):
    if c not in fit.cap.CUTS:
        raise ValueError("Unknown model")
    return ROOT / (c + ".json")


@cache
def inputs():
    guard = Random(8241)
    seq = [
        *tr.inputs(),
        *guard.sample(single.inputs(), 192),
        *guard.sample(fit.cap.inputs(fit.cap.FIRST), 192),
    ]
    keys = set(map(tuple, seq))
    if (
        len(seq) != N
        or len(keys) != N
        or N + len(REPEATS) > 2400
        or any(not 4 < len(r) < 488 for r in seq)
    ):
        raise ValueError("Wrong calibration input")
    z = probe.tools.stage(fit.cap.CUTS[0])
    held = [
        row
        for k, b in z.s.PANELS
        for row in z.collect(z.batches(fit.BASE, k, 0), len(b.panel()))[0]
    ]
    if len(held) != 240:
        raise ValueError("Incomplete evidence panel")
    for panel in (probe.study.fresh.checked(), probe.study.words.data.checked(), held):
        if not keys.isdisjoint(map(tuple, panel)):
            raise ValueError("Training and evaluation prompts overlap")
    return [[0, 0, *s] for s in seq]


def config(c):
    return {
        "script": checksum(SCRIPT),
        "native": native.built(),
        "cut": c,
        "head": checksum(fit.head(c, fit.ROUTE)),
        "requests": digest(inputs()),
        "model": fit.cap.export.checked()["files"][c],
        "training": checksum(tr.SCRIPT),
        "commands": checksum(tr.commands.SCRIPT),
    }


def checked(c, file=None):
    p = marker(c)
    doc = t.j.c.load(file or p, config(c))
    raw = p.with_suffix(".bin")
    if doc["sha"] != checksum(raw) or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed calibration")
    with raw.open("rb") as f:
        originals = {}
        for i in range(N + len(REPEATS)):
            payload = f.read(STRIDE)
            if len(payload) != STRIDE:
                raise ValueError("Incomplete states")
            if i >= N:
                if payload != originals[REPEATS[i - N]]:
                    raise ValueError("Different repeated activation")
            elif i in REPEATS:
                originals[i] = payload
            norm = math.hypot(*array.array("f", payload))
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("Invalid state")
        sec, kib = t.b.STATS.unpack(f.read())
        if not 0 < sec < 7200 or not 1 < kib < 128 * 2**20:
            raise ValueError("Invalid timing")
    return raw


def run(c):
    fit.checked(c)
    dest = marker(c)
    if dest.exists():
        return checked(c)
    cfg = config(c)
    seq = inputs()
    with probe.study.physical.engine().active(c) as files:
        n, ref, paths, _ = probe.study.physical.engine().deployment(c)
        verify = t.t.c.tr.r.t.a.verify
        verify(ref, files)
        prepare_student([SCRIPT.name])
        tmp, sec = t.t.execute(
            n,
            paths,
            seq + [seq[i] for i in REPEATS],
            native.EXE,
            dest,
            fit.head(c, fit.ROUTE),
        )
        verify(ref, files)
    tmp.replace(dest.with_suffix(".bin"))
    Path(str(tmp) + ".trace").replace(dest.with_suffix(".trace"))
    t.j.c.save(
        dest,
        cfg,
        {"sha": checksum(dest.with_suffix(".bin")), "seconds": sec},
        lambda f: checked(c, f),
    )
    print("Verified command training inputs", c, len(seq), flush=True)


def build_job():
    from campaign import Work

    return Work(
        "commands-capture-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (probe.native.BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "commands-capture-" + c,
        marker(c),
        (*fit.cap.twin.job(fit.cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c),
        (
            native.BUILD,
            probe.marker(c, fit.RESET),
            single.marker(c),
            tr.marker(source.f.gate.KEY),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
            print("Verified query capture program")
        else:
            run(sys.argv[1])
