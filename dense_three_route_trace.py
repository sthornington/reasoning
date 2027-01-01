"""Record source, decision and stop margins on disjoint action histories."""

import struct
import sys
from functools import cache
from pathlib import Path

import dense_scale_command_trace as commands
import dense_three_finish_trial as trial
import dense_three_route as probe
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, d, t, b, j = trial.f, probe.d, trial.t, trial.b, trial.j
ROOT = probe.ROOT / "traces"
BUILD = ROOT / "build.json"
SCRIPT = Path(__file__)
WORDS = tuple(probe.states.WORDS[s][0] for s in commands.p.TAGS)
N = 1884
DUP = tuple(range(0, N, 48))
EXTRA = struct.Struct("<9f")
STRIDE = 4 * d.FEATURES + EXTRA.size


def program(n):
    text = d.program(n)
    line = "        float data[]={bridge.rms,p[2],other};"
    if text.count(line) != 1 or len(set(WORDS)) != 4:
        raise ValueError("Unrecognized action capture")
    logits = ",".join(f"p[{v}]" for v in WORDS)
    return text.replace(
        line,
        "        const int top = std::max_element(p,p+vocab)-p;\n"
        "        float data[]={bridge.rms,p[2],other,"
        + logits
        + ",float(top),p[top]};",
    )


@cache
def native():
    z = trial.isolate(d)
    z.ROOT, z.BUILD, z.SCRIPT, z.program = ROOT, BUILD, SCRIPT, program
    # The original built() binds its default argument at definition time.
    original = z.built
    z.built = lambda file=BUILD: original(file)
    return z


@cache
def inputs():
    seq = [s for s, _ in probe.states.checked()]
    data, full = commands.manifest()
    if len(seq) != 2 * probe.N or seq[: probe.N] != d.inputs()[probe.BOUND : d.GUARDS]:
        raise ValueError("Bad opening partition")
    for term, row in zip(data, full, strict=True):
        if term[3] == 0:
            if row != seq[term[6]]:
                raise ValueError("Wrong command membership")
        else:
            seq.append(row)
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or max(map(len, seq)) >= 488
        or len(seq) + len(DUP) > 2200
    ):
        raise ValueError("Unexpected evidence histories")
    return seq


def marker(key):
    if key not in f.CUTS:
        raise ValueError("Wrong depth")
    return ROOT / (key + ".json")


def config(key):
    _, ref, _, v = f.deployment(key, f.TWICE)
    return {
        "driver": checksum(SCRIPT),
        "native": native().built(),
        "probe": read(probe.READY)["digest"],
        "commands": read(commands.p.READY)["digest"],
        "positions": digest(commands.manifest()[0]),
        "prefixes": digest(inputs()),
        "model": ref,
        "restore": read(trial.marker(key, f.RESET))["digest"],
        "vector": b.checked_files()["vectors"][v],
    }


def checked(key, file=None):
    path = marker(key)
    doc = j.c.load(file or path, config(key))
    raw = path.with_suffix(".bin")
    if (
        checksum(raw) != doc["sha"]
        or not 0 < doc["seconds"] < 1800
        or raw.stat().st_size != STRIDE * (N + len(DUP)) + b.STATS.size
    ):
        raise ValueError("Damaged capture")
    with raw.open("rb") as h, d.checked(key).open("rb") as prior:
        prior.seek(probe.BOUND * (d.FEATURES + 3) * 4)
        for i in range(probe.N):
            # The stopping edit is downstream of this site. Require the same
            # hidden vector before accepting any interpretation of logit shifts.
            if h.read(d.FEATURES * 4) != prior.read(d.FEATURES * 4):
                raise ValueError("Last-layer input changed")
            h.seek(EXTRA.size, 1)
            prior.seek(12, 1)
        for i, k in enumerate(DUP, N):
            h.seek(i * STRIDE)
            a = h.read(STRIDE)
            h.seek(k * STRIDE)
            if a != h.read(STRIDE):
                raise ValueError("Changed repeated activation")
    return raw


def run(key):
    path = marker(key)
    if path.exists():
        return checked(key)
    cfg = config(key)
    n, ref, files, v = f.deployment(key, f.TWICE)
    seq = inputs()
    verify = trial.c.tr.r.t.a.verify
    verify(ref, files)
    tmp, sec = t.execute(
        n, files, seq + [seq[i] for i in DUP], native().binary(n), path, b.vector(v)
    )
    verify(ref, files)
    doc = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda p: checked(key, p))
    print("Verified evidence traces", key, len(seq), round(sec, 1), flush=True)


def jobs():
    from campaign import Work

    yield probe.job()
    yield Work(
        "route-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (probe.READY, d.BUILD),
    )
    for key in f.CUTS:
        yield Work(
            "route-capture-" + key,
            marker(key),
            (*j.c.d.job().command[:-2], SCRIPT.name, key),
            (BUILD, trial.marker(key, f.RESET), commands.p.READY),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native().build()
        else:
            run(sys.argv[1])
