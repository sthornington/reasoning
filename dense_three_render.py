"""Distinguish gate recalibration in stored weights from a schema-aware decoder."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_subset_route as route
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from width_study import read

SCRIPT = Path(__file__)
trial, export, plan, runner = route.trial, route.export, route.plan, route.runner
ROOT = plan.ROOT / "schema"
MODELS = ("joint64", "single64", "joint32", "single32")
BASE, WEIGHT, FORMAT, BOTH, RESET = ORDER = (
    "replay",
    "weight",
    "format",
    "both",
    "restore",
)
SCALE = 2.0
ROW = struct.Struct("<8448f")
OFFSET = export.reader.POLICY + 12 + 4 * 2816 * 4 + 20 * ROW.size
READY = ROOT / "row.json"
HEAD = ROOT / "controller.head"


def program(kind):
    if kind not in (runner.TOOLS, runner.LOGIC):
        raise ValueError("Unknown decoder")
    src = runner.program(kind)
    for before, after in (
        (
            "        std::vector<llama_token> reply;",
            """        std::vector<llama_token> reply;
        // The model selects the route, verdict and both supporting spans.
        // Only the fixed field order and termination come from the local schema.
        bool render=false;
        int fields[10]={0,1032,0,0,0,1032,0,0,0,2};""",
        ),
        (
            "            best=bridge.choose(p,best);",
            """            best=bridge.choose(p,best);
            if(step==0 && bridge.slot==2 && bridge.decision[24]>=0.7f &&
               (best==57445 || best==14089)) {
                size_t c=bridge.pick(0),v=bridge.pick(4);
                if(c+2<bridge.history.size() && v+2<bridge.history.size()) {
                    render=true;
                    for(int k=0;k<3;++k) {
                        fields[2+k]=bridge.history[c+k];
                        fields[6+k]=bridge.history[v+k];
                    }
                }
            } else if(render && step>0 && step<10) best=fields[step];""",
        ),
        (
            "// A fixed output vocabulary for the local task. Every decision about which\n// coordinate to emit is learned, including the first token and termination.",
            "// Schema rendering applies only to an activated answer route.",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Unexpected decoder layout")
        src = src.replace(before, after)
    return src


backend = isolated(runner.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT / "native", program
native = backend.native(runner.TOOLS)


def install(raw):
    if (
        len(raw) != export.reader.SIZE
        or struct.unpack_from("<iff", raw, export.reader.POLICY)
        != (46, struct.unpack("<f", struct.pack("<f", 0.35))[0], 48.0)
        or struct.unpack_from("<ii", raw, OFFSET + ROW.size) != (5, 0)
    ):
        raise ValueError("Unexpected gate or projection offsets")
    w = ROW.unpack_from(raw, OFFSET)
    if not all(map(math.isfinite, w)) or not any(w):
        raise ValueError("Invalid detection row")
    return raw[:OFFSET] + ROW.pack(*(v * SCALE for v in w)) + raw[OFFSET + ROW.size :]


def config():
    return {
        "program": checksum(SCRIPT),
        "original": checksum(export.head(plan.BASE)),
        "scale": SCALE,
        "diagnosis": [read(route.marker(c))["digest"] for c in MODELS],
    }


@cache
def weights(file=READY):
    doc = plan.STORE.load(file, config())
    if doc != checksum(HEAD) or HEAD.read_bytes() != install(
        export.head(plan.BASE).read_bytes()
    ):
        raise ValueError("Unregistered weight changes")
    return doc


def write():
    if READY.is_file():
        return weights()
    ROOT.mkdir(parents=True, exist_ok=True)
    HEAD.write_bytes(install(export.head(plan.BASE).read_bytes()))
    plan.STORE.save(READY, config(), checksum(HEAD), weights)


def head(a):
    if a not in ORDER:
        raise ValueError("Invalid reader")
    return HEAD if a in (WEIGHT, BOTH) else export.head(plan.BASE)


def binary(a):
    return native if a in (FORMAT, BOTH) else trial.native[trial.GPU]


def marker(c, a):
    if c not in MODELS or a not in ORDER:
        raise ValueError("Invalid deployment")
    return ROOT / c / (a + ".json")


def spec(c, a):
    weights()
    return {
        "driver": checksum(SCRIPT),
        "body": export.engine().deployment(c)[1],
        "model": c,
        "arm": a,
        "head": checksum(head(a)),
        "native": binary(a).built(),
        "previous": read(trial.marker(trial.GPU, c))["digest"],
        "trial": checksum(trial.SCRIPT),
        "diagnostic": read(route.marker(c))["digest"],
    }


def verify(a, data, old):
    if len(data) != len(old):
        raise ValueError("Missing responses")
    if a in (BASE, RESET):
        if data != old:
            raise ValueError("Changed baseline or failed restoration")
    elif a in (FORMAT, BOTH):
        for (ids, _), (prev, _) in zip(data, old, strict=True):
            if ids[0] != prev[0] or (
                ids != prev
                and (
                    ids[0] not in (57445, 14089)
                    or len(ids) > 10
                    or (
                        len(ids) == 10
                        and (ids[1] != 1032 or ids[5] != 1032 or ids[9] != 2)
                    )
                )
            ):
                raise ValueError("Changed initial decision or unapproved output")


@cache
def checked(c, a, file=None):
    path = marker(c, a)
    if plan.STORE.load(file or path, spec(c, a)) != trial.hashes(path):
        raise ValueError("Mismatched run")
    if (
        path.with_suffix(".ids").read_bytes()
        != trial.marker(trial.GPU, c).with_suffix(".ids").read_bytes()
    ):
        raise ValueError("Changed histories")
    _, data, sec, rss = trial.stage.collect(path.with_suffix(".bin"), 960)
    old = checked(c, WEIGHT)[0] if a == BOTH else trial.checked(trial.GPU, c)[0]
    verify(a, data, old)
    return data, sec, rss


def run(c, a):
    path = marker(c, a)
    if path.is_file():
        return checked(c, a)
    cfg = spec(c, a)
    path.parent.mkdir(parents=True, exist_ok=True)
    seq = trial.cases(trial.GPU)
    seq = seq + [seq[i] for i in trial.stage.b.d.source.repeats(len(seq))]
    with export.engine().active(c) as files:
        prepare_student([SCRIPT.name])
        tmp, _ = trial.prior.parent.prior.h.s.old.t.t.execute(
            11, files, seq, binary(a).EXE, path, head(a)
        )
    Path(str(tmp) + ".ids").replace(path.with_suffix(".ids"))
    tmp.replace(path.with_suffix(".bin"))
    plan.STORE.save(path, cfg, trial.hashes(path), lambda p: checked(c, a, p))
    print("Verified independent controller and rendering", c, a, flush=True)


def jobs():
    from campaign import Work

    build = next(runner.jobs())
    yield replace(
        build,
        key="schema-build",
        marker=native.BUILD,
        command=(*build.command[:-2], SCRIPT.name, "build"),
    )
    yield Work(
        "schema-scale",
        READY,
        ("flock", ".local/subsets.lock", "python3", "-B", SCRIPT.name, "write"),
        tuple(route.marker(c) for c in MODELS),
    )
    original = trial.prior.job()
    for c in MODELS:
        deps = [native.BUILD, READY, route.marker(plan.RESET)]
        for a in ORDER:
            dest = marker(c, a)
            yield replace(
                original,
                key=f"schema-{c}-{a}",
                marker=dest,
                requires=tuple(deps),
                command=(*original.command[:-2], SCRIPT.name, c, a),
            )
            deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native.build()
            native.built()
        elif sys.argv[1:] == ["write"]:
            write()
        else:
            run(*sys.argv[1:])
