"""Factorial interventions on the evidence route and controller after physical cuts."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_subset_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from width_study import read

SCRIPT = Path(__file__)
export, plan = trial.export, trial.plan
ROOT = plan.ROOT / "bypass"
ORDER = plan.ORDER
ARMS = ("replay", "gate", "route", "both")
N = trial.panel.TEST * len(ARMS)
TRACE = struct.Struct("<6i2f")
runner = trial.runner


def program(kind):
    if kind != runner.TOOLS:
        raise ValueError("Expected evidence reader")
    src = runner.program(kind)
    for before, after in (
        (
            "    int slot=-2;",
            """    int slot=-2;
    int arm=0, original_slot=-1;
    float original_gate=0;""",
        ),
        (
            "            decision=project(v.data(),queries);",
            """            decision=project(v.data(),queries);
            original_gate=decision[24];
            if(arm&1) decision[24]=1;""",
        ),
        (
            "                slot=source();",
            """                slot=source();
                original_slot=slot;
                if(arm&2) slot=2;""",
        ),
        ("rows>=1 && rows<=1440", "rows==800"),
        (
            "    auto start=std::chrono::steady_clock::now();",
            """    std::ofstream trace(std::string(argv[3])+".route",std::ios::binary);
    auto start=std::chrono::steady_clock::now();""",
        ),
        (
            "        int bytes;",
            """        bridge.arm=j<768 ? j%4 : 0;
        int bytes;""",
        ),
        (
            "            best=bridge.choose(p,best);",
            """            if(step==0) {
                size_t a=bridge.pick(3),b=bridge.pick(4);
                int latent=0;
                if(a+2<bridge.values.size() && b+2<bridge.values.size()) {
                    const auto &v=bridge.values;
                    const float margin=(v[b][0]-v[a][0])+(v[b+2][1]-v[a+2][1]);
                    latent=margin*bridge.decision[23]*bridge.mode>0 ? 57445 : 14089;
                }
                int data[]={bridge.original_slot,int(bridge.selected),int(a),int(b),int(bridge.pick(0)),latent};
                float gate[]={bridge.original_gate,bridge.decision[23]};
                trace.write(reinterpret_cast<const char*>(data),sizeof(data));
                trace.write(reinterpret_cast<const char*>(gate),sizeof(gate));
                check(bool(trace),"Control trace write failed");
            }
            best=bridge.choose(p,best);""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Unrecognized control point " + before[:52])
        src = src.replace(before, after)
    return src


backend = isolated(runner.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT / "native", program
native = backend.native(runner.TOOLS)


def marker(a):
    if a not in ORDER:
        raise ValueError("Bad model")
    return ROOT / (a + ".json")


def config(a):
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(runner.SCRIPT),
        "compiled": native.built(),
        "readout": checksum(export.head(a)),
        "model": export.engine().deployment(a)[1],
        "generation": read(trial.marker(trial.GPU, a))["digest"],
        "export": read(export.READY)["digest"],
        "trial": checksum(trial.SCRIPT),
    }


def expand(items):
    if len(items) != trial.panel.TEST:
        raise ValueError("Wrong prompt count")
    return [x for x in items for _ in ARMS]


def paths(a):
    return [marker(a).with_suffix(s) for s in (".bin", ".ids", ".route")]


def hashes(a):
    return [checksum(p) for p in paths(a)]


def audit(rows, seq):
    data = list(TRACE.iter_unpack(rows))
    repeats = trial.stage.b.d.source.repeats(N)
    if (
        len(data) != N + len(repeats)
        or data[N:] != [data[i] for i in repeats]
        or any(k % 4 for k in repeats)
        or data[:N] != expand(data[:N:4])
    ):
        raise ValueError("Changing route or gate changed pre-intervention states")
    for (slot, q, c, j, k, y, g, s), ids in zip(data[:N:4], seq, strict=True):
        if (
            slot not in range(3)
            or min(q, c, j, k) < 0
            or max(q, c, j, k) >= len(ids)
            or y not in (0, 57445, 14089)
            or not math.isfinite(g)
            or not math.isfinite(s)
        ):
            raise ValueError("Invalid control trace")
    return data[:N:4]


@cache
def checked(a, file=None):
    if plan.STORE.load(file or marker(a), config(a)) != hashes(a):
        raise ValueError("Changed route files")
    base = trial.checked(trial.GPU, a)[0][-trial.panel.TEST :]
    prefix = (
        trial.marker(trial.GPU, a).with_suffix(".ids").read_text().splitlines()[768:960]
    )
    tokens = [list(map(int, x.split())) for x in prefix]
    raw, _, trace = paths(a)
    ids, answers, _, _ = trial.stage.collect(raw, N)
    if ids != expand(tokens) or answers[::4] != base:
        raise ValueError("Replay or prefix mismatch")
    rows = audit(trace.read_bytes(), tokens)
    if a == plan.RESET and (rows, answers) != checked(plan.BASE)[:2]:
        raise ValueError("Failed control rollback")
    return rows, answers, tokens


def run(a):
    if marker(a).is_file():
        return checked(a)
    cfg = config(a)
    seq = expand(trial.cases(trial.GPU)[-trial.panel.TEST :])
    seq += [seq[i] for i in trial.stage.b.d.source.repeats(N)]
    with export.engine().active(a) as files:
        prepare_student([SCRIPT.name])
        tmp, _ = trial.prior.parent.prior.h.s.old.t.t.execute(
            11, files, seq, native.EXE, marker(a), export.head(a)
        )
    for suffix, dest in zip(("", ".ids", ".route"), paths(a), strict=True):
        Path(str(tmp) + suffix).replace(dest)
    plan.STORE.save(marker(a), cfg, hashes(a), lambda p: checked(a, p))
    print("Verified complete route and gate interventions", a, flush=True)


def jobs():
    build = next(runner.jobs())
    yield replace(
        build,
        key="subset-route-build",
        marker=native.BUILD,
        command=(*build.command[:-2], SCRIPT.name, "build"),
    )
    deps = [native.BUILD, trial.marker(trial.GPU, plan.RESET)]
    original = trial.prior.job()
    for a in ORDER:
        yield replace(
            original,
            key="subset-route-" + a,
            marker=marker(a),
            requires=tuple(deps),
            command=(*original.command[:-2], SCRIPT.name, a),
        )
        deps.append(marker(a))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native.build()
            native.built()
        else:
            run(sys.argv[1])
