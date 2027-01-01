"""Match the final feed-forward input and residual on disjoint training prefixes."""

import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_gap_trial as trial
import dense_three_tail_states as states
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
cut = trial.cut
t = trial.control.t
guard = cut.fit.parent.writer.guard
ROOT = cut.ROOT / "paired"
ARMS = (cut.FULL, cut.CUT)
SPLITS = (576, 1152, 564)
N = sum(SPLITS)
REPEATS = t.b.d.source.repeats(N)
D, W = 8448, 2816
STRIDE = (D + W + 1) * 4


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected paired source")
    return ROOT / (arm + ".json")


@cache
def inputs():
    stock = trial.budget.fit.teacher.stock
    start = states.data.inputs().checked()
    chosen = states.select(states.data.questions())
    parts = ([start[i] for i in chosen], states.inputs(), guard.inputs()[::2])
    seq = [a for part in parts for a in part]
    seen = set(map(tuple, seq))
    if tuple(map(len, parts)) != SPLITS or len(seen) != N or max(map(len, seq)) >= 488:
        raise ValueError("Unbalanced prefix sample")
    for panel in (
        trial.first.data.trial.stage(trial.first.PANEL).cases.checked(),
        stock.checked(),
        trial.guard.logic.inputs(),
    ):
        if seen.intersection(map(tuple, panel)):
            raise ValueError("Test inputs in training states")
    return seq


def program(arm):
    marker(arm)
    code = trial.control.logic.compact.x.program(t.MAIN)

    def change(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError("Changed state recorder template")
        code = code.replace(old, new)

    change("rows<=1440", f"rows<={N + len(REPEATS)}")
    if arm == cut.CUT:
        for old, new in (
            ("llama_model_n_layer(model) == 19", "llama_model_n_layer(model) == 15"),
            ('"l_out-18"', '"l_out-14"'),
            ('"ffn_swiglu-18"', '"ffn_swiglu-14"'),
        ):
            change(old, new)
    change(
        "    int stage=0;",
        """
    std::array<float,8448> feature{};
    std::array<float,width> residual{};
    int stage=0;""",
    )
    change(
        "decision=project(v.data(),queries);",
        "feature=v; decision=project(v.data(),queries);",
    )
    change(
        "ggml_backend_tensor_get(t,r.data(),0,sizeof(r));",
        "ggml_backend_tensor_get(t,r.data(),0,sizeof(r)); b.residual=r;",
    )
    a = code.index("        std::vector<llama_token> reply;")
    b = code.index("        check(bool(raw)", a)
    return (
        code[:a]
        + """
        bridge.stage=0; bridge.slot=-2;
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0 &&
              bridge.stage==2 && bridge.slot!=-2,"Missing final states");
        for(auto v:bridge.feature) check(std::isfinite(v),"Bad final features");
        for(auto v:bridge.residual) check(std::isfinite(v),"Bad residual");
        raw.write(reinterpret_cast<const char*>(&bridge.value),sizeof(float));
        raw.write(reinterpret_cast<const char*>(bridge.feature.data()),sizeof(bridge.feature));
        raw.write(reinterpret_cast<const char*>(bridge.residual.data()),sizeof(bridge.residual));
"""
        + code[b:]
    )


@cache
def native(arm):
    marker(arm)
    z = isolated(trial.control.logic.native)
    z.ROOT, z.SCRIPT = ROOT, SCRIPT
    z.BUILD, z.EXE = ROOT / (arm + "-build.json"), ROOT / (arm + "-read")
    z.program = lambda: program(arm)
    built = z.built
    z.built = lambda file=z.BUILD: built(file)
    return z


def config(arm):
    return {
        "script": checksum(SCRIPT),
        "native": native(arm).built(),
        "files": read(cut.READY)["digest"],
        "arm": arm,
        "model": cut.deployment(arm)[1],
        "inputs": digest(inputs()),
        "head": checksum(cut.head(arm)),
        "groups": list(SPLITS),
    }


def validate(path):
    if path.stat().st_size != STRIDE * (N + len(REPEATS)) + t.b.STATS.size:
        raise ValueError("Unexpected paired state size")
    with path.open("rb") as f:

        def at(i, n=STRIDE):
            f.seek(i * STRIDE)
            return f.read(n)

        if any(at(i) != at(j) for i, j in enumerate(REPEATS, N)):
            raise ValueError("Inconsistent state replay")
        f.seek(-t.b.STATS.size, 2)
        sec, rss = t.b.STATS.unpack(f.read())
        if not 0 < sec < 7200 or not 1 < rss < 128 * 2**20:
            raise ValueError("Missing runtime")
        return [struct.unpack("<f", at(i, 4))[0] for i in range(N)]


@cache
def checked(arm, file=None):
    p = marker(arm)
    doc = cut.parent.STORE.load(file or p, config(arm))
    data = p.with_suffix(".bin")
    if doc["sha"] != checksum(data) or not 0 < doc["seconds"] < 7200:
        raise ValueError("Corrupt states")
    sig = validate(data)
    if arm == cut.CUT and sig != validate(checked(cut.FULL)):
        raise ValueError("Different upstream comparison")
    return data


def run(arm):
    dest = marker(arm)
    if dest.exists():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, _ = cut.deployment(arm)
    verify = cut.depth.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.t.execute(
        n, files, seq + [seq[i] for i in REPEATS], native(arm).EXE, dest, cut.head(arm)
    )
    verify(ref, files)
    validate(tmp)
    tmp.replace(dest.with_suffix(".bin"))
    doc = {"sha": checksum(dest.with_suffix(".bin")), "seconds": sec}
    cut.parent.STORE.save(dest, cfg, doc, lambda file: checked(arm, file))
    print("Verified final block states", arm, N, flush=True)


def jobs():
    from campaign import Work

    for arm in ARMS:
        yield Work(
            "late-build-" + arm,
            native(arm).BUILD,
            (
                "flock",
                ".local/budget-export.lock",
                "python3",
                "-B",
                SCRIPT.name,
                "build",
                arm,
            ),
            (cut.READY,),
        )
        deps = (
            cut.READY,
            states.READY,
            guard.READY,
            native(arm).BUILD,
            trial.marker(trial.PILOT, cut.RESET),
        )
        if arm == cut.CUT:
            deps += (marker(cut.FULL),)
        yield Work(
            "late-record-" + arm,
            marker(arm),
            (*cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, "record", arm),
            deps,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        cmd, arm = sys.argv[1:]
        if cmd == "build":
            native(arm).build()
            native(arm).built()
            print("Verified paired recorder", arm)
        elif cmd == "record":
            run(arm)
        else:
            raise ValueError("Expected build or capture")
