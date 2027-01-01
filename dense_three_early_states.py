"""Capture all thirteen preceding FFN products on the same independent student."""

import os
import subprocess
from functools import cache
from pathlib import Path

import dense_three_narrow_cpu as pilot
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit = pilot.fit
screen = fit.screen
cap, guard = screen.cap, screen.guard
ROOT = fit.ROOT / "preceding"
BUILD, EXE, READY = ROOT / "build.json", ROOT / "observe", ROOT / "calibration.json"
WIDTHS = (5888, 4096, 4096, 4608, 5632, 5376, 5632, 6144, 5632, 5632, 5376, 5120, 4864)
STRIDE = 4 * (sum(WIDTHS) + 1)
N = 288
REPEATS = pilot.bridge.d.source.repeats(N)


def program():
    code = pilot.runner.program(pilot.runner.CPU)
    widths = ", ".join(map(str, WIDTHS))
    changes = [
        (
            "    int stage=0;",
            f"""
    int observed=0;
    size_t used=0;
    std::array<float,{sum(WIDTHS)}> states;
    int stage=0;""",
        ),
        (
            "    if(ask) return read || write || address || query || norm || gate || up;",
            """    const bool early=head.observed<13 && t->name=="ffn_swiglu-"+std::to_string(head.observed);
    if(ask) return early || read || write || address || query || norm || gate || up;
    if(early) {
        constexpr int dims[]={"""
            + widths
            + """};
        const size_t n=dims[head.observed++];
        check(t->type==GGML_TYPE_F32 && size_t(t->ne[0])==n &&
              ggml_is_contiguous(t) && size_t(ggml_nelements(t))>=n &&
              head.used+n<=head.states.size(),"Bad earlier FFN");
        float *out=head.states.data()+head.used;
        ggml_backend_tensor_get(t,out,(ggml_nelements(t)-n)*sizeof(float),n*sizeof(float));
        for(size_t k=0;k<n;++k) check(std::isfinite(out[k]),"Bad hidden value");
        head.used+=n;
        return true;
    }""",
        ),
    ]
    for old, new in changes:
        if code.count(old) != 1:
            raise ValueError("Unexpected measurement site")
        code = code.replace(old, new)
    start = code.index("        std::vector<llama_token> reply;")
    stop = code.index('        check(bool(raw), "Write failed");', start)
    return (
        code[:start]
        + """
        bridge.observed=0; bridge.used=0;
        bridge.stage=0; bridge.slot=-2; bridge.initial=true; bridge.seen=0;
        check(!use && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE,batch)==0 &&
              bridge.observed==13 && bridge.used==bridge.states.size() && bridge.stage==2,
              "Incomplete capture");
        raw.write(reinterpret_cast<const char*>(bridge.states.data()),sizeof(bridge.states));
        raw.write(reinterpret_cast<const char*>(&bridge.value),sizeof(float));
"""
        + code[stop:]
    )


@cache
def native():
    z = isolated(pilot.runner.prior.base.fresh.logic.native)
    z.ROOT, z.EXE, z.BUILD, z.SCRIPT, z.program = ROOT, EXE, BUILD, SCRIPT, program
    check = z.built
    z.built = lambda file=BUILD: check(file)
    return z


def reasoning():
    qs = cap.data.questions(cap.data.TRAIN)
    views = ("familiar", "words", "structure")
    kinds = cap.data.panel.FAMILIES
    selected = []
    for i, q in enumerate(qs):
        _, view, kind, num = q.group.split("-")
        if int(num) < 4 and view == views[(kinds.index(kind) + int(num)) % 3]:
            selected.append((i, q))
    if len(selected) != 192 or len({q.group for i, q in selected}) != 16:
        raise ValueError("Bad reasoning partition")
    return selected


def positions():
    starts = list(range(0, 32, 8))
    seq = screen.commands.offsets(screen.commands.p.checked())
    suffix = [r[0] for r in seq if r[3] and r[0] < 12]
    result = []
    for i in range(12):
        result.extend(i * 32 + k for k in starts)
        ids = [384 + j for j, h in enumerate(suffix) if h == i]
        if len(ids) != 62:
            raise ValueError("Changed command prefix counts")
        result.extend(ids[k] for k in (0, 15, 31, 46))
    return result


@cache
def inputs():
    qs = cap.data.checked()[cap.data.TRAIN]
    tools = guard.inputs()
    indices = positions()
    seq = [qs[i] for i, _ in reasoning()] + [tools[i] for i in indices]
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or not all(4 < len(s) < 488 for s in seq)
    ):
        raise ValueError("Unexpected early input set")
    return [[0, 0, *s] for s in seq]


def config():
    return {
        "script": checksum(SCRIPT),
        "inputs": digest(inputs()),
        "selection": [read(p)["digest"] for p in (guard.READY, cap.data.READY)],
        "original": read(fit.READY)["digest"],
        "engine": native().built(),
        "source": [
            checksum(k.SCRIPT) for k in (pilot.runner, fit, screen, guard, cap.data)
        ],
    }


def checked(file=READY):
    doc = fit.local.STORE.load(file, config())
    p = READY.with_suffix(".bin")
    if p.stat().st_size != STRIDE * (N + len(REPEATS)) + pilot.bridge.STATS.size or doc[
        "file"
    ] != checksum(p):
        raise ValueError("Changed capture")
    with p.open("rb") as stream:

        def record(i):
            stream.seek(STRIDE * i)
            return stream.read(STRIDE)

        if any(record(i) != record(j) for j, i in enumerate(REPEATS, N)):
            raise ValueError("Non-repeating block activations")
        stream.seek(-pilot.bridge.STATS.size, 2)
        seconds, kib = pilot.bridge.STATS.unpack(stream.read())
        if not 0 < seconds < 7200 or not 0 < kib < 128 * 2**20:
            raise ValueError("Invalid runtime")
    return p


def run():
    if READY.exists():
        return checked()
    cfg = config()
    ref = fit.checked()["files"][fit.BASE]
    files = fit.parent()
    seq = inputs()
    seq = seq + [seq[i] for i in REPEATS]
    payload = (
        str(len(seq))
        + "\n"
        + "".join(" ".join(map(str, [len(q), *q])) + "\n" for q in seq)
    )
    lib = pilot.bridge.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "LD_LIBRARY_PATH": str(lib)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    tmp = READY.with_suffix(".partial")
    verify = fit.local.cut.depth.tr.r.t.a.verify
    verify(ref, files)
    with READY.with_suffix(".log").open("wb") as log:
        subprocess.run(
            [EXE, *files, tmp, "4", fit.head(fit.BASE)],
            env=env,
            text=True,
            input=payload,
            stderr=log,
            check=True,
        )
    verify(ref, files)
    if checksum(fit.head(fit.BASE)) != fit.checked()["heads"][0]:
        raise ValueError("Changed comparison head")
    dest = tmp.replace(READY.with_suffix(".bin"))
    fit.local.STORE.save(READY, cfg, {"file": checksum(dest)}, checked)
    print("Verified CPU hidden products", N, len(WIDTHS), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "early-products-build",
        BUILD,
        ("flock", ".local/early-products.lock", "python3", "-B", SCRIPT.name, "build"),
        (fit.READY, pilot.runner.native(pilot.runner.CPU).BUILD),
    )
    yield Work(
        "early-products-capture",
        READY,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "run"),
        (BUILD, cap.data.READY, guard.READY, pilot.READY),
    )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native().build()
            native().built()
            print("Verified CPU product reader", flush=True)
        elif sys.argv[1:] == ["run"]:
            run()
        else:
            raise ValueError("Unknown task")
