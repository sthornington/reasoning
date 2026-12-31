"""Swap eight count contributions inside the final SwiGLU in a native GGUF run."""

import math
import sys
from pathlib import Path

import dense_count_cross_trial as trial
from binding_portable import checksum
from width_study import read

p, h, fit = trial.p, trial.h, trial.fit
ROOT = h.ROOT / "exchange"
EXE = ROOT / "swap"
CPP = ROOT / "swap.cpp"
BUILT = ROOT / "compile.json"
N = 768
SAMPLE = tuple(range(0, N, 48))
SCRIPT = Path(__file__)
MEMBERS = """
    std::array<int,8> slots{};
    std::array<std::array<float,8>,768> products{};
    int example = -1, donor = -1, hits = 0;
"""
HOOK = """
    if (!std::strcmp(t->name, "ffn_swiglu-25")) {
        if (ask) return true;
        check(tap.site==51 && tap.hits++==0 && t->type==GGML_TYPE_F32 &&
              ggml_is_contiguous(t) && ggml_nelements(t)==8448, "Wrong product tap");
        std::array<float,8448> current;
        ggml_backend_tensor_get(t,current.data(),0,sizeof(current));
        for (int i=0;i<8;++i) {
            int k=tap.slots[i];
            check(std::isfinite(current[k]),"Bad product");
            if(tap.example<768) tap.products[tap.example][i]=current[k];
            if(tap.donor>=0) current[k]=tap.products[tap.donor][i];
        }
        if(tap.donor>=0) ggml_backend_tensor_set(t,current.data(),0,sizeof(current));
        return true;
    }
"""
SETUP = """
    for(int &k: state.slots) check(bool(std::cin>>k) && k>=0 && k<8448, "Unexpected channel");
"""
ROW = """
        state.hits=0;
        state.example=j;
        check(bool(std::cin>>state.donor) && state.donor>=-1 && state.donor<768 &&
              (j>=768 || state.donor==-1), "Unexpected donor");
"""


def source():
    code = p.source()
    for before, after in (
        ("constexpr int dim = 3072,", "constexpr int dim = 2816,"),
        (
            "llama_model_n_layer(model) == 26",
            "llama_model_n_layer(model) == 26 && llama_model_n_embd(model)==dim",
        ),
        ("struct Capture {", "struct Capture {" + MEMBERS),
        ("    int s = tap.site;", HOOK + "    int s = tap.site;"),
        ("    Capture state;", "    Capture state;" + SETUP),
        ("count <= 1536", "count == " + str(3 * N + 2 * len(SAMPLE))),
        ("        int n; ", ROW + "        int n; ")
        if "        int n; " in code
        else ("        int n;\n", ROW + "        int n;\n"),
        ("check(p && state.count == 1", "check(p && state.hits==1 && state.count == 1"),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            "",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.values.data()), dim * sizeof(float));",
            "",
        ),
    ):
        if code.count(before) != 1:
            raise ValueError("Missing hook site " + before)
        code = code.replace(before, after)
    return code


def compile_cfg():
    return {
        "code": checksum(SCRIPT),
        "program": h.digest(source()),
        "reference": read(p.BUILD)["digest"],
    }


def built(file=BUILT):
    doc = trial.c.load(file, compile_cfg())
    if CPP.read_text() != source() or checksum(EXE) != doc["hash"]:
        raise ValueError("Changed interaction executable")
    return doc


def build():
    if BUILT.exists():
        return built()
    p.built()
    ROOT.mkdir(exist_ok=True, parents=True)
    CPP.write_text(source())
    trial.c.trace.v.runner.BUILD.build(CPP, EXE)
    trial.c.save(BUILT, compile_cfg(), {"hash": checksum(EXE)}, built)


def marker(a):
    if a not in h.PARENTS:
        raise ValueError("Invalid trial")
    return ROOT / (a + ".json")


def config(a):
    return {
        "executable": built(),
        "code": checksum(SCRIPT),
        "parent": read(trial.marker(a, fit.COUNT))["digest"],
        "fit": read(fit.marker(a))["digest"],
        "original": trial.config(a, fit.COUNT),
        "order": h.digest(list(design())),
    }


def design():
    for j in range(N):
        yield j, -1
    for j in SAMPLE:
        yield j, j
    for key in (1, 2):
        for j in range(N):
            yield j, j ^ key
    for j in SAMPLE:
        yield j, -1


def validate(rows):
    if len(rows) != 3 * N + 2 * len(SAMPLE):
        raise ValueError("Incomplete pairs")
    for z in rows:
        if (
            len(z) != 10
            or not all(math.isfinite(v) for v in z)
            or z[8] not in range(131072)
            or max(z[:4] + z[6:8]) > z[9]
        ):
            raise ValueError("Damaged scores")
    ref = [rows[j] for j in SAMPLE]
    if rows[N : N + len(SAMPLE)] != ref or rows[-len(SAMPLE) :] != ref:
        raise ValueError("Identity or removal failed")
    return rows


def summary(rows, original, cases):
    validate(rows)
    base = list(map(p.winner, rows[:N]))
    prior = list(map(p.winner, original[:N]))
    truth = [h.x.CODES[h.x.LETTERS.index(q["gold"])] for q, _ in cases[:N]]
    stats = {}
    for off, name in ((0, "cross"), (384, "new")):
        idx = range(off, off + 384)
        summary = []
        for j, bit in enumerate((1, 2)):
            block = rows[N + len(SAMPLE) + N * j : N + len(SAMPLE) + N * (j + 1)]
            pred = list(map(p.winner, block))
            if any((truth[i] == truth[i ^ bit]) != (bit == 2) for i in idx):
                raise ValueError("Bad pairing")
            ok = [
                i
                for i in idx
                if base[i] == truth[i] and base[i ^ bit] == truth[i ^ bit]
            ]
            summary.append(
                [
                    len(ok),
                    sum(pred[i] == truth[i ^ bit] for i in ok),
                    sum(pred[i] != base[i] for i in idx),
                    sum(pred[i] == truth[i ^ bit] for i in idx),
                ]
            )
        stats[name] = [sum(prior[i] != base[i] for i in idx), *summary]
    return stats


def checked(a, file=None):
    d = trial.c.load(file or marker(a), config(a))
    old = trial.checked(a, fit.COUNT)["rows"]
    if (
        summary(d["rows"], old, h.cases()) != d["summary"]
        or not 0 < d["seconds"] < 86400
    ):
        raise ValueError("Changed causal result")
    return d


def run(a):
    dest = marker(a)
    if dest.exists():
        return checked(a)
    cfg = config(a)
    old = trial.checked(a, fit.COUNT)["rows"]
    paths = trial.deploy(a, fit.COUNT, verify=True)[0]
    slots = fit.checked(a)["slots"][:8]
    if len(set(slots)) != 8:
        raise ValueError("Bad slots")
    original = h.inputs()
    items = [[donor, len(original[i]), *original[i]] for i, donor in design()]
    # The generic launcher prefixes each row with its length. Here a donor index
    # must precede each ordinary token sequence, so serialize explicitly.
    import os
    import subprocess
    import time

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(trial.c.trace.v.layer_runtime.DEST)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    payload = (
        " ".join(map(str, slots))
        + "\n"
        + str(len(items))
        + "\n"
        + "".join(" ".join(map(str, z)) + "\n" for z in items)
    )
    tmp = dest.with_suffix(".partial")
    log = dest.with_suffix(".log")
    start = time.monotonic()
    with log.open("wb") as f:
        subprocess.run(
            [EXE, *paths, tmp, "4"],
            env=env,
            input=payload,
            stderr=f,
            text=True,
            check=True,
        )
    seconds = time.monotonic() - start
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Missing GPU offload")
    rows = [list(v) for v in p.REC.iter_unpack(tmp.read_bytes())]
    data = {"rows": rows, "seconds": seconds, "summary": summary(rows, old, h.cases())}
    trial.deploy(a, fit.COUNT, verify=True)
    trial.c.save(dest, cfg, data, lambda f: checked(a, f))
    tmp.unlink()
    print("Verified paired channels", a, data["summary"], flush=True)


def jobs(a):
    from campaign import Work

    if a == h.PARENTS[0]:
        yield Work(
            "count-cross-build",
            BUILT,
            ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name, "build"),
            (p.BUILD,),
        )
    yield Work(
        "count-swap-" + a,
        marker(a),
        (*trial.c.d.job().command[:-2], SCRIPT.name, a),
        (trial.marker(a, trial.RESET), BUILT),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
