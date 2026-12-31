"""Exchange matched card and suffix states with full-transfer and rollback controls."""

import math
import sys
from pathlib import Path

import dense_context_trial as trace
import dense_count_cross_trial as native
import dense_route_identity_inputs as src
from binding_portable import checksum
from skills_probe import digest
from width_study import read

a, j = src.a, src.a.j
SCRIPT = Path(__file__)
ROOT = src.ROOT
BUILD = ROOT / "build.json"
LAYERS = (0, 2, 8, 14, 20, 24)
DIMS = {j.NARROW: 2816, j.WIDE: 3072}
PARTS = ("prefix", "suffix", "full")
ORDER = (
    "target",
    "other",
    "self",
    *(f"{k}-{m}" for k in LAYERS for m in PARTS),
    "rollback",
)
REPEATS = (0, 13, 28, 42)


def exe(w):
    return ROOT / ("transfer-" + w)


def marker(w):
    if w not in DIMS:
        raise ValueError("Unexpected width")
    return ROOT / (w + ".json")


def source(w):
    code = trace.source()
    helper = (
        SCRIPT.with_suffix(".inc")
        .read_text()
        .replace("SITES", ",".join(map(str, LAYERS)))
    )
    for old, new in [
        ("constexpr int dim = 3072,", f"constexpr int dim = {DIMS[w]},"),
        (
            "llama_model_n_layer(model) == 26",
            "llama_model_n_layer(model) == 26 && llama_model_n_embd(model) == dim",
        ),
        ("struct Capture {", helper + "\nstruct Capture {\n    Transfer control;"),
        ("        tap.site++;", "        tap.control.apply(t,s);\n        tap.site++;"),
        (
            "        llama_batch_ext_clear(batch);",
            """        bool donor = j%2 == 0;
        state.control.begin(n,donor);
        llama_batch_ext_clear(batch);""",
        ),
        (
            "            int k = llama_batch_ext_add_token",
            """            state.control.observe(i,token,donor);
            int k = llama_batch_ext_add_token""",
        ),
        (
            "        state.count = 0;",
            """        const int stop = donor ? 0 : 3+3*Transfer::total;
        for (int arm=donor ? -1 : 0;arm<stop;++arm) {
        state.control.arm=arm;
        state.count = 0;""",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            "",
        ),
        ("        if (j == 0 ||", "        }\n        if (j == 0 ||"),
    ]:
        if code.count(old) != 1:
            raise ValueError("Changed native driver")
        code = code.replace(old, new)
    return code


def config():
    return {
        "driver": checksum(SCRIPT),
        "native": {w: digest(source(w)) for w in DIMS},
        "order": list(ORDER),
        "parent": trace.build_config(),
    }


def built(file=BUILD):
    doc = j.c.load(file, config())
    for w in DIMS:
        if exe(w).with_suffix(".cpp").read_text() != source(w) or doc[w] != checksum(
            exe(w)
        ):
            raise ValueError("Changed exchange")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    info = {}
    for w in DIMS:
        cpp = exe(w).with_suffix(".cpp")
        cpp.write_text(source(w))
        trace.t.c.trace.v.runner.BUILD.build(cpp, exe(w))
        info[w] = checksum(exe(w))
    j.c.save(BUILD, config(), info, built)


def settings(w):
    cfg, files, _, rows = a.setup(w)
    ids = src.checked()
    expected = a.checked(w)[1]["lengths"]
    for i, k in enumerate(src.ARMS):
        if list(map(len, ids[i::2])) != expected[k]:
            raise ValueError("Different server positions")
    return (
        {
            "comparison": cfg,
            "server": read(a.marker(w))["digest"],
            "trace": built(),
            "prompts": read(src.READY)["digest"],
            "driver": checksum(SCRIPT),
        },
        files,
        rows,
        ids,
    )


def decode(w, raw):
    unit = DIMS[w] * 4 + trace.REC.size
    stride = unit * len(ORDER)
    if len(raw) != stride * (48 + len(REPEATS)):
        raise ValueError("Wrong trace length")
    results = []
    for i in range(48):
        parts = {
            k: raw[i * stride + h * unit : i * stride + (h + 1) * unit]
            for h, k in enumerate(ORDER)
        }
        if (
            parts["other"] != parts["self"]
            or parts["other"] != parts["rollback"]
            or any(parts["target"] != parts[f"{layer}-full"] for layer in LAYERS)
        ):
            raise ValueError("Failed full exchange or rollback")
        scores = {}
        for k, block in parts.items():
            z = trace.REC.unpack(block[-trace.REC.size :])
            if (
                not all(map(math.isfinite, z))
                or z[8] not in range(131072)
                or z[8] in (57445, 14089)
                or max(z[:4] + z[6:8]) > z[9]
            ):
                raise ValueError("Invalid output scores")
            scores[k] = list(z[4:6] + z[8:])
        results.append(scores)
    for i, prior in enumerate(REPEATS, 48):
        if (
            raw[i * stride : (i + 1) * stride]
            != raw[prior * stride : (prior + 1) * stride]
        ):
            raise ValueError("Unstable repetition")
    return results


def checked(w, file=None):
    dest = marker(w)
    cfg, _, rows, _ = settings(w)
    doc = j.c.load(file or dest, cfg)
    path = dest.with_suffix(".bin")
    if (
        not 0 < doc["seconds"] < 3600
        or checksum(path) != doc["sha256"]
        or decode(w, path.read_bytes()) != doc["scores"]
    ):
        raise ValueError("Changed transfer record")
    return rows, doc


def run(w):
    dest = marker(w)
    if dest.exists():
        return checked(w)
    cfg, files, _, ids = settings(w)
    a.verify(cfg["comparison"]["reference"], files)
    inputs = ids + [ids[2 * i + h] for i in REPEATS for h in (0, 1)]
    tmp, seconds = native.execute(w, files, inputs, exe(w), dest)
    scores = decode(w, tmp.read_bytes())
    a.verify(cfg["comparison"]["reference"], files)
    path = dest.with_suffix(".bin")
    tmp.replace(path)
    j.c.save(
        dest,
        cfg,
        {"seconds": seconds, "scores": scores, "sha256": checksum(path)},
        lambda f: checked(w, f),
    )
    print("Verified exchange", w, len(scores), round(seconds, 2), flush=True)


def jobs():
    from campaign import Work

    cpu = ("flock", ".local/action-fit.lock")
    yield Work(
        "route-identity-pairs",
        src.READY,
        (*cpu, "./run-block-cut", "--identity-pairs"),
        (),
    )
    yield Work(
        "route-identity-build",
        BUILD,
        (*cpu, "python3", "-B", SCRIPT.name, "build"),
        (src.READY,),
    )
    for w in DIMS:
        yield Work(
            "route-exchange-" + w,
            marker(w),
            (*j.c.d.job().command[:-2], SCRIPT.name, w),
            (src.READY, BUILD, a.marker(w)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
