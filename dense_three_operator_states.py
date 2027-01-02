"""CPU-only replay of the student at prefixes ending before the cutoff digit."""

import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import dense_three_negation_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
CPP = SCRIPT.with_suffix(".cpp")
ROOT = fit.ROOT / "depth"
panel = fit.old.panel
cap = fit.old.cap
export = cap.f.f.prior.old.time.cap.export
W, L, N, P = 2816, 14, 384, 5
ROW = L * W * P * 4
REPEAT = tuple(range(1, N, 24))
FLAT = tuple(range(3, N, 48))
COUNT = N + len(REPEAT) + len(FLAT)
native = isolated(cap.native)
native.ROOT = ROOT / checksum(CPP)[:16]
native.EXE, native.BUILD = native.ROOT / "read", native.ROOT / "ready.json"
native.SCRIPT, native.program = CPP, CPP.read_text
prior = native.built
native.built = lambda file=native.BUILD: prior(file)


def marker(c):
    if c not in fit.CUTS:
        raise ValueError("Unknown student")
    return ROOT / (c + ".json")


def plan(qs, seq, cut):
    if len(qs) != N * 2 or len(seq) != len(qs) or len(cut) != len(qs):
        raise ValueError("Missing data")
    out = []
    for unit in range(24):
        ids = [i for i in range(0, len(qs), 2) if qs[i]["unit"] == unit]
        if len(ids) != 16 or len({(qs[i]["word"], qs[i]["side"]) for i in ids}) != 16:
            raise ValueError("Unbalanced wording")
        rows = [seq[i][: cut[i]] for i in ids]
        if any(
            x != seq[i + 1][: cut[i + 1]] or not P < len(x) < 512
            for i, x in zip(ids, rows, strict=True)
        ):
            raise ValueError("Unpaired observation")
        common = min(map(len, rows)) - P
        for j in range(common):
            if len({x[j] for x in rows}) > 1:
                common = j
                break
        if common <= 0:
            raise ValueError("No shared prefix")
        out.extend((i, common, row) for i, row in zip(ids, rows, strict=True))
    if len({tuple(x) for _, _, x in out}) != N:
        raise ValueError("Repeated prefix")
    return out + [out[i] for i in REPEAT] + [(out[i][0], 0, out[i][2]) for i in FLAT]


@cache
def inputs():
    doc = panel.checked()
    return plan(panel.examples(), doc["train"], doc["cutoff"])


def config(c):
    return {
        "program": native.built(),
        "script": checksum(SCRIPT),
        "cpp": checksum(CPP),
        "model": read(export.READY)["data"]["files"][c],
        "prior": read(cap.marker(c))["digest"],
        "panel": read(panel.READY)["digest"],
        "inputs": digest(inputs()),
        "threads": 4,
    }


def verify(path):
    if path.stat().st_size != COUNT * ROW:
        raise ValueError("Wrong capture length")
    with path.open("rb") as s:
        for j, i in enumerate(REPEAT):
            s.seek((N + j) * ROW)
            dup = s.read(ROW)
            s.seek(i * ROW)
            if s.read(ROW) != dup:
                raise ValueError("Cached repeat changed")
    return checksum(path)


def checked(c, file=None):
    dst = marker(c).with_suffix(".bin")
    if panel.STORE.load(file or marker(c), config(c)) != verify(dst):
        raise ValueError("Changed activations")
    return dst


def run(c):
    native.build()
    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    before = cap.checked(c)
    print(
        "Verified training inputs",
        len(inputs()),
        sum(len(x) - p for _, p, x in inputs()),
        flush=True,
    )
    payload = (
        str(COUNT)
        + "\n"
        + "".join(" ".join(map(str, [len(x), p, *x])) + "\n" for _, p, x in inputs())
    )
    lib = native.t.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "LD_LIBRARY_PATH": str(lib)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    tmp = marker(c).with_suffix(".partial")
    with export.opened(c) as files:
        if [checksum(p) for p in files] != [
            cfg["model"][k] for k in ("model", "adapter")
        ]:
            raise ValueError("Wrong model")
        print("CPU replay starting", c, flush=True)
        with marker(c).with_suffix(".log").open("w") as log:
            subprocess.run(
                [native.EXE, *files, tmp],
                input=payload,
                env=env,
                text=True,
                stderr=log,
                check=True,
            )
    if cfg != config(c) or cap.checked(c) != before:
        raise ValueError("Changed training inputs")
    sha = verify(tmp)
    tmp.replace(marker(c).with_suffix(".bin"))
    panel.STORE.save(marker(c), cfg, sha, lambda p: checked(c, p))
    print("Verified layers", L, c, N, len(REPEAT), len(FLAT), flush=True)


def job(c):
    from campaign import Work

    return Work(
        "operator-depth-cpu-" + c,
        marker(c),
        ("flock", ".local/operator-depth.lock", "python3", "-B", SCRIPT.name, c),
        (cap.marker(c),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
