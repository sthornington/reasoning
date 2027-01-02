"""Measure the five separate pre-threshold activations at blocks 0 and 12."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_mobile_panel as panel
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = panel.ROOT / "both-blocks"
RAW, READY = ROOT / "local.bin", ROOT / "verified.json"
fit = panel.prior
old = fit.cap
C, z, STORE, RUNNER = old.C, old.z, old.STORE, old.RUNNER
HEAD = fit.head(C, fit.JOINT)
TRAIN, N = panel.TRAIN, panel.TRAIN + panel.TEST
REPEATS = (0, 3, 767, 768, TRAIN - 1, TRAIN, TRAIN + 1, N - 1)
HEADER = struct.Struct("<5i3f")
SIZE = 2 * 5 * 176 * 4


@cache
def cases():
    # Token locations and answers are used only in fitting and retrospective checks.
    broad = fit.solver.panel
    qs = broad.examples() + panel.source.panel(False) + panel.panel()
    out = [(old.ids(q), q) for q in qs]
    if len(qs) != N or len({tuple(seq) for seq, _ in out}) != N:
        raise ValueError("Invalid mobile panel")
    return out


def program(kind):
    if kind != RUNNER.TOOLS:
        raise ValueError("Need supplied evidence")
    src = RUNNER.program(kind)
    if src.count("rows<=1440") != 1:
        raise ValueError("Changed capture limit")
    src = src.replace("rows<=1440", f"rows=={N + len(REPEATS)}")
    first = src.index("            best=bridge.choose(p,best);")
    stop = src.index("        check(bool(raw)", first)
    return (
        src[:first]
        + """
            check(step==0 && bridge.initial && bridge.timing==36
                && bridge.cache[0].size()==size_t(n) && bridge.cache[1].size()==size_t(n),
                "Invalid window");
            int j=int(bridge.pick(3)),b=int(bridge.pick(4));
            int record[]={n,j,b,int(bridge.pick(0)),bridge.slot};
            float gap=0;
            if(j+2<n && b+2<n) gap=(bridge.values[b][0]-bridge.values[j][0])
                                +(bridge.values[b+2][1]-bridge.values[j+2][1]);
            float scores[]={bridge.decision[23],bridge.decision[24],gap};
            raw.write(reinterpret_cast<const char*>(record),sizeof(record));
            raw.write(reinterpret_cast<const char*>(scores),sizeof(scores));
            Bridge::View empty{};
            for(const auto &level:bridge.cache)
                for(int d=1;d<=5;d++) {
                    const auto &v=j>=d ? level[j-d] : empty;
                    raw.write(reinterpret_cast<const char*>(v.data()),sizeof(v));
                }
            break;
        }
"""
        + src[stop:]
    )


backend = isolated(RUNNER.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT, program
native = backend.native(RUNNER.TOOLS)


def config():
    fit.checked()
    return {
        "script": checksum(SCRIPT),
        "loader": checksum(old.old.SCRIPT),
        "panel": checksum(panel.SCRIPT),
        "prior": checksum(fit.SCRIPT),
        "training": read(fit.solver.panel.READY)["digest"],
        "examples": digest(cases()),
        "compiled": native.built(),
        "head": checksum(HEAD),
        "model": z.h.s.w.fit.cap.runner().deployment(C)[1],
    }


def parse():
    seqs = [
        list(map(int, line.split()))
        for line in RAW.with_suffix(".ids").read_text().splitlines()
    ]
    if (
        len(seqs) != N + len(REPEATS)
        or seqs[N:] != [seqs[i] for i in REPEATS]
        or len(set(map(tuple, seqs))) != N
    ):
        raise ValueError("Changed window alignment")
    train = fit.solver.panel.checked()
    if seqs[: len(train["train"])] != train["train"]:
        raise ValueError("Teacher tokenization mismatch")
    rows = []
    with RAW.open("rb") as f:
        for i, seq in zip([*range(N), *REPEATS], seqs, strict=True):
            n, j, b, a, slot, s, g, v = HEADER.unpack(f.read(HEADER.size))
            x = f.read(SIZE)
            if (
                not n == len(seq) < 488
                or min(j, b, a) < 0
                or max(j, b, a) >= n
                or slot not in range(3)
                or not all(map(math.isfinite, (s, g, v)))
                or len(x) != SIZE
            ):
                raise ValueError("Invalid window capture")
            if i < fit.solver.panel.N:
                target = train["cutoff"][i]
                if old.trace.decimals(seq)[0] != target:
                    raise ValueError("Changed question threshold")
            else:
                target = old.check_input(seq, cases()[i][1])[0]
            rows.append((j, b, a, slot, s, g, v, target, x))
        if any(
            not (math.isfinite(z) and z > 0) for z in struct.unpack("<dd", f.read(16))
        ) or f.read(1):
            raise ValueError("Corrupt trailer")
    if rows[N:] != [rows[i] for i in REPEATS]:
        raise ValueError("Unstable repeats")
    return rows[:N]


stage = isolated(old.old)
stage.ROOT, stage.RAW, stage.READY, stage.SCRIPT = ROOT, RAW, READY, SCRIPT
stage.h = SimpleNamespace(HEAD=HEAD, s=z.h.s, jobs=z.h.jobs, fit=fit)
stage.native, stage.config, stage.parse, stage.cases = native, config, parse, cases
stage.REPEATS, stage.N = REPEATS, N
checked = stage.checked


def jobs():
    build, trace = stage.jobs()
    yield replace(build, key="mobile-window-build")
    yield replace(
        trace,
        key="mobile-window-capture",
        requires=(native.BUILD, fit.READY, fit.solver.panel.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        else:
            stage.run()
