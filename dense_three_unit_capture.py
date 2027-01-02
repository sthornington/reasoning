"""Record competing threshold scores and the exact local comparison features."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_operator_context as panel
import dense_three_receipt_capture as old
import dense_three_receipt_decision as trace
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = panel.ROOT / "views"
RAW, READY = ROOT / "contexts.bin", ROOT / "states.json"
z = panel.prior
RUNNER = old.RUNNER
C = z.C
HEAD = z.fit.head(C, z.fit.RECEIPT)
STORE = panel.STORE
TRAIN, N = panel.TRAIN, panel.TRAIN + panel.TEST
REPEATS = (0, 3, 4, TRAIN - 1, TRAIN, TRAIN + 1, N - 1)
HEADER = struct.Struct("<4iff")
STRIDE = 180 * 4


def ids(q):
    render = z.stage.stage(z.TOOLS).s.s.mac_core.render
    return list(render(q["system"], q["user"]).encode())


@cache
def cases():
    return [(ids(q), q) for held in (False, True) for q in panel.panel(held)]


def program(kind):
    if kind != RUNNER.TOOLS:
        raise ValueError("Need interactive prefixes")
    text = RUNNER.program(kind)
    for before, after in (
        ("    int slot=-2;", "    int slot=-2; std::vector<float> portion;"),
        (
            "bridge.history.clear(); bridge.scores.clear();",
            "bridge.history.clear(); bridge.portion.clear(); bridge.scores.clear();",
        ),
        (
            "                else scores.push_back(project(a.data()+i,keys));",
            """
                else {
                    scores.push_back(project(a.data()+i,keys));
                    double total=0,part=0;
                    for(size_t j=0;j<width;j++) {
                        double square=double(a[i+j])*a[i+j];
                        total+=square;
                        if(j%16==5) part+=square;
                    }
                    check(total>=part && part>0,"Missing normalized projection");
                    portion.push_back(float(std::sqrt(part/total)));
                }""",
        ),
    ):
        if text.count(before) != 1:
            raise ValueError("Changed residual reader")
        text = text.replace(before, after)
    start = text.index("            best=bridge.choose(p,best);")
    stop = text.index("        check(bool(raw)", start)
    return (
        text[:start]
        + """
            check(step==0 && bridge.initial && bridge.mode==4 && bridge.timing==36
                  && bridge.portion.size()==size_t(n) && bridge.cache[1].size()==size_t(n),
                  "Wrong input view");
            int record[]={n,int(bridge.pick(3)),int(bridge.pick(4)),bridge.slot};
            float scores[]={bridge.decision[23],bridge.decision[24]};
            raw.write(reinterpret_cast<const char*>(record),sizeof(record));
            raw.write(reinterpret_cast<const char*>(scores),sizeof(scores));
            for(int k=0;k<n;++k) {
                float fields[]={bridge.portion[k],bridge.scores[k][3],
                                bridge.values[k][0],bridge.values[k][1]};
                raw.write(reinterpret_cast<const char*>(fields),sizeof(fields));
                raw.write(reinterpret_cast<const char*>(bridge.cache[1][k].data()),sizeof(Bridge::View));
            }
            break;
        }
"""
        + text[stop:]
    )


backend = isolated(RUNNER.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT, SCRIPT, program
native = backend.native(RUNNER.TOOLS)


def config():
    z.fit.checked()
    return {
        "program": checksum(SCRIPT),
        "protocol": checksum(old.SCRIPT),
        "panel": checksum(panel.SCRIPT),
        "names": read(panel.data.READY)["digest"],
        "layout": checksum(trace.SCRIPT),
        "examples": digest(cases()),
        "compiled": native.built(),
        "head": checksum(HEAD),
        "model": z.h.s.w.fit.cap.runner().deployment(C)[1],
    }


def check_input(seq, q):
    points = trace.decimals(seq)

    def number(j):
        return (seq[j] - 1048) * 10 + seq[j + 2] - 1048

    if (
        not 2 <= len(points) <= 3
        or points[0] < 5
        or number(points[0]) != q["cutoff"]
        or f"{number(points[-1]) / 10:.1f}" != q["gold"].split()[-1]
        or seq[:2] != [1, 17]
        or seq[-4:] != [34, 35, 6566, 1058]
    ):
        raise ValueError("Unexpected numeric order")
    return points[0], points[-1]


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
        raise ValueError("Incorrect input alignment")
    rows = []
    with RAW.open("rb") as f:
        for i, seq in zip([*range(N), *REPEATS], seqs, strict=True):
            n, a, b, slot, op, gate = HEADER.unpack(f.read(HEADER.size))
            if not (
                n == len(seq)
                and n < 488
                and 0 <= a < n
                and 0 <= b < n
                and slot in range(3)
                and math.isfinite(op)
                and math.isfinite(gate)
            ):
                raise ValueError("Unexpected reader state")
            q = cases()[i][1]
            target = check_input(seq, q)
            values = f.read(n * STRIDE)
            if len(values) != n * STRIDE:
                raise ValueError("Truncated evidence")
            rows.append((n, a, b, slot, op, gate, target, values))
        if any(
            not (math.isfinite(x) and x > 0) for x in struct.unpack("<dd", f.read(16))
        ) or f.read(1):
            raise ValueError("Invalid capture trailer")
    if rows[N:] != [rows[i] for i in REPEATS]:
        raise ValueError("Repeated states disagree")
    return rows[:N]


stage = isolated(old)
stage.ROOT, stage.RAW, stage.READY, stage.SCRIPT = ROOT, RAW, READY, SCRIPT
stage.h = SimpleNamespace(HEAD=HEAD, s=z.h.s, jobs=z.h.jobs, fit=z.fit)
stage.native, stage.config, stage.parse, stage.cases = native, config, parse, cases
stage.REPEATS, stage.N = REPEATS, N
checked = stage.checked


def jobs():
    build, capture = stage.jobs()
    yield replace(build, key="comparison-unit-build")
    yield replace(
        capture,
        key="comparison-unit-capture",
        requires=(native.BUILD, z.fit.READY, panel.data.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        else:
            stage.run()
