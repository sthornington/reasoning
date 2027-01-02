"""Swap only the selected digit's activation in the month-to-measurement path."""

import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_calendar_trial as z
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
fit, cap, runner = z.fit, z.cap, z.runner
ROOT = z.ROOT / "digit"
READY = ROOT / "generation.json"
CONTROL, EARLY, LATE, BOTH = ORDER = ("neighbor", "early", "late", "both")
CODES = dict(zip(ORDER, range(48, 52), strict=True))
N = 2 * cap.panel.TEST


def layout(size):
    if size <= 0 or size % 2:
        raise ValueError("Incomplete request pairs")
    return [k for i in range(0, size, 2) for k in (i, i + 1, i + 1, i)]


def unpair(records):
    if len(records) % 4 or not records:
        raise ValueError("Incomplete interchange")
    baseline, intervened = [], []
    for i in range(0, len(records), 4):
        a, b, a2, b2 = records[i : i + 4]
        baseline.extend((a, a2))
        intervened.extend((b2, b))
    return baseline, intervened


@cache
def cases():
    rows = cap.cases()[-cap.panel.TEST :]
    return [rows[i] for i in layout(len(rows))]


def program(kind):
    if kind != runner.TOOLS:
        raise ValueError("Expected observation trial")
    src = runner.program(kind)
    # Even rows cache the donor. Odd rows use the same complete prompt as their
    # baseline, with a single vector replaced at the query side of the score.
    for x, y in (
        (
            "    int timing=6;",
            """    int timing=6;
    int exchange=-1, sequence=-1, saved=-1;
    std::array<std::array<float,width/16>,2> donor{};""",
        ),
        (
            "        f.read(reinterpret_cast<char*>(&timing),sizeof(timing));",
            """        f.read(reinterpret_cast<char*>(&timing),sizeof(timing));
        check(timing>=48 && timing<=51,"Unexpected interchange");
        exchange=timing;
        timing=46;""",
        ),
        (
            "            bridge.stage=0; bridge.slot=-2;",
            "            bridge.sequence=j; bridge.stage=0; bridge.slot=-2;",
        ),
        (
            "        if(timing>=46) relations=timeline",
            """        check(selected+7<=scores.size() && sequence>=0,"Missing date");
        if(sequence%2==0) {
            for(int b=0;b<2;++b) donor[b]=cache[b][selected+(exchange==48?5:6)];
            saved=sequence;
        } else if(sequence<768) check(saved+1==sequence,"Missing donor");
        if(timing>=46) relations=timeline""",
        ),
        (
            "                    double dot=0;\n                    for(size_t i=0;i<span;++i)\n                        dot+=double(cache[b][q+t][i])*cache[b][k+t][i];",
            """                    const bool inject=sequence<768 && sequence%2==1 &&
                        t==size_t(exchange==48 ? 5 : 6) &&
                        (exchange==48 || exchange==51 || exchange==int(b)+49);
                    const auto &query=inject ? donor[b] : cache[b][q+t];
                    double dot=0;
                    for(size_t i=0;i<span;++i)
                        dot+=double(query[i])*cache[b][k+t][i];""",
        ),
        ("rows>=1 && rows<=1440", "rows==800"),
    ):
        if src.count(x) != 1:
            raise ValueError("Unknown donor path " + x[:30])
        src = src.replace(x, y)
    return src


backend = isolated(runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT, SCRIPT, program
native = backend.native(runner.TOOLS)
trial = isolated(z.parent)
trial.SCRIPT, trial.ROOT, trial.READY, trial.ORDER = SCRIPT, ROOT, READY, ORDER
trial.native = native
trial.cap = SimpleNamespace(
    panel=SimpleNamespace(TEST=N),
    TRAIN=0,
    N=N,
    cases=cases,
    STORE=cap.STORE,
    READY=z.READY,
)


def head(c, a):
    if c != fit.C or a not in ORDER:
        raise ValueError("Unknown interchange")
    return ROOT / (a + ".head")


trial.fit = SimpleNamespace(head=head, READY=z.READY)


def weights(a):
    raw = fit.head(fit.C, fit.LINK).read_bytes()
    pos = fit.POLICY
    if struct.unpack_from("<i", raw, pos) != (46,):
        raise ValueError("Missing calendar link")
    return raw[:pos] + struct.pack("<i", CODES[a]) + raw[pos + 4 :]


def config():
    fit.checked()
    if N != 768 or trial.stage.stage(trial.TOOLS).b.d.source.repeats(N) != list(
        range(0, N, 24)
    ):
        raise ValueError("Changed repeat schedule")
    if any(head(fit.C, a).read_bytes() != weights(a) for a in ORDER):
        raise ValueError("Weights changed during interchange")
    return {
        "source": checksum(SCRIPT),
        "compiled": native.built(),
        "prior": read(z.READY)["digest"],
        "weights": checksum(fit.head(fit.C, fit.LINK)),
        "capture": read(cap.READY)["digest"],
        "driver": checksum(z.parent.SCRIPT),
        "program": checksum(runner.SCRIPT),
        "deployment": cap.z.h.s.w.fit.cap.runner().deployment(fit.C)[1],
    }


def parse(a):
    ids, raw, sec, rss = trial.stage.stage(trial.TOOLS).collect(trial.path(a), N)
    seq = cap.sequences()[cap.N - cap.panel.TEST : cap.N]
    if ids != [seq[i] for i in layout(len(seq))]:
        raise ValueError("Changed paired prefixes")
    return raw, sec, rss


@cache
def held(file=None):
    doc = cap.STORE.load(file or READY, config())
    if set(doc) != set(ORDER):
        raise ValueError("Missing interchange")
    original = z.held()[fit.LINK][0][-cap.panel.TEST :]
    out = {}
    for a in ORDER:
        if doc[a] != trial.hashes(a):
            raise ValueError("Corrupt interchange")
        raw, sec, rss = parse(a)
        before, patched = unpair(raw)
        if before != original or (a == CONTROL and patched != original):
            raise ValueError("Non-target or control change")
        out[a] = patched, sec, rss
    return out


trial.config, trial.parse, trial.held = config, parse, held


def jobs():
    build = next(runner.jobs())
    yield replace(
        build,
        key="calendar-digit-build",
        marker=native.BUILD,
        command=(*build.command[:-2], SCRIPT.name, "build"),
    )
    j = trial.held_job()
    yield replace(j, key="calendar-digit-swap", requires=(z.READY, native.BUILD))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        elif sys.argv[1] == "held":
            if not READY.is_file():
                for a in ORDER:
                    head(fit.C, a).write_bytes(weights(a))
            trial.run()
        else:
            raise ValueError("Expected build or paired generation")
