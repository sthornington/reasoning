"""Causal replay of card selection on the 1.54B model's own evidence states."""

import struct
import sys
from functools import cache
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import dense_three_topic_report as study
from binding_portable import checksum
from skills_probe import digest
from width_study import read

trial, parent = study.trial, study.fit.parent
x, t = trial.x, trial.t
SCRIPT = Path(__file__)
ROOT = study.data.ROOT / "identifier"
EXE, BUILD = ROOT / "redirect", ROOT / "native.json"
SESSIONS, WIND = PANELS = ("evidence", "wind")
NATURAL, RIGHT, WRONG, RESET = ORDER = ("natural", "correct", "decoy", "restore")
STEP = struct.Struct("<4i")
DIGIT = t.f.p.DIGIT


class Case(NamedTuple):
    group: str
    prompt: list
    output: tuple
    correct: int
    decoy: int
    verdict: str
    card: str
    value: float


def locations(seq, card):
    runs = [
        list(g)
        for valid, g in groupby(
            range(len(seq)), key=lambda i: DIGIT <= seq[i] < DIGIT + 10
        )
        if valid
    ]
    sites = [g[0] for g in runs if len(g) == 3]
    ids = ["".join(str(v - DIGIT) for v in seq[k : k + 3]) for k in sites]
    if len(sites) not in (2, 3) or len(set(ids)) != len(ids) or ids.count(card) != 1:
        raise ValueError("Expected distinct cards and one requested record")
    index = ids.index(card)
    return sites[index], sites[(index + 1) % len(sites)]


def autonomous():
    z = study.previous
    service = z.route.br.steps.service
    goal = (
        z.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[1]
    )
    catalog = read(service.g.h.x.h.SNAPSHOT)
    engine = z.tools.stage()
    engine.checked(parent.RESET)
    arm = parent.BOTH
    hits, seq, doc, _, _ = engine.checked(arm)
    outcomes = z.route.br.steps.stages(
        seq, doc, goal["search"], hits["search"] & goal["search"]
    )
    rows = []
    for title, (label, bench) in zip(
        ("Search A", "Search B"), service.PANELS, strict=True
    ):
        saved = doc[label]["rows"]
        panel = bench.panel()
        for j in range(len(doc[label]["records"])):
            live = [i for i, r in enumerate(saved) if len(r["actions"]) > j]
            ids, outputs, _, _ = engine.collect(
                engine.batches(arm, label, j), len(live)
            )
            for i, p, out in zip(live, ids, outputs, strict=True):
                q = panel[i]
                key = title, (q["name"], q["condition"], q["above"])
                reading = q["need"] == "read"
                if not reading and outcomes.get(key) not in (
                    "extra",
                    "invalid",
                    "answer",
                    "success",
                ):
                    continue
                need = service.g.e.NEEDS[q["need"]]
                if j != len(need):
                    continue
                preceding = [tuple(v[:2]) for v in saved[i]["actions"][:j]]
                if preceding != [(k, service.g.e.keys(q)[k]) for k in need]:
                    raise ValueError("Wrong evidence state")
                rows.append(
                    Case(
                        "Reading" if reading else "Search",
                        p,
                        out,
                        *locations(p, q["card"]),
                        service.g.e.target(q, catalog),
                        q["card"],
                        catalog[q["month"]]["magnitude"],
                    )
                )
    if len(rows) != 93 or sum(a.group == "Reading" for a in rows) != 48:
        raise ValueError("Missing autonomous responses")
    return rows


def wind():
    saved = trial.checked(study.fit.BASE, panel=trial.WIND)[0]
    rows = []
    for q, p, out in zip(
        study.teacher.exam(), trial.inputs(trial.WIND), saved, strict=True
    ):
        words = q["gold"].split()
        if words[0] in ("YES", "NO"):
            v, c, m = words
            rows.append(Case("Wind", p, out, *locations(p, c), v, c, float(m)))
    if len(rows) != 192:
        raise ValueError("Missing verdicts")
    return rows


@cache
def cases(panel):
    if panel not in PANELS:
        raise ValueError("Unknown replay panel")
    rows = autonomous() if panel == SESSIONS else wind()
    if len({tuple(r.prompt) for r in rows}) != len(rows) or any(
        r.correct == r.decoy for r in rows
    ):
        raise ValueError("Ambiguous intervention")
    return rows


def program():
    code = x.program(t.MAIN)

    def change(before, after):
        nonlocal code
        if code.count(before) != 1:
            raise ValueError("Unexpected bridge program: " + before)
        code = code.replace(before, after)

    change("    int slot=-2;", "    int slot=-2, redirect=-1;")
    change(
        "pos=pick(0)+slot-15;", "pos=(redirect<0 ? pick(0) : size_t(redirect))+slot-15;"
    )
    change(
        "    llama_backend_init();",
        r"""
    std::ofstream trace(std::string(argv[3])+".trace",std::ios::binary | std::ios::trunc);
    check(bool(trace),"Missing sidecar");
    llama_backend_init();""",
    )
    change(
        'check(bool(std::cin >> n) && n > 4 && n + budget < 512, "Wrong context");',
        r"""
        check(bool(std::cin>>n>>bridge.redirect),"No control data");
        --n;
        check(n>4 && n+budget<512 && bridge.redirect>=-1 && bridge.redirect+2<n,"Bad pointer control");""",
    )
    change(
        "            best=bridge.choose(p,best);",
        r"""
            const int base=best, pos=int(bridge.pick(0));
            const int original=bridge.redirect;
            bridge.redirect=-1;
            const int natural=bridge.choose(p,base);
            bridge.redirect=original;
            best=bridge.choose(p,base);
            const bool active=bridge.decision[24]>=0.7f && bridge.slot>=15 && bridge.slot<=17;
            check(active || best==natural,"Changed another output");
            const int32_t log[4]={pos,bridge.slot,int(bridge.decision[24]>=0.7f),best};
            trace.write(reinterpret_cast<const char*>(log),sizeof(log));""",
    )
    change(
        "    raw.close();",
        '    trace.close(); check(bool(trace),"Write failed"); raw.close();',
    )
    return code


def spec():
    return {
        "driver": checksum(SCRIPT),
        "decoder": x.stage().built(),
        "program": digest(program()),
    }


def built(file=BUILD):
    doc = t.j.c.load(file, spec())
    if checksum(EXE) != doc["sha"] or EXE.with_suffix(".cpp").read_text() != program():
        raise ValueError("Changed replay instrument")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    src = EXE.with_suffix(".cpp")
    src.write_text(program())
    t.b.d.source.f.d.h.stage().z.RUNNER.build(src, EXE)
    t.j.c.save(BUILD, spec(), {"sha": checksum(EXE)}, built)


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown intervention")
    return ROOT / (panel + ".json")


def config(panel):
    return {
        "panel": panel,
        "binary": built(),
        "cases": digest(cases(panel)),
        "control": trial.old.config(parent.BOTH),
        "order": list(ORDER),
    }


def requests(rows):
    return [
        [getattr(r, arm) if arm in (RIGHT, WRONG) else -1, *r.prompt]
        for arm in ORDER
        for r in rows
    ]


def verify_changes(row, records):
    initial, steps = records[NATURAL]
    if initial != row.output or records[RESET] != records[NATURAL]:
        raise ValueError("Replaying or restoring changed the original response")
    for arm in (RIGHT, WRONG):
        item, log = records[arm]
        if item == initial:
            if log != steps:
                raise ValueError("Trace changed without token change")
            continue
        index = next(
            (i for i, (a, b) in enumerate(zip(item[0], initial[0])) if a != b), None
        )
        if (
            index is None
            or log[:index] != steps[:index]
            or log[index][:3] != steps[index][:3]
            or log[index][1] not in (15, 16, 17)
            or log[index][2] != 1
        ):
            raise ValueError("Unexpected first divergence")


def checked(panel, file=None):
    p = marker(panel)
    rows = cases(panel)
    doc = t.j.c.load(file or p, config(panel))
    raw, trace = p.with_suffix(".bin"), p.with_suffix(".trace")
    if (
        doc["files"] != [checksum(raw), checksum(trace)]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Replay changed")
    n = len(rows)
    items = t.b.parse(raw.read_bytes(), 4 * n)[0]
    repeat = t.b.d.source.repeats(4 * n)
    steps = list(STEP.iter_unpack(trace.read_bytes()))
    logs = []
    start = 0
    for i, (tokens, _) in enumerate(items + [items[k] for k in repeat]):
        index = i if i < len(items) else repeat[i - len(items)]
        q = rows[index % n]
        end = start + len(tokens)
        log = steps[start:end]
        for j, ((pos, slot, gate, token), v) in enumerate(
            zip(log, tokens, strict=True)
        ):
            if (
                not 0 <= pos < len(q.prompt) + j
                or slot not in range(-1, 23)
                or gate not in (0, 1)
                or token != v
            ):
                raise ValueError("Invalid selector trace")
        logs.append(log)
        start = end
    if start != len(steps) or logs[4 * n :] != [logs[i] for i in repeat]:
        raise ValueError("Replayed trace changed")
    states = []
    for i, r in enumerate(rows):
        records = {
            arm: (items[i + a * n], logs[i + a * n]) for a, arm in enumerate(ORDER)
        }
        verify_changes(r, records)
        states.append((r, records))
    return states


def run(panel):
    p = marker(panel)
    if p.exists():
        return checked(panel)
    cfg = config(panel)
    seq = requests(cases(panel))
    n, ref, files, _ = trial.deployment()
    head = parent.path(parent.BOTH)

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if checksum(head) != cfg["control"]["head"]:
            raise ValueError("Wrong readout")

    verify()
    tmp, sec = t.t.execute(
        n, files, seq + [seq[i] for i in t.b.d.source.repeats(len(seq))], EXE, p, head
    )
    verify()
    tmp.replace(p.with_suffix(".bin"))
    Path(str(tmp) + ".trace").replace(p.with_suffix(".trace"))
    doc = {
        "seconds": sec,
        "files": [checksum(p.with_suffix(s)) for s in (".bin", ".trace")],
    }
    t.j.c.save(p, cfg, doc, lambda file: checked(panel, file))
    print(
        "Verified natural, requested, displaced and restored replies",
        panel,
        len(seq),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "identifier-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (x.BUILD,),
    )
    for panel, dep in (
        (SESSIONS, study.previous.tools.stage().marker(parent.RESET)),
        (WIND, trial.marker(study.fit.BASE, trial.WIND)),
    ):
        yield Work(
            "identifier-" + panel,
            marker(panel),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, panel),
            (BUILD, dep, trial.old.marker(parent.RESET)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
