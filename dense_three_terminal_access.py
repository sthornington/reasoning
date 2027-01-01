"""Replay both files on the union of correctly retrieved autonomous histories."""

import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

import dense_three_action_fields as fields
import dense_three_after_report as access
import dense_three_identifier as probe
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

trial = access.request
fit, t = trial.fit, fields.t
SCRIPT = Path(__file__)
ROOT = trial.ROOT / "terminal"
BUILD, EXE = ROOT / "build.json", ROOT / "writer"
HEADS = (fit.BASE, fit.COMBINED)
FREE, FIRST, FORMAT, ADDRESS, BOTH, WRONG, HOLD, RESET = ORDER = (
    "free",
    "first",
    "steps",
    "address",
    "both",
    "decoy",
    "hold",
    "restore",
)
N = 73


class Case(NamedTuple):
    prompt: tuple
    correct: int
    decoy: int
    verdict: str
    card: str
    value: float
    original: tuple | None
    edited: tuple | None


def program():
    code = fields.program()
    first = code.index("            const auto original=bridge.decision;")
    last = code.index("            reply.push_back(best);", first)
    code = (
        code[:first]
        + """
            const auto original=bridge.decision;
            const int saved=bridge.slot;
            if(step==0 && arm>=3 && arm<=6){
                const int initial=int(bridge.pick(0));
                bridge.chosen=0;
                bridge.start=arm==6 ? initial : pos;
            }
            if((arm==1 && step==0) || arm==2 || arm==4 || arm==5 || arm==6){
                constexpr int roles[]={2,6,15,16,17,6,19,20,21};
                bridge.decision[24]=1;
                bridge.slot=step>=9 ? 22 : roles[step];
            }
            best=bridge.choose(p,best);
            bridge.decision=original;
            bridge.slot=saved;
"""
        + code[last:]
    )
    if code.count("arm<=6 && pos>0") != 1:
        raise ValueError("Writer changed")
    return code.replace("arm<=6 && pos>0", "arm<=7 && target==0 && length==3 && pos>0")


@cache
def runner():
    z = isolated(fields.cross.gate)
    z.ROOT, z.SCRIPT, z.BUILD, z.EXE, z.program = ROOT, SCRIPT, BUILD, EXE, program
    check = z.built
    z.built = lambda file=BUILD: check(file)
    return z


@cache
def cases():
    s = trial.sessions()
    s.checked(fit.RESET)
    goal = access.earlier.reference()
    a, b = (access.terminal(s, arm, goal) for arm in HEADS)
    access.difference(a, b)
    service = access.earlier.steps.service
    catalog = read(service.g.h.x.h.SNAPSHOT)
    out = []
    for title, (_, bench) in zip(("Search A", "Search B"), service.PANELS, strict=True):
        for q in bench.panel():
            k = title, (q["name"], q["condition"], q["above"])
            if q["need"] == "read" or k not in a and k not in b:
                continue
            prompt = (a.get(k) or b[k]).prompt
            out.append(
                Case(
                    prompt,
                    *probe.locations(prompt, q["card"]),
                    service.g.e.target(q, catalog),
                    q["card"],
                    catalog[q["month"]]["magnitude"],
                    a[k].reply if k in a else None,
                    b[k].reply if k in b else None,
                )
            )
    if (
        len(out) != N
        or len({v.prompt for v in out}) != N
        or len(a) != 45
        or len(b) != 69
    ):
        raise ValueError("Unrecognized terminal population")
    return out


def marker(arm):
    if arm not in HEADS:
        raise ValueError("Unknown file")
    return ROOT / (arm + ".json")


def inputs():
    return [
        [a, 0, r.decoy if key == WRONG else r.correct, 3, *r.prompt]
        for a, key in enumerate(ORDER)
        for r in cases()
    ]


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(Path(access.__file__)),
        "binary": runner().built(),
        "model": fields.cross.prior.trial.deployment()[1],
        "head": checksum(fit.path(arm)),
        "files": read(fit.READY)["digest"],
        "sessions": [
            read(trial.marker(trial.TOOLS, k))["digest"] for k in (*HEADS, fit.RESET)
        ],
        "prompts": digest(inputs()),
        "cases": digest(cases()),
        "arm": arm,
    }


def validate(records, rows, arm):
    n = len(rows)
    if len(records) != len(ORDER) * n or arm not in HEADS:
        raise ValueError("Missing replies")
    groups = {a: records[k * n : (k + 1) * n] for k, a in enumerate(ORDER)}
    for i, r in enumerate(rows):
        orig = r.original if arm == fit.BASE else r.edited
        natural = groups[FREE][i]
        if groups[RESET][i] != natural or orig is not None and orig != natural:
            raise ValueError("Failed replay of autonomous answer")
        first = groups[FIRST][i][0]
        if first[0] not in (57445, 14089):
            raise ValueError("Missing comparison")
        for key in (FORMAT, BOTH, WRONG, HOLD):
            tok = groups[key][i][0]
            if (
                len(tok) != 10
                or tok[0] != first[0]
                or tok[1] != 1032
                or tok[5] != 1032
                or tok[9] != 2
            ):
                raise ValueError("Failed format or changed verdict")
            if key in (BOTH, WRONG):
                pos = r.correct if key == BOTH else r.decoy
                if tok[2:5] != r.prompt[pos : pos + 3]:
                    raise ValueError("Address intervention failed")
    return groups


@cache
def checked(arm, file=None):
    dest = marker(arm)
    doc = t.j.c.load(file or dest, config(arm))
    raw = dest.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Bad runtime or changed terminal replies")
    replies, _, _ = t.b.parse(raw.read_bytes(), len(inputs()))
    return validate(replies, cases(), arm)


def run(arm):
    dest = marker(arm)
    if dest.is_file():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, _ = fields.cross.prior.trial.deployment()
    head = fit.path(arm)
    seq = inputs()

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if (
            checksum(head) != cfg["head"]
            or fit.checked()["files"].get(arm, fit.config()["parent"]) != cfg["head"]
        ):
            raise ValueError("Unknown command head")

    verify()
    tmp, secs = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(len(seq))],
        EXE,
        dest,
        head,
    )
    verify()
    raw = tmp.replace(dest.with_suffix(".bin"))
    t.j.c.save(
        dest, cfg, {"sha": checksum(raw), "seconds": secs}, lambda f: checked(arm, f)
    )
    print("Verified controlled replay and removal", arm, len(seq), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "terminal-access-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (fields.BUILD,),
    )
    deps = [
        BUILD,
        fit.READY,
        *(trial.marker(trial.TOOLS, k) for k in (*HEADS, fit.RESET)),
    ]
    for arm in HEADS:
        yield Work(
            "terminal-access-" + arm,
            marker(arm),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arg,) = sys.argv[1:]
        if arg == "build":
            runner().build()
            runner().built()
        else:
            run(arg)
