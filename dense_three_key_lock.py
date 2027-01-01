"""Hold the model's own initial pointer fixed during an answer."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_key_trial as key
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

fit, p = key.fit, key.probe
SCRIPT = Path(__file__)
ROOT = key.ROOT / "locked"
BUILD = ROOT / "native.json"
ORDER = (fit.PAIR, fit.PLAIN, fit.BASE)
PANEL = p.SESSIONS
NATURAL, LOCKED, NEXT, RESET = p.ORDER


def program():
    code = p.program()
    for a, b in (
        (
            "bridge.redirect>=-1 && bridge.redirect+2<n",
            "bridge.redirect>=-3 && bridge.redirect<=-1",
        ),
        (
            "const int original=bridge.redirect;",
            """if(step==0 && bridge.redirect<=-2) {
                check(pos>=0 && pos<n,"Wrong initial pointer");
                bridge.redirect=(pos+int(bridge.redirect==-3))%n;
            }
            const int original=bridge.redirect;""",
        ),
    ):
        if code.count(a) != 1:
            raise ValueError("Unexpected replay engine")
        code = code.replace(a, b)
    return code


def requests(rows):
    return [[code, *q.prompt] for code in (-1, -2, -3, -1) for q in rows]


@cache
def cases(arm):
    if arm not in ORDER:
        raise ValueError("Unexpected record selector")
    session = key.sessions()
    doc = session.checked(arm)[2]
    replies = {}
    for label, _ in session.s.PANELS:
        for i in range(len(doc[label]["records"])):
            n = sum(len(record["actions"]) > i for record in doc[label]["rows"])
            prompts, items, _, _ = session.collect(session.batches(arm, label, i), n)
            for prompt, item in zip(prompts, items, strict=True):
                prev = replies.setdefault(tuple(prompt), item)
                if prev != item:
                    raise ValueError("Repeated state with inconsistent output")
    states = p.cases(PANEL)
    if any(tuple(r.prompt) not in replies for r in states):
        raise ValueError("Earlier action changed, replay would not be on policy")
    return [r._replace(output=replies[tuple(r.prompt)]) for r in states]


def marker(arm):
    if arm not in ORDER:
        raise ValueError("Wrong selector")
    return ROOT / (arm + ".json")


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "native": build_stage().built(),
        "control": {"head": key.spec(arm)["key"], "selector": arm},
        "source": read(key.sessions().marker(arm))["digest"],
        "cases": digest(cases(arm)),
        "replay": read(p.marker(PANEL))["digest"],
    }


@cache
def build_stage():
    z = isolated(p)
    z.ROOT, z.BUILD, z.EXE = ROOT, BUILD, ROOT / "prefill"
    z.program = program
    spec, built = z.spec, z.built
    z.spec = lambda: {**spec(), "extension": checksum(SCRIPT)}
    z.built = lambda file=BUILD: built(file)
    return z


@cache
def stage(arm):
    z = isolated(p)
    z.EXE = build_stage().EXE
    z.marker = lambda panel: marker(arm)
    z.config = lambda panel: config(arm)
    z.parent = SimpleNamespace(BOTH=arm, path=fit.path)
    z.cases = lambda panel: cases(arm)
    z.requests = requests
    return z


def checked(arm):
    return stage(arm).checked(PANEL)


def jobs():
    from campaign import Work

    yield Work(
        "key-lock-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (p.BUILD,),
    )
    for arm in ORDER:
        yield Work(
            "key-lock-" + arm,
            marker(arm),
            (*key.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            (BUILD, p.marker(PANEL), key.sessions().marker(arm)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build_stage().build()
        else:
            stage(sys.argv[1]).run(PANEL)
