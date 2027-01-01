"""Lock the single-prompt interaction files before a new draw with the local 120B teacher."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_entry_confirm as prev
import dense_scale_factor_trial as trial
from binding_portable import checksum
from width_study import read

t, c, d, j = trial.t, trial.c, trial.d, trial.j
SCRIPT = Path(__file__)
ROOT = d.ROOT / "fresh"
SEAL = ROOT / "seed.json"
ARMS = (t.REF, d.SOURCE, c.BASE, *d.ARMS[1:], c.RESET)


def deployment(m):
    if m == t.REF:
        return t.deployment(m)
    if m == d.SOURCE:
        return d.tr.deployment(m)
    if m in (c.BASE, c.RESET):
        return d.deployment(d.ZERO)
    return d.deployment(m)


def generate(seed):
    return {
        t.s.TEST: [
            q._replace(uid="rank-" + q.uid, group="rank-" + q.group)
            for q in t.generate(seed)[t.s.TEST]
        ]
    }


def spec():
    return {
        **t.spec(),
        "generator": checksum(t.SCRIPT),
        "replication": checksum(SCRIPT),
        "frozen": [
            read(k)["digest"]
            for k in (
                d.READY,
                d.HELD,
                prev.SEAL,
                t.SEAL,
                *(trial.stage(n).marker(c.RESET) for n in trial.source.PRIMARY),
            )
        ],
        "deployments": {m: deployment(m)[1] for m in ARMS},
    }


@cache
def study():
    runner = j.d.previous.isolate(t)
    runner.SCRIPT, runner.ROOT, runner.SEAL = SCRIPT, ROOT, SEAL
    runner.ARMS = ARMS
    runner.spec, runner.generate, runner.deployment = spec, generate, deployment
    return runner


def distinct():
    data = study().panel().study()[t.s.TEST]
    old = {q.prompt for panel in t.s.study().values() for q in panel}
    for panel in (
        t.d.t.rep.x.panel().study()[t.s.TEST],
        t.panel().study()[t.s.TEST],
        t.generate(prev.next_step.SEED)[t.s.TEST],
        prev.distinct(),
    ):
        old.update(q.prompt for q in panel)
    if (
        len(data) != t.N
        or len({q.prompt for q in data}) != t.N
        or any(q.prompt in old for q in data)
        or len(d.p.groups(data)) != 96
    ):
        raise ValueError("Question overlap or incomplete panel")
    return data


def seal():
    d.checked(verify=True)
    for m in (t.REF, d.SOURCE):
        _, ref, paths = deployment(m)
        d.tr.r.t.a.verify(ref, paths)
    study().panel().freeze()
    distinct()


def jobs():
    from campaign import Work

    deps = [
        d.READY,
        d.HELD,
        *(trial.stage(n).marker(c.RESET) for n in trial.source.PRIMARY),
    ]
    yield Work(
        "factor-fresh-seal", SEAL, ("python3", "-B", SCRIPT.name, "seal"), tuple(deps)
    )
    for mode in (t.DIRECT, t.TEACHER, t.LONG):
        for item in study().jobs(mode):
            yield Work(
                item.key.replace("recipient-transfer-", "factor-fresh-"),
                item.marker,
                item.command,
                tuple(dict.fromkeys((*deps, *item.requires))),
            )
            deps.append(item.marker)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode = sys.argv[1]
        if mode == "seal":
            seal()
        else:
            distinct()
            if mode == t.TEACHER:
                study().teacher().run()
            else:
                study().student().run(sys.argv[2], mode)
