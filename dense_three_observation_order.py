"""Cross the requested month with record order and the comparison on new inputs."""

import sys
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_three_observation_trial as previous
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit = previous.fit
ROOT = fit.ROOT / "requested"
READY = ROOT / "held.json"
source = fit.parent.panel
p = isolated(source)
p.SCRIPT, p.ROOT = SCRIPT, ROOT
p.REF, p.DEST = ROOT / "direct.json", ROOT / "long.json"
p.direct.REF, p.direct.SCRIPT, p.long.SCRIPT, p.long.DEST = (
    p.REF,
    SCRIPT,
    SCRIPT,
    p.DEST,
)
ORDER = fit.ORDER
TEST = 384


def examples(names):
    if len(names) != 36 or len({n for group in names for n in group}) != 108:
        raise ValueError("Invalid subject bank")
    rows = []
    system = p.source.data.d.c.s.base.source.e.SYSTEM
    for i, group in enumerate(names[24:]):
        name = group[1]
        # Date order, chronological order and direction of the answer vary independently.
        dates = [
            f"{2001 + i:04d}-{1 + i % 12:02d}",
            f"{2014 + i:04d}-{1 + (i + 5) % 12:02d}",
        ]
        if i % 2:
            dates.reverse()
        cutoff = 54 + (7 * i) % 30
        values = [f"{(cutoff - 3) / 10:.1f}", f"{(cutoff + 3) / 10:.1f}"]
        evidence = [
            f"USGS {dates[k]}. Maximum magnitude {values[k]}. Event us{230 + 2 * i + k}."
            for k in (0, 1)
        ]
        card = 562 + i
        for word, unit, order, side, above in product(range(2), repeat=5):
            op = source.PHRASES[(0, 2)[word]][side]
            threshold = ("magnitude " if unit else "") + f"{cutoff / 10:.1f}"
            date = dates[above]
            ask = f"In the month assigned to the {name} exhibit, was the largest global earthquake {op} {threshold}?"
            lines = [
                ask,
                f"Action FACT {name}",
                f"{name} exhibit. Sample month {date}. Catalog card {card}.",
                f"Action WEB {date}",
                evidence[order],
                evidence[1 - order],
                "Lookups remaining: 0. Next action?",
            ]
            answer = "YES" if side != above else "NO"
            rows.append(
                {
                    "system": system,
                    "user": "\n".join(lines),
                    "gold": f"{answer} {card} {values[above]}",
                    "subject": i,
                    "word": word,
                    "unit": unit,
                    "order": order,
                    "side": side,
                    "above": above,
                    "cutoff": cutoff,
                }
            )
    return validate(rows)


def validate(qs):
    if len(qs) != TEST or len({q["user"] for q in qs}) != TEST:
        raise ValueError("Missing order conditions")
    for i, q in enumerate(qs):
        key = tuple(q[k] for k in ("subject", "word", "unit", "order", "side", "above"))
        if key != (i // 32, i // 16 % 2, i // 8 % 2, i // 4 % 2, i // 2 % 2, i % 2):
            raise ValueError("Wrong pairing")
        s = q["user"].splitlines()
        month = s[3].split()[-1]
        mate = qs[i ^ 1]["user"].splitlines()
        swapped = qs[i ^ 4]["user"].splitlines()
        gold = q["gold"].split()
        hits = [line for line in s[4:6] if line.startswith("USGS " + month + ".")]
        if (
            len(s) != 7
            or len(hits) != 1
            or ("month " + month + ".") not in s[2]
            or f"card {gold[1]}." not in s[2]
            or f"magnitude {gold[2]}." not in hits[0]
            or (round(float(gold[2]) * 10) > q["cutoff"]) != q["above"]
            or gold[0] != ("YES" if q["above"] != q["side"] else "NO")
            or mate[:2] + mate[4:] != s[:2] + s[4:]
            or mate[3] == s[3]
            or s[2].replace(month, mate[3].split()[-1]) != mate[2]
            or swapped != s[:4] + s[4:6][::-1] + s[6:]
            or qs[i ^ 4]["gold"] != q["gold"]
            or qs[i ^ 2]["user"].splitlines()[1:] != s[1:]
        ):
            raise ValueError("Changed evidence or inconsistent target")
    return qs


@cache
def panel():
    qs = examples(p.source.data.checked()["names"])
    if {q["user"] for q in qs} & {q["user"] for q in source.panel()}:
        raise ValueError("Overlapping transfer histories")
    return qs


p.panel = panel
original = p.config


def spec(training):
    return {**original(training), "engine_script": checksum(source.SCRIPT)}


p.config = p.direct.config = spec


@cache
def cases():
    return [(fit.cap.old.ids(q), q) for q in panel()]


trial = isolated(previous.previous.prior)
trial.SCRIPT, trial.ROOT, trial.READY = SCRIPT, ROOT, READY
trial.cap = SimpleNamespace(
    panel=p, TRAIN=0, N=TEST, cases=cases, STORE=p.STORE, READY=fit.READY
)
trial.fit, trial.ORDER = fit, ORDER
trial.native = previous.trial.native


def config():
    fit.checked()
    return {
        "source": checksum(SCRIPT),
        "inputs": digest(cases()),
        "loader": checksum(previous.previous.prior.SCRIPT),
        "parent": checksum(source.SCRIPT),
        "weights": read(fit.READY)["digest"],
        "native": trial.native.built(),
        "deployment": fit.cap.z.h.s.w.fit.cap.runner().deployment(fit.C)[1],
    }


def parse(a):
    collect = trial.stage.stage(trial.TOOLS).collect
    ids, raw, sec, rss = collect(trial.path(a), TEST)
    if (
        len(set(map(tuple, ids))) != TEST
        or any(len(fit.cap.old.trace.decimals(seq)) != 3 for seq in ids)
        or (a != fit.BASE and trial.hashes(a)[1] != trial.hashes(fit.BASE)[1])
    ):
        raise ValueError("Misaligned ordered inputs")
    return raw, sec, rss


trial.config, trial.parse = config, parse
held = trial.held


def jobs():
    j = trial.held_job()
    yield replace(
        j,
        key="observation-order-held",
        requires=(trial.native.BUILD, fit.READY, previous.READY),
    )
    for t in p.jobs():
        yield replace(
            t,
            key=t.key.replace("mobile-teacher-", "observation-order-"),
            requires=t.requires + (READY,),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"held": trial.run, "direct": p.run_direct, "long": p.long.run}[sys.argv[1]]()
