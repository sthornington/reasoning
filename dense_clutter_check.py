"""Held-out paired evidence and fully generated responses for context matching."""

import random
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_clutter_trial as trial
import dense_place_trial as source
from binding_portable import checksum
from skills_probe import digest
from width_study import read

fit, t = trial.fit, trial.t
training = fit.cap.cases
n = training.n
ROOT = training.ROOT / "fresh"
READY = ROOT / "contexts.json"
SCRIPT = "dense_clutter_check.py"
SEED = 718453
NAMES = (
    "Tanzanite",
    "Quartzite",
    "Ametrine",
    "Stilbite",
    "Andalusite",
    "Brookite",
    "Epidote",
    "Azurite",
    "Titanite",
    "Spinel",
    "Ulexite",
    "Aegirine",
)
TEACHER = source.TEACHER
JOINT = trial.original.joint
RULES = (JOINT, *fit.ARMS)


def cases():
    others = (
        source.cases.month.prior()
        | set(source.cases.month.NAMES)
        | set(source.cases.NAMES)
        | set(training.source.NAMES)
        | set(training.NAMES)
    )
    if set(NAMES) & others or len(set(NAMES)) != 12:
        raise ValueError("Repeated exhibit")
    rng = random.Random(SEED)
    months = rng.sample([f"2004-{i:02}" for i in range(1, 13)], 12)
    codes = rng.sample(range(111, 1000), 12)
    centers = rng.sample([10 * j + i for j in (6, 7) for i in range(2, 8)], 12)
    for i, name in enumerate(NAMES):
        center, card, month, other = (
            centers[i],
            str(codes[i]),
            months[i],
            months[(i + 7) % 12],
        )
        for step, side, above in product((-1, 1), (-2, 2), (True, False)):
            relation = "at or above" if above else "below"
            value = center + step
            question = f"For exhibit {name}, did the worldwide maximum earthquake magnitude in the specified month fall {relation} {center / 10:.1f}?"
            lines = [
                question,
                f"USGS {other}. Maximum magnitude {(center + side) / 10:.1f}. Event ref{i:02}.",
                f"Action FACT {name}",
                f"{name} exhibit. Sample month {month}. Catalog card {card}.",
                f"Action WEB {month}",
                f"USGS {month}. Maximum magnitude {value / 10:.1f}. Event sample{i:02}.",
                "Lookups remaining: 0. Next action?",
            ]
            q = {
                "system": n.d.e.SYSTEM
                + " All exhibit records and observations in this exercise are simulated.",
                "user": "\n".join(lines),
                "identity": i,
                "card": card,
                "value": value,
                "step": step,
                "side": side,
                "above": above,
                "gold": "YES" if above == (step > 0) else "NO",
            }
            for form in training.FORMS:
                yield training.add(q, form, SEED)


def cfg():
    return {
        "code": checksum(Path(__file__)),
        "examples": digest(list(cases())),
        "source": checksum(Path(training.__file__)),
        "score": checksum(Path(training.source.__file__)),
        "tokenizer": read(training.READY)["digest"],
    }


def key(q):
    return q["identity"], q["step"], q["side"], q["above"]


def changed(a, b):
    positions = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if len(positions) != 1:
        raise ValueError("More or fewer than one changed digit")
    return positions[0]


def validate(data):
    if len(data) != 288 or len({tuple(p) for p in data}) != len(data):
        raise ValueError("Repeated held-out tokens")
    if {tuple(q) for q in data} & {tuple(q) for q in training.checked()}:
        raise ValueError("Training overlap")
    positions = {}
    changes = []
    for index, (q, p) in enumerate(zip(cases(), data, strict=True)):
        if index % 3 == 0:
            changes.append(training.check_tokens(*data[index : index + 3]))
        positions[(q["form"], *key(q))] = p
    if any(c != changes[0] for c in changes):
        raise ValueError("Different treatment")
    for form, i, above in product(training.FORMS, range(12), (False, True)):
        extra = [
            changed(positions[form, i, d, -2, above], positions[form, i, d, 2, above])
            for d in (-1, 1)
        ]
        sample = [
            changed(positions[form, i, -1, s, above], positions[form, i, 1, s, above])
            for s in (-2, 2)
        ]
        if not extra[0] == extra[1] < sample[0] == sample[1]:
            raise ValueError("Unexpected digit order")
    return data


def checked(path=READY):
    # The boundary runner checks each native tokenization against its prefix.
    tokens = validate(n.c.load(path, cfg()))
    return [
        (prefix, n.m.cases.WORDS[q["gold"]][0])
        for prefix, q in zip(tokens, cases(), strict=True)
    ]


def prepare():
    if READY.exists():
        return checked()
    tok = training.tokenizer()
    if training.encode(tok, training.training()) != training.checked():
        raise ValueError("Changed tokenizer")
    data = training.encode(tok, cases())
    ROOT.mkdir(exist_ok=True, parents=True)
    n.c.save(READY, cfg(), data, checked)
    print("Verified matched new questions", len(data), flush=True)


def assess(rows, limit):
    hit = {
        form: {
            "solved": set(),
            "cited": set(),
            "yes": set(),
            "answered": set(),
            "right": set(),
        }
        for form in training.FORMS
    }
    for q, r in zip(cases(), rows, strict=True):
        v, ground, ok = training.source.score(q, r, limit)
        cur = hit[q["form"]]
        for label, active in (
            ("solved", ok),
            ("cited", ground),
            ("yes", v == "YES"),
            ("answered", v),
            ("right", v == q["gold"]),
        ):
            if active:
                cur[label].add(key(q))
    for rec in hit.values():
        rec["groups"] = {
            i for i in range(12) if sum(j[0] == i for j in rec["solved"]) == 8
        }
    hit["groups"] = set.intersection(*(v["groups"] for v in hit.values()))
    return hit


@lru_cache(maxsize=1)
def stage():
    inst = trial.parent.isolated(source)
    inst.cases = sys.modules[__name__]
    inst.SCRIPT = SCRIPT
    inst.ORIGINAL = JOINT
    inst.base = SimpleNamespace(
        layout=lambda k, panel: trial.stage(k).action.layout(k, JOINT, panel),
        marker=lambda k, panel: trial.stage(k).action.marker(k, JOINT, panel),
    )
    inst.f = fit
    inst.RULES = RULES
    inst.ARMS = {f"{k}-{arm}": (k, arm) for arm in RULES for k in fit.FILES}
    inst.runner = trial.stage
    return inst


def jobs():
    from campaign import Work

    for w in stage().jobs():
        cmd = w.command if w.marker != READY else ("./torch-run", SCRIPT, "inputs")
        needs = w.requires if w.marker != READY else (training.READY,)
        yield Work(w.key.replace("place-", "clutter-fresh-", 1), w.marker, cmd, needs)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            prepare()
        else:
            stage().experiment().run(sys.argv[1])
