"""Freeze the two paired edits and cross relation with operand order."""

import random
import sys
from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path

import dense_polar_trial as paired
from binding_portable import checksum
from skills_probe import digest
from width_study import read

run = paired.driver(paired.training.LARGE)
source, fit, t = run.stations.cases, run.fit, run.t
n = source.n
ROOT = source.ROOT / "operands"
READY = ROOT / "inputs.json"
SCRIPT = "dense_operand_trial.py"
TEACHER, JOINT = run.check.TEACHER, run.check.JOINT
N = 384
SEED = 231474
NAMES = (
    "Quartz",
    "Ruby",
    "Onyx",
    "Slate",
    "Jade",
    "Opal",
    "Garnet",
    "Marble",
    "Topaz",
    "Beryl",
    "Agate",
    "Flint",
)


def cases():
    rng = random.Random(SEED)
    if len(set(NAMES)) != 12 or set(NAMES) & {
        *source.NAMES,
        *source.training.NAMES,
        *source.prior.NAMES,
    }:
        raise ValueError("Overlapping stations")
    old = {int(q["card"]) for q in source.cases()}
    cards = rng.sample(sorted(set(range(111, 1000)) - old), 12)
    centers = rng.sample([i * 10 + j for i in range(2, 10) for j in range(3, 7)], 12)
    for station, name in enumerate(NAMES):
        months = sorted(f"2015-0{v}" for v in rng.sample(range(1, 10), 2))
        center = centers[station]
        card = str(cards[station])
        for sign in (-1, 1):
            steps = (sign * rng.randint(1, 3), -sign * rng.randint(1, 3))
            for order, choice, reverse, above in product(
                (0, 1), (0, 1), (False, True), (True, False)
            ):
                word = "over" if above else "below"
                step = steps[choice]
                a = "the maximum water depth in the sample month"
                b = f"the {center / 10:.1f}-meter mark"
                if reverse:
                    a, b = b, a
                lines = [
                    f"At station {name}, was {a} {word} {b}?",
                    f"Station {name}. Sample month {months[choice]}. Catalog card {card}.",
                    *(
                        f"Report {months[j]}. Maximum water depth {(center + steps[j]) / 10:.1f} meters."
                        for j in (order, 1 - order)
                    ),
                    "Lookups remaining: 0. Next action?",
                ]
                yield {
                    "system": source.SYSTEM,
                    "user": "\n".join(lines),
                    "identity": station,
                    "card": card,
                    "value": center + step,
                    "gold": "YES" if ((step > 0) == above) ^ reverse else "NO",
                    "reverse": reverse,
                    "above": above,
                    "choice": choice,
                    "order": order,
                    "step": step,
                    "left": steps[order],
                    "right": steps[1 - order],
                    "early": order == choice,
                }


def cfg():
    return {
        "study": checksum(Path(__file__)),
        "data": digest(list(cases())),
        "prior": source.cfg(),
        "original": read(source.READY)["digest"],
        "frozen": [read(fit.marker(k))["digest"] for k in fit.FILES],
    }


def validate(xs):
    if (
        len(xs) != N
        or len(set(map(tuple, xs))) != N
        or any(not 5 < len(p) <= 512 for p in xs)
    ):
        raise ValueError("Wrong operand histories")
    qs = list(cases())
    for i, (q, x) in enumerate(zip(qs, xs, strict=True)):
        if Counter(x) != Counter(xs[i ^ 2]):
            raise ValueError("Operand swap changed token multiset")
        for bit, count in ((1, 1), (4, 1), (8, 4)):
            if sum(a != b for a, b in zip(x, xs[i ^ bit], strict=True)) != count:
                raise ValueError("Unexpected relation, card or order tokens")
        for bit in (1, 2, 3, 4, 8):
            other = qs[i ^ bit]
            if (
                (q["gold"] == other["gold"]) != (bit in (3, 8))
                or (q["value"] == other["value"]) != (bit != 4)
                or q["card"] != other["card"]
                or (
                    bit <= 3
                    and q["user"].splitlines()[1:] != other["user"].splitlines()[1:]
                )
            ):
                raise ValueError("Broken counterfactual")
    return xs


def checked(path=READY):
    xs = validate(source.n.c.load(path, cfg()))
    if set(map(tuple, xs)) & {tuple(p) for p, _ in source.checked()}:
        raise ValueError("Reused station")
    return [
        (p, source.n.m.cases.WORDS[q["gold"]][0])
        for p, q in zip(xs, cases(), strict=True)
    ]


def prepare():
    if READY.exists():
        return checked()
    tok = source.training.tokenizer()
    encode = source.training.encode
    if encode(tok, source.cases()) != [p for p, _ in source.checked()]:
        raise ValueError("Changed tokenizer")
    xs = validate(encode(tok, cases()))
    ROOT.mkdir(parents=True, exist_ok=True)
    source.n.c.save(READY, cfg(), xs, checked)
    print("Matched all operand quartets", N // 4, flush=True)


def complete(hits, size):
    return {i for i in range(0, N, size) if set(range(i, i + size)) <= hits}


def assess(rows, limit):
    scores = {k: set() for k in ("valid", "correct", "cited", "solved")}
    for i, (q, r) in enumerate(zip(cases(), rows, strict=True)):
        verdict, cited, solved = source.training.source.score(q, r, limit)
        for key, hit in (
            ("valid", verdict),
            ("correct", verdict == q["gold"]),
            ("cited", cited),
            ("solved", solved),
        ):
            if hit:
                scores[key].add(i)
    scores.update(
        signs=complete(scores["correct"], 4),
        quartets=complete(scores["solved"], 4),
        both=complete(scores["solved"], 8),
        groups=complete(scores["solved"], 32),
    )
    return scores


@cache
def stage():
    study = fit.cap.parent.isolated(run.check.source)
    study.cases = sys.modules[__name__]
    study.SCRIPT = SCRIPT
    study.ORIGINAL = JOINT
    study.base = run.stations.stage().base
    study.f = fit
    study.RULES = (JOINT, fit.PRODUCT, fit.DIRECT, fit.FREE, fit.OFF, fit.RESET)
    study.ARMS = {f"{k}-{arm}": (k, arm) for arm in study.RULES for k in fit.FILES}
    study.runner = run.stage
    return study


def jobs():
    from campaign import Work

    for w in stage().jobs():
        if w.marker == READY:
            yield Work(
                "role-swap-inputs",
                READY,
                (
                    "flock",
                    ".local/action-fit.lock",
                    "./run-block-cut",
                    "--operands",
                    "inputs",
                ),
                (source.READY, *(fit.marker(k) for k in fit.FILES)),
            )
        else:
            yield Work("role-swap-" + w.command[-1], w.marker, w.command, w.requires)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            prepare()
        else:
            stage().experiment().run(sys.argv[1])
