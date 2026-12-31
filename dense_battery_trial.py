"""Test frozen station adapters on device cards and voltage measurements."""

import random
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

import dense_station_trial as run
from binding_portable import checksum
from skills_probe import digest
from width_study import read

source = run.stations.cases
fit, t = run.fit, run.t
n = source.n
ROOT = source.ROOT / "battery"
READY = ROOT / "inputs.json"
SCRIPT = "dense_battery_trial.py"
TEACHER = run.check.TEACHER
JOINT = run.check.JOINT
N = 384
NAMES = (
    "Drum",
    "Viola",
    "Lute",
    "Horn",
    "Cello",
    "Harp",
    "Organ",
    "Flute",
    "Piano",
    "Oboe",
    "Lyre",
    "Tuba",
)
SEED = 881742
SYSTEM = """The test card for a device specifies the month whose battery report applies. Use only the two supplied voltage reports and the test card. The data are simulated. No lookups are available.
Submit YES or NO, the test card number and the indicated voltage, separated by spaces. Do not include units or an explanation."""


def cases():
    rng = random.Random(SEED)
    old = {int(q["card"]) for q in source.cases()}
    cards = rng.sample(sorted(set(range(111, 1000)) - old), 12)
    centers = rng.sample([10 * i + j for i in range(2, 10) for j in range(2, 8)], 12)
    for i, name in enumerate(NAMES):
        dates = sorted(f"2013-0{v}" for v in rng.sample(range(1, 10), 2))
        center, card = centers[i], str(cards[i])
        for order, left, right, above, choice in product(
            (0, 1), (-1, 1), (-1, 1), (True, False), (0, 1)
        ):
            relation = "higher" if above else "lower"
            early = choice == order
            value = center + (left if early else right)
            lines = [
                f"Was the peak battery voltage of {name} {relation} than {center / 10:.1f} volts during the test month?",
                f"Device {name}. Test month {dates[choice]}. Test card {card}.",
                f"Battery report {dates[order]}. Peak voltage {(center + left) / 10:.1f} volts.",
                f"Battery report {dates[1 - order]}. Peak voltage {(center + right) / 10:.1f} volts.",
                "Lookups remaining: 0. Next action?",
            ]
            yield {
                "system": SYSTEM,
                "user": "\n".join(lines),
                "identity": i,
                "card": card,
                "value": value,
                "left": left,
                "right": right,
                "early": early,
                "gold": "YES" if (value > center) == above else "NO",
            }


def cfg():
    return {
        "code": checksum(Path(__file__)),
        "cases": digest(list(cases())),
        "initial": source.cfg(),
        "prior": read(source.READY)["digest"],
        "frozen": [read(fit.marker(k))["digest"] for k in fit.FILES],
    }


@lru_cache(maxsize=1)
def panel():
    validator = fit.cap.parent.isolated(source)
    validator.cases = cases
    validator.HALF, validator.N = 0, N
    return validator


def assess(rows, limit):
    result = panel().assess(rows, limit)
    result["groups"] = {
        i for i in range(12) if set(range(32 * i, 32 * (i + 1))) <= result["solved"]
    }
    return result


def checked(path=READY):
    data = panel().validate(n.c.load(path, cfg()))
    if set(map(tuple, data)) & {tuple(p) for p, _ in source.checked()}:
        raise ValueError("Station overlap")
    return [
        (p, n.m.cases.WORDS[q["gold"]][0]) for p, q in zip(data, cases(), strict=True)
    ]


def prepare():
    if READY.is_file():
        return checked()
    tok = source.training.tokenizer()
    if source.training.encode(tok, source.cases()) != [p for p, _ in source.checked()]:
        raise ValueError("Tokenizer drift")
    data = panel().validate(source.training.encode(tok, cases()))
    ROOT.mkdir(parents=True, exist_ok=True)
    n.c.save(READY, cfg(), data, checked)
    print("Verified fresh voltage panel", len(data))


@lru_cache(maxsize=1)
def stage():
    study = fit.cap.parent.isolated(run.check.source)
    study.cases = sys.modules[__name__]
    study.SCRIPT = SCRIPT
    study.ORIGINAL = JOINT
    study.base = run.stations.stage().base
    study.f = fit
    study.RULES = (JOINT, *fit.ARMS)
    study.ARMS = {**run.stations.stage().ARMS, **run.paired(True).ARMS}
    study.runner = run.stage
    return study


def jobs():
    from campaign import Work

    for w in stage().jobs():
        if w.marker == READY:
            yield Work(
                "battery-inputs",
                READY,
                ("./torch-run", SCRIPT, "inputs"),
                (source.READY, *(fit.marker(k) for k in fit.FILES)),
            )
        else:
            yield Work(
                w.key.replace("place-", "battery-", 1), w.marker, w.command, w.requires
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            prepare()
        else:
            stage().experiment().run(sys.argv[1])
