"""Hold out a different domain, number range, year and comparison wording."""

import random
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_response_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

fit, prior, t = trial.fit, trial.check, trial.t
training, n = prior.training, prior.n
ROOT = training.ROOT / "parcels"
READY = ROOT / "inputs.json"
SCRIPT = "dense_parcel_check.py"
JOINT, TEACHER = prior.JOINT, prior.TEACHER
SEED = 518770
NAMES = (
    "Tern",
    "Grebe",
    "Plover",
    "Heron",
    "Puffin",
    "Avocet",
    "Crane",
    "Ibis",
    "Petrel",
    "Kestrel",
    "Osprey",
    "Curlew",
)
SYSTEM = """You are checking parcel records. A catalog card gives the sample month for a parcel. A scale report gives the maximum package mass in kilograms for one month. Use only the supplied records. All measurements and records are simulated.
Each reply must contain a single action without explanation. You may use at most two lookups. Avoid unnecessary calls.
To get a catalog card, write FACT followed by the parcel name.
To get a scale report, write WEB followed by the sample month in YYYY-MM format.
To submit a result, give YES or NO followed by the card number and the measured mass, separated by spaces. Omit units."""


def cases():
    if len(set(NAMES)) != 12 or set(NAMES).intersection(
        (*prior.NAMES, *training.NAMES, *training.source.NAMES)
    ):
        raise ValueError("Repeated parcel")
    rng = random.Random(SEED)
    months = rng.sample([f"2011-{j:02}" for j in range(1, 13)], 12)
    cards = rng.sample(range(111, 1000), 12)
    centers = rng.sample([10 * a + b for a, b in product((3, 4), range(2, 8))], 12)
    for i, name in enumerate(NAMES):
        center, card, month, other = (
            centers[i],
            str(cards[i]),
            months[i],
            months[(i + 5) % 12],
        )
        for step, side, above in product((-1, 1), (-2, 2), (True, False)):
            op = "over" if above else "at most"
            value = center + step
            lines = [
                f"Was the maximum package mass in the sample month for parcel {name} {op} {center / 10:.1f} kg?",
                f"Scale {other}. Maximum package mass {(center + side) / 10:.1f} kg. Test batch{i:02}.",
                f"Action FACT {name}",
                f"{name} parcel. Sample month {month}. Catalog card {card}.",
                f"Action WEB {month}",
                f"Scale {month}. Maximum package mass {value / 10:.1f} kg. Test run{i:02}.",
                "Lookups remaining: 0. Next action?",
            ]
            q = {
                "system": SYSTEM,
                "user": "\n".join(lines),
                "identity": i,
                "card": card,
                "step": step,
                "above": above,
                "side": side,
                "value": value,
                "gold": "YES" if above == (step > 0) else "NO",
            }
            for form in training.FORMS:
                row = training.add(q, form, SEED)
                row["user"] = row["user"].replace(" exhibit. Sample", " parcel. Sample")
                yield row


def cfg():
    return {
        "script": checksum(Path(__file__)),
        "records": digest(list(cases())),
        "base": prior.cfg(),
        "response": checksum(Path(trial.__file__)),
        "check": read(prior.READY)["digest"],
    }


@lru_cache(maxsize=1)
def validator():
    m = fit.cap.parent.isolated(prior)
    m.cases = cases
    return m


def validate(data):
    validator().validate(data)
    if {tuple(p) for p in data} & {tuple(p) for p, _ in prior.checked()}:
        raise ValueError("Overlapping domain")
    return data


def checked(path=READY):
    data = validate(n.c.load(path, cfg()))
    return [
        (prefix, n.m.cases.WORDS[q["gold"]][0])
        for prefix, q in zip(data, cases(), strict=True)
    ]


def prepare():
    if READY.exists():
        return checked()
    tok = training.tokenizer()
    if training.encode(tok, training.training()) != training.checked():
        raise ValueError("Unrecognized tokenizer")
    data = validate(training.encode(tok, cases()))
    ROOT.mkdir(exist_ok=True, parents=True)
    n.c.save(READY, cfg(), data, checked)
    print("Verified parcel histories", len(data))


def assess(rows, limit):
    return validator().assess(rows, limit)


@lru_cache(maxsize=1)
def stage():
    study = fit.cap.parent.isolated(prior.source)
    study.cases = sys.modules[__name__]
    study.SCRIPT = SCRIPT
    study.ORIGINAL = JOINT
    study.base = SimpleNamespace(
        layout=lambda k, panel: fit.cap.models(k)[2].layout(k, JOINT, panel),
        marker=lambda k, panel: fit.cap.models(k)[2].marker(k, JOINT, panel),
    )
    study.f = fit
    study.RULES = (JOINT, *fit.ARMS)
    study.ARMS = {f"{k}-{a}": (k, a) for a in study.RULES for k in fit.FILES}
    study.ARMS[f"{fit.cap.WIDE}-{JOINT}"] = (fit.cap.WIDE, JOINT)
    study.runner = trial.stage
    return study


def jobs():
    from campaign import Work

    for w in stage().jobs():
        if w.marker == READY:
            yield Work(
                "parcel-mass-inputs",
                READY,
                ("./torch-run", SCRIPT, "inputs"),
                (prior.READY,),
            )
        else:
            yield Work(
                w.key.replace("place-", "parcel-mass-", 1),
                w.marker,
                w.command,
                w.requires,
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            prepare()
        else:
            stage().experiment().run(sys.argv[1])
