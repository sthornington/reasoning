"""Two independently varied numerical comparisons after the correct lookup history."""

import random
import sys
from itertools import combinations, product
from pathlib import Path
from statistics import fmean

import dense_card_union as u
from binding_portable import checksum
from skills_probe import digest
from width_study import read

m, c, d = u.m, u.c, u.d
ROOT = u.ROOT / "numbers"
INPUTS, FIT, TEST = (ROOT / (k + ".json") for k in ("inputs", "fit", "probe"))
NAMES = [
    "Yellow",
    "Clear",
    "City",
    "Bridge",
    "Gate",
    "Bell",
    "Park",
    "Key",
    "Table",
    "Apple",
    "Ice",
    "Frame",
    "High",
    "Seed",
    "Deep",
    "Cross",
    "Fox",
    "Tree",
    "Heat",
    "Bird",
    "Dog",
    "Book",
    "Earth",
    "Hall",
]
SEED = 1295309
N = 96
YES, NO = m.cases.TOKENS[-2:]
SIGN, WORST, LOW = METHODS = ("signed", "worst", "minimum")


def examples():
    rng = random.Random(SEED)
    names = NAMES.copy()
    rng.shuffle(names)
    g = u.t.v.t.search.c.g
    prior = (
        set(d.NAMES)
        | set(m.cases.NAMES)
        | set(d.e.task.TOPICS)
        | {q["name"] for bench in (g.t.task, g) for q in bench.panel()}
    )
    if len(set(names)) != 24 or prior & set(names):
        raise ValueError("Overlapping identities")
    system = (
        d.e.SYSTEM
        + " All exhibit records and observations in this exercise are simulated."
    )
    centers = [10 * a + b for a, b in product((6, 7), range(2, 8))]
    months = [f"2016-{i:02}" for i in range(1, 13)]
    numbers = rng.sample(range(111, 999), 24)
    for j, name in enumerate(names):
        if j % 12 == 0:
            rng.shuffle(centers)
            rng.shuffle(months)
        center = centers[j % 12]
        month = months[j % 12]
        for axis, step, greater in product((0, 1), (-1, 1), (True, False)):
            reading = center + step if axis == 0 else center
            bound = center if axis == 0 else center - step
            relation = "at least" if greater else "less than"
            text = "\n".join(
                [
                    f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {relation} {bound / 10:.1f}?",
                    "Action FACT " + name,
                    f"{name} exhibit. Sample month {month}. Catalog card {numbers[j]}.",
                    "Action WEB " + month,
                    f"USGS {month}. Maximum magnitude {reading / 10:.1f}. Event simu{j:02}.",
                    "Lookups remaining: 0. Next action?",
                ]
            )
            yield {
                "system": system,
                "user": text,
                "gold": "YES" if (reading >= bound) == greater else "NO",
            }


def validate(data):
    if len(data) != 2 * N or len({tuple(p) for p, _ in data}) != 2 * N:
        raise ValueError("Wrong case count")
    for i in range(0, len(data), 4):
        prompts, labels = zip(*data[i : i + 4], strict=True)
        if labels != (NO, YES, YES, NO):
            raise ValueError("Changing number should reverse comparison")
        for p in prompts:
            if (
                not 8 < len(p) <= 512
                or p[:2] != [1, 17]
                or p[-4:] != [34, 35, 6566, 1058]
                or not all(type(k) is int and 0 <= k < 131072 for k in p)
            ):
                raise ValueError("Wrong template")
        changes = []
        for k in (0, 1):
            diff = [
                (j, x, y)
                for j, (x, y) in enumerate(zip(prompts[k], prompts[k + 2], strict=True))
                if x != y
            ]
            if len(diff) != 1:
                raise ValueError("Changed more than one token")
            changes.append(diff[0][1:])
        if changes[0] != changes[1]:
            raise ValueError("Different substitution")


def config():
    return {
        "program": checksum(Path(__file__)),
        "examples": digest(list(examples())),
        "prior": read(d.INPUTS)["digest"],
        "template": checksum(Path(m.cases.work.s.lessons.n.transfer.__file__)),
    }


def inputs(path=INPUTS):
    data = c.load(path, config())
    validate(data)
    return data


def prepare():
    if INPUTS.exists():
        return inputs()
    from transformers import AutoTokenizer

    live = m.cases.trial.s.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    encode = m.cases.work.s.lessons.n.transfer.encode
    if [encode(tok, q)[0] for q in d.examples()] != [p for p, _ in d.inputs()]:
        raise ValueError("Changed tokenizer")
    data = []
    for q in examples():
        prefix, command = encode(tok, q)
        if command != [*m.cases.WORDS[q["gold"]], tok.eos_token_id]:
            raise ValueError("Changed command")
        data.append([prefix, command[0]])
    validate(data)
    ROOT.mkdir(parents=True, exist_ok=True)
    c.save(INPUTS, config(), data, inputs)
    print("Verified numerical counterfactuals", len(data), flush=True)


def candidates(base):
    m.mask(base)
    picks = list(combinations(sorted(set(u.p.ADAPTED) - set(base)), 2))
    if len(picks) != 66:
        raise ValueError("Eligibility mismatch")
    return {m.mask(base) ^ (1 << a) ^ (1 << b): [a, b] for a, b in picks}


def metrics(xs, rows):
    if not xs or len(xs) % 8 or len(rows) != len(xs):
        raise ValueError("Incomplete numeric panel")
    quartets = []
    for i in range(0, len(xs), 4):
        losses = []
        odds = []
        wins = 0
        for (_, label), (prediction, values) in zip(
            xs[i : i + 4], rows[i : i + 4], strict=True
        ):
            if label not in (YES, NO):
                raise ValueError("Wrong verdict")
            losses.append(values[2 if label == YES else 3])
            odds.append(values[3] - values[2])
            wins += int(prediction == label)
        if [x[1] for x in xs[i : i + 4]] != [NO, YES, YES, NO]:
            raise ValueError("Reversed signs")
        signal = (-odds[0] + odds[1] + odds[2] - odds[3]) / 4
        quartets.append([signal, max(losses), fmean(odds), wins, int(wins == 4)])
    return quartets


def choose(base, xs, data):
    pairs = candidates(base)
    if len(xs) != N or set(data) != {0, m.mask(base), *pairs}:
        raise ValueError("Incomplete fitting sweep")
    estimates = {}
    for key, pair in pairs.items():
        cases = metrics(xs, data[key])
        estimates[tuple(pair)] = (
            fmean(q[0] for q in cases),
            fmean(q[1] for q in cases),
        )
    result = {}
    for name, index, sign in ((SIGN, 0, -1), (WORST, 1, 1), (LOW, 0, 1)):
        pick = min(estimates, key=lambda k, j=index, s=sign: (s * estimates[k][j], k))
        result[name] = sorted([*base, *pick])
    return result


def spec(check):
    return {
        **m.config(),
        **config(),
        "inputs": read(INPUTS)["digest"],
        "exports": read(u.DONE)["digest"],
        "fit": read(FIT)["digest"] if check else None,
    }


def selected():
    base = d.base_layers()
    pairs = candidates(base)
    plans = {**u.plans(), **checked()[0]}
    ids = {
        name: m.mask(base) ^ sum(1 << j for j in set(layers) - set(base))
        for name, layers in plans.items()
    }
    if not set(ids.values()) <= set(pairs):
        raise ValueError("Different budgets")
    return ids


def checked(check=False, path=None):
    base = d.base_layers()
    doc = c.load(path or (TEST if check else FIT), spec(check))
    data = {int(k): v for k, v in doc["raw"].items()}
    if len(data) != len(doc["raw"]):
        raise ValueError("Duplicated intervention")
    for rows in data.values():
        m.validate(rows, 2 * N if check else N)
    if check:
        choices, fitting = checked()
        if set(data) != {0, m.mask(base), *selected().values()} or any(
            rows[:N] != fitting[k] for k, rows in data.items()
        ):
            raise ValueError("Alignment with fit lost")
    else:
        choices = choose(base, inputs()[:N], data)
    if doc["choices"] != choices:
        raise ValueError("Changed numeric selection")
    return choices, data


def run(check):
    path = TEST if check else FIT
    if path.exists():
        return checked(check)
    cfg = spec(check)
    ref = m.mask(d.base_layers())
    if check:
        xs = inputs()
        plans = checked()[0]
        parts = [sorted(set(selected().values()), reverse=True)]
    else:
        xs = inputs()[:N]
        keys = list(candidates(d.base_layers()))
        parts = [keys[:33], keys[33:]]
    files = m.s.verify(m.s.WIDE)
    data = {}
    for index, part in enumerate(parts):
        observed = m.measure(
            files, xs, [0, ref, *part, ref, 0], f"numbers-{path.stem}-{index}", True
        )
        for k, rows in observed.items():
            if data.setdefault(k, rows) != rows:
                raise ValueError("Sweep drift")
    m.s.verify(m.s.WIDE)
    if not check:
        plans = choose(d.base_layers(), xs, data)
    c.save(
        path,
        cfg,
        {"choices": plans, "raw": {str(k): v for k, v in data.items()}},
        lambda p: checked(check, p),
    )
    print("Verified", path.stem, plans, flush=True)


def jobs():
    from campaign import Work

    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_card_numbers.py")
    yield Work(
        "card-numbers-inputs",
        INPUTS,
        ("./torch-run", "dense_card_numbers.py", "inputs"),
        (d.INPUTS,),
    )
    yield Work("card-numbers-fit", FIT, (*cmd, "fit"), (INPUTS, u.DONE))
    yield Work("card-numbers-check", TEST, (*cmd, "check"), (FIT,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            prepare()
        else:
            run({"fit": False, "check": True}[sys.argv[1]])
