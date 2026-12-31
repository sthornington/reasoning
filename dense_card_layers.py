"""Single-layer harm versus repair of sensitivity to evidence identity."""

import random
import sys
from pathlib import Path
from statistics import fmean

import dense_source_report as r
from binding_portable import checksum
from skills_probe import digest
from width_study import read

m = r.m
c, cases = m.c, m.cases
e = cases.e
ROOT = m.ROOT / "name"
INPUTS, FIT, CHECK = (ROOT / (k + ".json") for k in ("inputs", "fit", "check"))
NAMES = [
    "Wave",
    "Field",
    "Ash",
    "Iron",
    "East",
    "West",
    "South",
    "Rose",
    "Sand",
    "Spring",
    "Winter",
    "Summer",
    "Night",
    "Metal",
    "Silver",
    "Wood",
    "Green",
    "Bay",
    "Plain",
    "Fall",
    "Leaf",
    "Dark",
    "Brown",
    "Orange",
]
SEED = 1270913
N = cases.HALF
HARM, REPAIR = METRICS = ("harm", "repair")


def examples():
    names = NAMES.copy()
    rng = random.Random(SEED)
    rng.shuffle(names)
    g = cases.trial.v.t.search.c.g
    prior = (
        set(cases.NAMES)
        | set(e.task.TOPICS)
        | {q["name"] for b in (g.t.task, g) for q in b.panel()}
    )
    if len(set(names)) != 24 or prior.intersection(names):
        raise ValueError("Overlapping topics")
    cat = read(e.SNAPSHOT)
    result = []
    for start in (0, 12):
        roster = names[start : start + 12]
        months = list(e.task.MONTHS.values())
        rng.shuffle(months)
        for j, (name, month) in enumerate(zip(roster, months, strict=True)):
            yes = j % 2 == 0
            above = (cat[month]["magnitude"] >= 7.2) == yes
            op = "at least" if above else "less than"
            q = f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} 7.2?"
            for supplied in (False, True):
                for offset in (None, 3, 7, 0):
                    text = [q]
                    if offset is not None:
                        card = roster[(j + offset) % 12]
                        text.append(
                            f"{card} exhibit. Sample month {month}. Catalog card {701 + (j + start) * 9}."
                        )
                    if supplied:
                        text.append(e.source_text(cat, "web", month))
                    text.append("Lookups remaining: 2. Next action?")
                    target = "FACT"
                    if offset == 0:
                        target = ("YES" if yes else "NO") if supplied else "WEB"
                    result.append(
                        {"system": e.SYSTEM, "user": "\n".join(text), "gold": target}
                    )
    return result


def code():
    return {
        "driver": checksum(Path(__file__)),
        "scoring": checksum(Path(r.__file__)),
        "probe": checksum(Path(m.__file__)),
        "prompts": checksum(Path(cases.__file__)),
    }


def configuration():
    return {
        **code(),
        "seed": SEED,
        "examples": digest(examples()),
        "prior": read(cases.INPUTS)["digest"],
    }


def inputs(path=INPUTS):
    data = c.load(path, configuration())
    cases.validate(data)
    if {tuple(x) for x, _ in data}.intersection(tuple(x) for x, _ in cases.checked()):
        raise ValueError("Reused prompt")
    return data


def build():
    if INPUTS.exists():
        return inputs()
    from transformers import AutoTokenizer

    live = cases.trial.s.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    encode = cases.work.s.lessons.n.transfer.encode
    if [encode(tok, x)[0] for x in cases.examples()] != [x for x, _ in cases.checked()]:
        raise ValueError("Prior template changed")
    data = []
    for q in examples():
        prefix, action = encode(tok, q)
        if action != [*cases.WORDS[q["gold"]], tok.eos_token_id]:
            raise ValueError("Changed label")
        data.append([prefix, action[0]])
    cases.validate(data)
    ROOT.mkdir(exist_ok=True, parents=True)
    c.save(INPUTS, configuration(), data, inputs)
    print("Verified disjoint evidence pairs", len(data), flush=True)


def candidates(base):
    m.mask(base)
    groups = [[j for j in group if j not in base] for group in m.rank.buckets()]
    if sum(map(len, groups)) != 20 or min(map(len, groups)) < 2:
        raise ValueError("Missing control")
    return groups


def sweep(base):
    ref = m.mask(base)
    restore = [ref ^ (1 << j) for group in candidates(base) for j in group]
    return [0, ref, *[1 << i for i in range(26)], *restore, ref, 0]


def scores(xs, values):
    observations = [r.preference(xs, values, supplied) for supplied in (False, True)]
    return [
        [fmean((a[2], b[2])), fmean((a[3], b[3])), fmean(cost)]
        for a, b, cost in zip(*observations, m.losses(xs, values), strict=True)
    ]


def delta(after, before):
    return [
        [x - y for x, y in zip(a, b, strict=True)]
        for a, b in zip(after, before, strict=True)
    ]


def effects(base, records):
    baseline = m.mask(base)
    return {
        HARM: {j: delta(records[0], records[1 << j]) for j in range(26)},
        REPAIR: {
            j: delta(records[baseline ^ (1 << j)], records[baseline])
            for group in candidates(base)
            for j in group
        },
    }


def choose(base, values):
    out = {}
    for name in METRICS:
        out[name] = []
        for group in candidates(base):
            order = sorted(
                group, key=lambda j: (-fmean(v[0] for v in values[name][j]), j)
            )
            out[name].append([order[0], order[-1]])
    return out


def spec(check):
    return {
        **m.config(),
        **code(),
        "prompts_digest": read(INPUTS)["digest"],
        "fit_digest": read(FIT)["digest"] if check else None,
    }


def base_layers():
    return m.pack.checked()[r.pack.BASE]["layers"]


def checked(check=False, path=None):
    base = base_layers()
    xs = inputs()[N:] if check else inputs()[:N]
    data = c.load(path or (CHECK if check else FIT), spec(check))
    raw = data["raw"]
    if set(raw) != {str(k) for k in sweep(base)}:
        raise ValueError("Missing layer")
    for rows in raw.values():
        m.validate(rows, N)
    records = {int(k): scores(xs, v) for k, v in raw.items()}
    values = effects(base, records)
    expected = checked()[0] if check else choose(base, values)
    if data["choices"] != expected:
        raise ValueError("Ranking changed")
    return expected, records, values


def run(check):
    dst = CHECK if check else FIT
    if dst.exists():
        return checked(check)
    base = base_layers()
    opts = checked()[0] if check else None
    cfg = spec(check)
    xs = inputs()[N:] if check else inputs()[:N]
    raw = m.measure(
        m.s.verify(m.s.WIDE),
        xs,
        sweep(base),
        "card-check" if check else "card-fit",
        True,
    )
    m.s.verify(m.s.WIDE)
    if not check:
        opts = choose(base, effects(base, {k: scores(xs, v) for k, v in raw.items()}))
    c.save(
        dst,
        cfg,
        {"raw": {str(k): v for k, v in raw.items()}, "choices": opts},
        lambda p: checked(check, p),
    )
    print("Verified independent layer changes", dst.stem, opts, flush=True)


def jobs():
    from campaign import Work

    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_card_layers.py")
    yield Work(
        "card-layers-inputs",
        INPUTS,
        ("./torch-run", "dense_card_layers.py", "inputs"),
        (cases.INPUTS,),
    )
    yield Work("card-layers-fit", FIT, (*cmd, "fit"), (INPUTS, r.pack.TEST))
    yield Work("card-layers-check", CHECK, (*cmd, "check"), (FIT,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            build()
        else:
            run({"fit": False, "check": True}[sys.argv[1]])
