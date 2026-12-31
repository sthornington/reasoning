"""Which number acts as a comparison operand in a fixed evidence history?"""

import random
import sys
from itertools import product
from pathlib import Path
from statistics import fmean

import dense_boundary_cases as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

n = b.n
u, c, m = n.u, n.c, n.m
ROOT = n.ROOT / "axes"
INPUTS, BASE, FIT, TEST = (
    ROOT / (s + ".json") for s in ("inputs", "wide", "fit", "check")
)
N = 192
NAMES = (
    "Willow",
    "Orchid",
    "Moss",
    "Acorn",
    "Cherry",
    "Bamboo",
    "Heather",
    "Tulip",
    "Lily",
    "Clover",
    "Reed",
    "Fern",
    "Lotus",
    "Spruce",
    "Walnut",
    "Olive",
)
SEED = 1491739
BOTH, VALUE, BOUND = SETTINGS = ("both", "value", "threshold")
BEST, WORST, LOW = METHODS = ("invariant", "maximum-loss", "weak")
STRIDE = 24


def examples():
    prior = {q["user"].split()[1].rstrip(".") for q in b.cases()}
    g = u.t.v.t.search.c.g
    for book in (g.book, g.t.task.book, u.t.v.t.search.season.b.load()):
        prior.update(book.TOPICS)
    for names in (b.NAMES, n.NAMES, n.d.NAMES, m.cases.NAMES, n.d.e.task.TOPICS):
        prior.update(names)
    if len(set(NAMES)) != 16 or not prior.isdisjoint(NAMES):
        raise ValueError("Used identity")
    rng = random.Random(SEED)
    names = list(NAMES)
    rng.shuffle(names)
    cards = rng.sample(range(111, 999), 16)
    centers = [10 * a + h for a, h in product((6, 7), range(3, 7))]
    months = [f"2014-{j:02}" for j in range(1, 13)]
    system = next(b.cases())["system"]
    for j, name in enumerate(names):
        if j % 8 == 0:
            rng.shuffle(centers)
            rng.shuffle(months)
        v = centers[j % 8]
        month, extra = months[j % 8], months[(j % 8 + 4) % 12]
        for setting, t, s, above in product(SETTINGS, (-1, 1), (-1, 1), (True, False)):
            threshold = v + t * {BOTH: 1, VALUE: 3, BOUND: 2}[setting]
            nuisance = (
                threshold + s
                if setting == BOUND
                else v + s * (3 if setting == BOTH else 1)
            )
            op = "at least" if above else "less than"
            yield {
                "system": system,
                "user": "\n".join(
                    [
                        f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {threshold / 10:.1f}?",
                        f"USGS {extra}. Maximum magnitude {nuisance / 10:.1f}. Event mock{j:02}.",
                        "Action FACT " + name,
                        f"{name} exhibit. Sample month {month}. Catalog card {cards[j]}.",
                        "Action WEB " + month,
                        f"USGS {month}. Maximum magnitude {v / 10:.1f}. Event test{j:02}.",
                        "Lookups remaining: 0. Next action?",
                    ]
                ),
                "gold": "YES" if (v >= threshold) == above else "NO",
                "values": (v, threshold, nuisance),
            }


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "history": b.cfg(),
        "examples": digest(list(examples())),
        "prior": read(b.READY)["digest"],
    }


def validate(rows):
    if len(rows) != 2 * N or len({tuple(p) for p, _ in rows}) != 2 * N:
        raise ValueError("Incomplete or repeated histories")
    gold = (n.YES, n.NO, n.YES, n.NO, n.NO, n.YES, n.NO, n.YES)
    for i, (prompt, label) in enumerate(rows):
        if (
            not 8 < len(prompt) <= 512
            or prompt[:2] != [1, 17]
            or prompt[-4:] != [34, 35, 6566, 1058]
            or label != gold[i % 8]
            or not all(type(k) is int and 0 <= k < 131072 for k in prompt)
        ):
            raise ValueError("Wrong question or label")

    def diff(i, j):
        return [
            k
            for k, (x, y) in enumerate(zip(rows[i][0], rows[j][0], strict=True))
            if x != y
        ]

    for first in range(0, 2 * N, STRIDE):
        for a in (0, 1):
            start = first + a
            threshold = diff(start, start + 4)
            extra = diff(start, start + 2)
            if len(threshold) != 1 or len(extra) != 1 or threshold[0] >= extra[0]:
                raise ValueError("Multiple changes")
            for j in (start, start + 8, start + 16):
                for k in (j, j + 4):
                    if diff(k, k + 2) != extra:
                        raise ValueError("Wrong nuisance edit")
                for k in (j, j + 2):
                    if diff(k, k + 4) != (
                        threshold if j < start + 16 else threshold + extra
                    ):
                        raise ValueError("Wrong threshold edit")
            for j in range(start + 2, start + STRIDE, 2):
                if not set(diff(start, j)) <= set(threshold + extra):
                    raise ValueError("Changed history")
    return rows


def inputs(file=INPUTS):
    return validate(c.load(file, cfg()))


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
    if [encode(tok, q)[0] for q in b.cases()] != [p for p, _ in b.checked()]:
        raise ValueError("Tokenizer changed")
    rows = []
    for q in examples():
        prompt, command = encode(tok, q)
        if command != [*m.cases.WORDS[q["gold"]], tok.eos_token_id]:
            raise ValueError("Changed verdict")
        rows.append([prompt, command[0]])
    ROOT.mkdir(exist_ok=True, parents=True)
    c.save(INPUTS, cfg(), rows, inputs)
    print("Verified one-token changes", len(rows), flush=True)


def metrics(xs, rows):
    if len(xs) != len(rows) or not xs or len(xs) % STRIDE:
        raise ValueError("Wrong axis panel")
    by_setting = {k: [] for k in SETTINGS}
    for i in range(0, len(xs), 8):
        losses = []
        signed = []
        shifts = []
        chosen = []
        for (_, gold), (action, values) in zip(
            xs[i : i + 8], rows[i : i + 8], strict=True
        ):
            z = values[3] - values[2]
            losses.append(values[2 if gold == n.YES else 3])
            signed.append(z if gold == n.YES else -z)
            chosen.append(action)
            shifts.append(z)
        matched = [(k, k + 2) for k in (0, 1, 4, 5)]
        response = fmean(
            (shifts[j] - shifts[k]) * (1 if j % 2 == 0 else -1) / 2 for j, k in matched
        )
        margin = fmean(min(signed[j], signed[k]) for j, k in matched)
        wins = sum(q == y for q, (_, y) in zip(chosen, xs[i : i + 8], strict=True))
        flips = sum({chosen[j], chosen[k]} == {n.YES, n.NO} for j, k in matched)
        valid = sum({chosen[j], chosen[k]} <= {n.YES, n.NO} for j, k in matched)
        by_setting[SETTINGS[i // 8 % 3]].append(
            [
                response,
                fmean(signed),
                margin,
                max(losses),
                wins,
                int(wins == 8),
                flips,
                valid,
            ]
        )
    return by_setting


def exchanges(wide):
    u.shape(wide)
    inside = set(wide) & set(u.p.ADAPTED)
    outside = set(u.p.ADAPTED) - inside
    plans = {}
    for drop, add in product(sorted(inside), sorted(outside)):
        keep = sorted((set(wide) - {drop}) | {add})
        u.shape(keep)
        plans[mask(keep)] = (drop, add)
    if len(plans) != 60:
        raise ValueError("Missing exchange")
    return plans


def mask(wide):
    u.shape(wide)
    return m.FULL ^ sum(1 << j for j in wide)


def stats(xs, rows):
    out = metrics(xs, rows)
    return [fmean(x[j] for k in (BOTH, VALUE) for x in out[k]) for j in (2, 3)]


def choose(wide, xs, records):
    pairs = exchanges(wide)
    if len(xs) != N or set(records) != {0, mask(wide), *pairs}:
        raise ValueError("Incomplete sweep")
    scores = {k: stats(xs, records[k]) for k in pairs}
    result = {}
    for name, j, s in ((BEST, 0, -1), (WORST, 1, 1), (LOW, 0, 1)):
        key = min(pairs, key=lambda k, j=j, s=s: (s * scores[k][j], pairs[k]))
        drop, add = pairs[key]
        result[name] = sorted((set(wide) - {drop}) | {add})
    return result


def spec(stage):
    return {
        **cfg(),
        "runtime": m.config(),
        "inputs": read(INPUTS)["digest"],
        "files": read(u.DONE)["digest"],
        "numbers": read(n.FIT)["digest"],
        "reference": read(BASE)["digest"] if stage != BASE else None,
        "fit": read(FIT)["digest"] if stage == TEST else None,
    }


def references():
    return {
        u.D: 0,
        u.C: m.mask(n.d.base_layers()),
        u.UNION: mask(u.plans()[u.UNION]),
        **{k: mask(v) for k, v in n.checked()[0].items()},
    }


def checked(stage, file=None):
    xs = inputs()
    wide = u.plans()[u.UNION]
    ref = references()
    if stage == BASE:
        doc = c.load(file or stage, spec(stage))
        if set(doc) != {u.C, u.D, u.UNION}:
            raise ValueError("Incomplete physical measurement")
        for rows in doc.values():
            m.validate(rows, 2 * N)
        return {}, doc
    if stage not in (FIT, TEST):
        raise ValueError("Unknown stage")
    doc = c.load(file or stage, spec(stage))
    data = {int(k): v for k, v in doc["raw"].items()}
    if len(data) != len(doc["raw"]):
        raise ValueError("Repeated mask")
    for rows in data.values():
        m.validate(rows, N if stage == FIT else 2 * N)
    if data[0] != checked(BASE)[1][u.D][: len(data[0])]:
        raise ValueError("Changed reference")
    if stage == FIT:
        choices = choose(wide, xs[:N], data)
    else:
        choices, old = checked(FIT)
        if set(data) != {*ref.values(), *(mask(v) for v in choices.values())}:
            raise ValueError("Wrong check panels")
        for key in set(old) & set(data):
            if data[key][:N] != old[key]:
                raise ValueError("Fitting measurement changed")
    if choices != doc["choices"]:
        raise ValueError("Different frozen choices")
    return choices, data


def run(stage):
    if stage.exists():
        return checked(stage)
    cfg0 = spec(stage)
    xs = inputs()
    if stage == BASE:
        data = {}
        for arm in (u.D, u.C, u.UNION, u.D):
            u.verify(arm)
            parts = []
            for j in (0, N):
                parts.extend(
                    m.measure(
                        u.paths(arm), xs[j : j + N], [0, 0], "axis-base-" + arm, False
                    )[0]
                )
            u.verify(arm)
            if data.setdefault(arm, parts) != parts:
                raise ValueError("Physical reference drift")
        c.save(stage, cfg0, data, lambda path: checked(stage, path))
        print("Verified all physical observations", flush=True)
        return
    wide = u.plans()[u.UNION]
    ref = mask(wide)
    if stage == FIT:
        pairs = list(exchanges(wide))
        experiments = [(xs[:N], pairs[:30]), (xs[:N], pairs[30:])]
    else:
        choices = checked(FIT)[0]
        tests = sorted(
            ({*references().values(), *(mask(k) for k in choices.values())} - {0, ref}),
            reverse=True,
        )
        experiments = [(xs[:N], tests), (xs[N:], tests)]
    files = u.s.verify(u.s.WIDE)
    data = {}
    for i, (cases, tests) in enumerate(experiments):
        observed = m.measure(
            files, cases, [0, ref, *tests, ref, 0], f"axis-{stage.stem}-{i}", True
        )
        for key, rows in observed.items():
            if stage == TEST:
                data.setdefault(key, []).extend(rows)
            elif data.setdefault(key, rows) != rows:
                raise ValueError("Reference drift")
        print("Verified", stage.stem, i + 1, flush=True)
    u.s.verify(u.s.WIDE)
    if stage == FIT:
        choices = choose(wide, xs[:N], data)
    record = {"choices": choices, "raw": {str(k): v for k, v in data.items()}}
    c.save(stage, cfg0, record, lambda path: checked(stage, path))
    print("Verified selections", choices, flush=True)


def jobs():
    from campaign import Work

    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_operand_axis.py")
    yield Work(
        "axis-inputs",
        INPUTS,
        ("./torch-run", "dense_operand_axis.py", "inputs"),
        (b.READY,),
    )
    yield Work("axis-references", BASE, (*cmd, "base"), (INPUTS, u.DONE, n.FIT))
    yield Work("axis-exchanges", FIT, (*cmd, "fit"), (BASE,))
    yield Work("axis-check", TEST, (*cmd, "check"), (FIT,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            prepare()
        else:
            run({"base": BASE, "fit": FIT, "check": TEST}[sys.argv[1]])
