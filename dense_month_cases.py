"""One-digit month interventions paired with an independent order change."""

import random
from itertools import product
from pathlib import Path

import dense_axis_order as o
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SEED = 1539731
NAMES = (
    "Kelvin",
    "Loom",
    "Ember",
    "Drift",
    "Sequoia",
    "Alpine",
    "Forge",
    "Granite",
    "Brass",
    "Thistle",
    "Raven",
    "Glacier",
    "Satin",
    "Ochre",
    "Gully",
    "Pebble",
    "Kelp",
    "Mango",
    "Vesper",
    "Tide",
    "Tundra",
    "Osprey",
    "Mercury",
    "Ridge",
)
ROOT = o.a.ROOT / "months"
READY = ROOT / "prompts.json"
MONTH, ORDER = "month", "order"
KINDS = (MONTH, ORDER)
N = 48
u, c = o.a.u, o.a.c


def prior():
    names = set(o.NAMES) | set(o.a.NAMES)
    for seq in (
        o.b.NAMES,
        o.n.NAMES,
        o.n.d.NAMES,
        o.a.m.cases.NAMES,
        o.n.d.e.task.TOPICS,
    ):
        names.update(seq)
    g = u.t.v.t.search.c.g
    for book in (g.book, g.t.task.book, u.t.v.t.search.season.b.load()):
        names.update(book.TOPICS)
    return names


def cases():
    if len(set(NAMES)) != 24 or set(NAMES) & prior():
        raise ValueError("Repeated identities")
    rng = random.Random(SEED)
    names = list(NAMES)
    rng.shuffle(names)
    cards = rng.sample(range(111, 999), 24)
    labels = rng.sample(range(1000, 9999), 48)
    centers = [10 * x + y for x, y in product((6, 7), range(3, 7))]
    system = next(o.b.cases())["system"]
    for i, name in enumerate(names):
        if i % 8 == 0:
            rng.shuffle(centers)
        m = centers[i % 8]
        dates = [f"2012-{j:02d}" for j in rng.sample(range(1, 10), 2)]
        for flip, reverse, chosen, above, step in product(
            range(2), range(2), range(2), range(2), (-2, 0, 2)
        ):
            values = (m - 1, m + 1)[:: 1 - 2 * flip]
            records = [
                f"USGS {dates[j]}. Maximum magnitude {v / 10:.1f}. Event sim{labels[2 * i + j]}."
                for j, v in enumerate(values)
            ]
            threshold = m + step
            op = "at least" if above else "less than"
            value = values[chosen]
            yield {
                "key": (i, flip, reverse, chosen, above, step),
                "system": system,
                "user": "\n".join(
                    [
                        f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {threshold / 10:.1f}?",
                        f"{name} exhibit. Sample month {dates[chosen]}. Catalog card {cards[i]}.",
                        *records[:: 1 - 2 * reverse],
                        "Lookups remaining: 0. Next action?",
                    ]
                ),
                "value": value,
                "threshold": threshold,
                "other": values[1 - chosen],
                "card": str(cards[i]),
                "gold": "YES" if (value >= threshold) == bool(above) else "NO",
            }


def partner(key, kind):
    values = list(key)
    values[{MONTH: 3, ORDER: 2}[kind]] ^= 1
    return tuple(values)


def mapping(batch, kind):
    lookup = {q["key"]: j for j, q in enumerate(batch)}
    if len(lookup) != N or len(batch) != N or len({key[0] for key in lookup}) != 1:
        raise ValueError("Invalid batch")
    return [lookup[partner(q["key"], kind)] for q in batch]


def check(batch, ids):
    if (
        len(ids) != N
        or len(set(map(tuple, ids))) != N
        or len({q["user"] for q in batch}) != N
    ):
        raise ValueError("Missing or duplicate prompts")
    month = mapping(batch, MONTH)
    order = mapping(batch, ORDER)
    for i, q in enumerate(batch):
        x = ids[i]
        if (
            not 8 < len(x) <= 512
            or x[:2] != [1, 17]
            or x[-4:] != [34, 35, 6566, 1058]
            or any(type(v) is not int or not 0 <= v < 131072 for v in x)
        ):
            raise ValueError("Bad token sequence")
        a, b = batch[month[i]], batch[order[i]]
        lines = q["user"].splitlines()
        swapped = lines.copy()
        swapped[2], swapped[3] = swapped[3], swapped[2]
        if (
            b["user"] != "\n".join(swapped)
            or b["gold"] != q["gold"]
            or b["value"] != q["value"]
            or (a["gold"] != q["gold"]) != (q["key"][-1] == 0)
            or a["value"] != q["other"]
            or a["threshold"] != q["threshold"]
            or a["card"] != q["card"]
            or sum(v != w for v, w in zip(q["user"], a["user"], strict=True)) != 1
        ):
            raise ValueError("Incorrect pairing")
        for k, count in ((month[i], 1), (order[i], None)):
            edits = sum(v != w for v, w in zip(x, ids[k], strict=True))
            if not edits or (count and edits != count):
                raise ValueError("Unmatched token changes")


def setup():
    return {
        "script": checksum(Path(__file__)),
        "prior": read(o.INPUTS)["digest"],
        "tasks": digest(list(cases())),
        "template": checksum(Path(o.a.m.cases.work.s.lessons.n.transfer.__file__)),
    }


def checked(path=READY):
    data = c.load(path, setup())
    qs = list(cases())
    if (
        len(qs) != 24 * N
        or len(data) != len(qs)
        or len({tuple(x) for x in data}) != len(qs)
    ):
        raise ValueError("Incomplete data")
    groups = []
    for i in range(24):
        sl = slice(i * N, (i + 1) * N)
        check(qs[sl], data[sl])
        groups.append((qs[sl], data[sl]))
    return groups


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    live = o.a.m.cases.trial.s.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    encode = o.a.m.cases.work.s.lessons.n.transfer.encode
    if [encode(tok, q)[0] for q in o.cases()] != o.inputs():
        raise ValueError("Different tokenization")
    xs = [encode(tok, q)[0] for q in cases()]
    ROOT.mkdir(parents=True, exist_ok=True)
    c.save(READY, setup(), xs, checked)
    print("Verified month and order changes", len(xs), max(map(len, xs)), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
