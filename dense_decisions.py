"""A full factorial intervention on the requested reading and a competing record."""

import itertools
from types import SimpleNamespace

import dense_map as m
from inquiry import write
from skills_probe import digest
from width_study import read

t, d = m.t, m.d
g = t.search.c.g
ROOT = d.ROOT / "decisions"
INPUTS = ROOT / "inputs.json"
NAMES = [
    "Alder",
    "Birch",
    "Cedar",
    "Elm",
    "Fir",
    "Hazel",
    "Larch",
    "Maple",
    "Aspen",
    "Beech",
    "Cypress",
    "Linden",
    "Pine",
    "Spruce",
    "Willow",
    "Yew",
    "Badger",
    "Cougar",
    "Dolphin",
    "Falcon",
    "Ferret",
    "Heron",
    "Lobster",
    "Otter",
    "Beaver",
    "Gecko",
    "Moth",
    "Osprey",
    "Pelican",
    "Salmon",
    "Turtle",
    "Zebra",
]
YES, NO = 57445, 14089
CELLS = tuple(itertools.product((0, 1), repeat=3))


def example(family, above, relevant, distractor, *, pending=False):
    """The target crosses its threshold while the other observation varies independently."""
    split, j = divmod(family, 8)
    if split not in (0, 1) or (above, relevant, distractor) not in CELLS:
        raise ValueError("Unknown decision")
    names = [NAMES[i + family] for i in (0, 16)]
    name, other = names
    months = [f"{2011 + 2 * split + i}-{1 + j:02}" for i in range(2)]
    numbers = [str(151 + 31 * family + i * 211) for i in range(2)]
    cards = [
        f"{n} exhibit. Sample month {k}. Catalog card {c}."
        for n, k, c in zip(names, months, numbers, strict=True)
    ]
    book = SimpleNamespace(
        TOPICS=names, MONTHS=dict(zip(names, months, strict=True)), CARDS=cards
    )
    threshold = (62, 72, 74, 66, 64, 76, 72, 68)[j]
    # A tie counts as "at least". Keep the comparison within one integer.
    low, high = threshold - 1, threshold + ((j // 2) % 2)
    values = [high if v else low for v in (relevant, distractor)]
    cat = {
        k: {"magnitude": n / 10, "id": f"synthetic{family:02}{i}"}
        for i, (k, n) in enumerate(zip(months, values, strict=True))
    }
    bound = threshold / 10
    op = "at least" if above else ("below" if split else "less than")
    clause = (
        f"For {name}, use the month on its card. Was the global maximum earthquake magnitude {op} {bound} during that month?"
        if split
        else f"Consult the {name} exhibit's sampling month. Did the largest worldwide earthquake that month measure {op} {bound}?"
    )
    both = j % 2 == 0
    q = {
        "name": name,
        "month": months[0],
        "card": numbers[0],
        "q": clause,
        "threshold": bound,
        "above": bool(above),
        "need": "both" if both else "web",
        "observation": months[1],
        "others": [other] if both else ([name, other] if j < 4 else [other, name]),
    }
    calls = [(k, g.e.keys(q)[k]) for k in g.e.NEEDS[q["need"]]]
    if pending:
        requests = []
        for i, (kind, key) in enumerate(calls):
            system, user = g.h.x.render(q, calls[:i], cat, book)
            command = ("FACT " if kind == "facts" else "WEB ") + key
            if g.e.parse(command, True, book) != [kind, key]:
                raise ValueError("Invalid pending command")
            requests.append({"system": system, "user": user, "gold": command})
        return requests
    system, user = g.h.x.render(q, calls, cat, book)
    answer = g.e.target(q, cat)
    if (answer == "YES") != (above == relevant):
        raise ValueError("Decision reversed")
    gold = f"{answer} {numbers[0]} {values[0] / 10}"
    trace = [(*action, 1) for action in calls] + [("answer", gold, 1)]
    if not g.e.score(q, trace, cat, 24, book)["minimal"]:
        raise ValueError("Incorrect citation")
    return {"system": system, "user": user, "gold": gold}


def samples():
    return [
        [example(i, *cell) for i in range(start, start + 8) for cell in CELLS]
        for start in (0, 8)
    ]


def check_rows(data):
    if len(data) != 2 or any(len(group) != 64 for group in data):
        raise ValueError("Incomplete decisions")
    prompts = set()
    for rows in data:
        for i, (on, ids, at, verdict, digit) in enumerate(rows):
            op, signal, _ = CELLS[i % 8]
            p = tuple(ids[: at + 1])
            if (
                not on
                or not 4 < at < len(ids) - 1 < 512
                or ids[at + 1] != verdict
                or p in prompts
                or verdict != (YES if op == signal else NO)
                or p[:2] != (1, 17)
                or p[-4:] != (34, 35, 6566, 1058)
            ):
                raise ValueError("Unexpected tool prompt")
            prompts.add(p)
        for start in range(0, 64, 4):
            group = rows[start : start + 4]

            def diff(a, b):
                return {
                    k
                    for k, (x, y) in enumerate(
                        zip(a[1][: a[2] + 1], b[1][: b[2] + 1], strict=True)
                    )
                    if x != y
                }

            a, b, c, e = group
            rel, irr = diff(a, c), diff(a, b)
            if (
                len(rel) != 1
                or len(irr) != 1
                or rel == irr
                or diff(b, e) != rel
                or diff(c, e) != irr
                or a[4] != b[4]
                or c[4] != e[4]
                or a[4] == c[4]
            ):
                raise ValueError("Unmatched digits")
    return data


def checked(file=INPUTS):
    doc = read(file)
    if digest(doc["data"]) != doc["digest"] or digest(samples()) != doc["design"]:
        raise ValueError("Changed decision panel")
    return check_rows(doc["data"])


def prepare():
    from transformers import AutoTokenizer

    import transfer

    ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        t.L.LAB / t.L.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    inputs = samples()
    data = []
    for group in inputs:
        rows = []
        for row in group:
            p, y = transfer.encode(tok, row)
            if not tok.decode([y[-2]]).strip() == row["gold"][-1] or y[-1] != 2:
                raise ValueError("Bad magnitude")
            rows.append(m.point(True, p, y, 0, len(y) - 2))
        data.append(rows)
    tmp = INPUTS.with_suffix(".pending")
    write(tmp, {"design": digest(inputs), "data": data, "digest": digest(data)})
    checked(tmp)
    if INPUTS.exists() and read(tmp) != read(INPUTS):
        raise ValueError("Cannot change existing examples")
    tmp.replace(INPUTS)
    print("Verified paired counterfactuals", digest(data), flush=True)


if __name__ == "__main__":
    prepare()
