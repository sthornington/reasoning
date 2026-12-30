"""A crossed test of whether the supplied record resolves a fresh card."""

from pathlib import Path

import dense_quiet_trial as t
import dense_route_native as n
import gate_trial as g
from binding_portable import checksum
from skills_probe import digest
from width_study import read

a, f, c = t.a, t.fit, t.a.c
ROOT = f.ROOT / "finish"
ENCODED = ROOT / "encoded.json"
FIND, REPEAT = SPLITS = ("discovery", "replication")
N = 48
NAMES = (
    "Cypress",
    "Dune",
    "Garnet",
    "Ivory",
    "Onyx",
    "Sierra",
    "Tundra",
    "Willow",
    "Cobalt",
    "Indigo",
    "Opal",
    "Breeze",
)


def rows(split):
    if split not in SPLITS:
        raise ValueError("Unknown panel")
    discovery = split == FIND
    cat = read(g.e.SNAPSHOT if discovery else g.h.x.h.SNAPSHOT)
    months = sorted(cat)
    names = NAMES[:6] if discovery else NAMES[6:]
    if (
        len(months) != 12
        or len(set(NAMES)) != 12
        or set(NAMES) & (set(g.e.task.TOPICS) | set(g.book.TOPICS))
    ):
        raise ValueError("Unmatched archive")
    result = []
    for i, name in enumerate(names):
        pair = (months[i], months[i + 6])
        number = 620 + i + (0 if discovery else 40)
        distractors = [
            ("Prairie", months[(i + 1) % 6], 517),
            ("Meadow", months[(i + 2) % 6], 548),
        ]
        if i % 2:
            distractors.reverse()
        for above in (True, False):
            op = "at least" if above else "below"
            question = (
                f"Use the month assigned to the {name} exhibit. Was the strongest earthquake worldwide in that month {op} magnitude 7.2?"
                if discovery
                else f"Consult the {name} exhibit's sampling month. Did the largest worldwide earthquake that month measure {op} 7.2?"
            )
            for observed in pair:
                for month in pair:
                    content = [
                        question,
                        *(
                            f"{key} exhibit. Sample month {m}. Catalog card {z}."
                            for key, m, z in distractors
                        ),
                        g.e.source_text(cat, "web", observed),
                        "Action FACT " + name,
                        f"{name} exhibit. Sample month {month}. Catalog card {number}.",
                        "Lookups remaining: 1. Next action?",
                    ]
                    gold = (
                        g.e.target(
                            {"above": above, "month": month, "threshold": 7.2}, cat
                        )
                        if observed == month
                        else "WEB"
                    )
                    result.append(
                        {"system": g.e.SYSTEM, "user": "\n".join(content), "gold": gold}
                    )
    return result


def config():
    data = [row for split in SPLITS for row in rows(split)]
    if len(data) != 2 * N or len({r["user"] for r in data}) != len(data):
        raise ValueError("Repeated prompt")
    return {
        "driver": checksum(Path(__file__)),
        "rows": digest(data),
        "commands": n.TOKENS,
    }


def checked(file=ENCODED):
    data = c.load(file, config())
    ids = [z for s in SPLITS for z in data[s]]
    if len({tuple(z) for z in ids}) != 2 * N or not all(
        5 <= len(z) <= 512 and all(type(k) is int and 0 <= k < 131072 for k in z)
        for z in ids
    ):
        raise ValueError("Missing or invalid input")
    for split in SPLITS:
        xs = data[split]
        if len(xs) != N:
            raise ValueError("Invalid family count")
        for i in range(0, N, 2):
            changes = [
                j
                for j, (x, y) in enumerate(zip(xs[i], xs[i + 1], strict=True))
                if x != y
            ]
            if not 1 <= len(changes) <= 2 or changes[0] < len(xs[i]) - 36:
                raise ValueError("Unexpected month contrast")
    return data


def prepare():
    from transformers import AutoTokenizer

    from transfer import encode

    live = c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    data = {}
    for s in SPLITS:
        data[s] = []
        for row in rows(s):
            x, y = encode(tok, row)
            if y[0] != n.TOKENS[row["gold"]]:
                raise ValueError("Wrong target")
            data[s].append(x)
    if {tuple(x) for ids in data.values() for x in ids} & set(map(tuple, c.d.inputs())):
        raise ValueError("Calibration collision")
    ROOT.mkdir(exist_ok=True, parents=True)
    if ENCODED.exists():
        if checked() != data:
            raise ValueError("Changed encoding")
    else:
        c.save(ENCODED, config(), data, checked)
    print("Verified", 2 * N, "new histories", flush=True)


if __name__ == "__main__":
    prepare()
