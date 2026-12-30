"""Cross sentence order and wording on the same unseen record identifiers."""

import itertools
import os
import random
import subprocess
import sys
from pathlib import Path
from time import monotonic

import dense_cross_report as cross
from binding_portable import checksum
from followups import row
from skills_probe import digest

t, net, c = cross.trial, cross.net, cross.c
ROOT = t.fit.ROOT / "order"
CELLS = tuple(itertools.product((0, 1), repeat=3))
SEED = 373217
NAMES = [
    "Adler",
    "Alma",
    "Amber",
    "Arden",
    "Atlas",
    "Birchwood",
    "Bright",
    "Calder",
    "Clara",
    "Clover",
    "Cole",
    "Coral",
    "Delta",
    "Eden",
    "Eliza",
    "Ember",
    "Finch",
    "Flora",
    "Forest",
    "Grey",
    "Hazel",
    "Jasper",
    "Lena",
    "Leo",
    "Maple",
    "Mason",
    "Olivewood",
    "Opal",
    "Ore",
    "River",
    "Sage",
    "Stone",
]
LABELS = (("Archive", "Report"), ("Need", "Have"), ("Lookup", "Search"))


def items():
    rng = random.Random(SEED)
    if len(set(NAMES)) != 32 or set(NAMES) & set(c.NAMES):
        raise ValueError("Name overlap")
    names = rng.sample(NAMES, len(NAMES))
    groups = list(
        zip(names[::2], names[1::2], rng.sample(range(1000, 9999), 16), strict=True)
    )
    rows = []
    for body, order, query in CELLS:
        for x, y, num in groups:
            for have, need in itertools.product((x, y), repeat=2):
                wanted = (
                    f"One archive entry is required, the one for {need}.",
                    f"You must cite the {need} report and nothing else.",
                )[body]
                present = (
                    f"You have read only the complete entry for {have}.",
                    f"The only evidence on hand is the full {have} report.",
                )[body]
                end = ("Do you need another lookup?", "Is another search necessary?")[
                    query
                ]
                pair = (wanted, present) if order == 0 else (present, wanted)
                text = " ".join((f"File {num}.", *pair, end))
                rows.append(c.Item("lookup", text, have != need))
    if len({v.prompt for v in rows}) != 512:
        raise ValueError("Duplicate decisions")
    return rows


def marker(k):
    t.width(k)
    return ROOT / (k + ".json")


def config(k):
    return {
        "source": checksum(Path(__file__)),
        "deploy": t.config(k),
        "cases": digest([x.prompt for x in items()]),
    }


def checked(k, file=None):
    data = t.study.load(file or marker(k), config(k))
    rows = data["rows"]
    if len(rows) != 512 or not 0 < data["seconds"] < 1e6:
        raise ValueError("Incomplete order panel")
    if k == t.RESET and checked(t.SMALL) != rows:
        raise ValueError("Changed actions after rollback")
    return rows


def run(k):
    dest = marker(k)
    if dest.is_file():
        checked(k)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(k)
    file = net.model(t.width(k))
    if checksum(file) != cfg["deploy"]["deployment"]["model"]:
        raise ValueError("Changed base")
    payload = net.payload(items(), [])
    env = net.n.environment() if t.width(k) == t.SMALL else os.environ.copy()
    tmp = dest.with_suffix(".empty")
    log = dest.with_suffix(".log")
    start = monotonic()
    with log.open("wb") as stream:
        response = subprocess.check_output(
            [t.exe(k), file, t.adapter(k) or "none", tmp, "gpu"],
            input=payload,
            stderr=stream,
            env=env,
        )
    data = {
        "seconds": monotonic() - start,
        "rows": net.a.decode(response, len(items())),
    }
    if (
        tmp.stat().st_size
        or b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or checksum(file) != cfg["deploy"]["deployment"]["model"]
    ):
        raise ValueError("Invalid runtime")
    tmp.unlink()
    t.study.save(dest, cfg, data, lambda f: checked(k, f))
    print("Verified 512 decisions", k, flush=True)


def jobs():
    from campaign import Work

    prev = t.marker(t.RESET)
    for k in t.ORDER:
        yield Work(
            "cross-order-" + k,
            marker(k),
            (*net.n.job().command[:-1], "dense_cross_order.py", k),
            (prev,),
        )
        prev = marker(k)


def effects(hits, axis):
    if len(hits) != 512 or axis not in range(3):
        raise ValueError("Missing paired cases")
    delta = [0] * 16
    gained = lost = 0
    for j, cell in enumerate(CELLS):
        if cell[axis]:
            continue
        other = j ^ (4 >> axis)
        for i in range(64):
            a, b = hits[64 * j + i], hits[64 * other + i]
            gained += b and not a
            lost += a and not b
            delta[i // 4] += int(b) - int(a)
    if sum(delta) != gained - lost:
        raise ValueError("Inconsistent paired changes")
    return [
        gained,
        lost,
        sum(v > 0 for v in delta),
        sum(v < 0 for v in delta),
        delta.count(0),
    ]


def report():
    if not marker(t.WIDE).exists():
        return []
    metrics = []
    changes = []
    data = items()
    for k in t.ORDER:
        if not marker(k).exists():
            break
        scores = [s[0] - s[1] for _, _, s in checked(k)]
        for j, cell in enumerate(CELLS):
            ix = list(range(64 * j, 64 * (j + 1)))
            margin, hits, groups, ordered = cross.stats(data, scores, ix)
            labels = [pair[b] for pair, b in zip(LABELS, cell, strict=True)]
            metrics.append(
                row(
                    k,
                    *labels,
                    sum(scores[i] >= 0 for i in ix),
                    len(hits),
                    len(groups),
                    ordered,
                    f"{margin:.3f}",
                )
            )
        correct = [(score >= 0) == v.yes for v, score in zip(data, scores, strict=True)]
        for j, labels in enumerate(LABELS):
            changes.append(row(k, " to ".join(labels), *effects(correct, j)))
    return [
        "### Why did the donor fail to request a second record?",
        "",
        "The [follow-up](ACTIVATIONS.md#does-a-lookup-depend-on-which-record-is-mentioned-first) holds the 16 pairs of new names fixed across every version. Need states the requirement first. Have lists the available record first. Lookup and Search are the two question endings. Each version needs 32 YES and 32 NO responses. A group requires all four decisions about a pair of names. Ordered checks only whether the true cases outrank both false cases.",
        "",
        "| File | Body | First | Question | YES /64 | Right /64 | Groups /16 | Ordered /16 | Signed margin |",
        "|---|---|---|---|" + "---:|" * 5,
        *metrics,
        "",
        "Switch one factor and leave the other two unchanged. Gains and losses are paired responses across the 256 comparisons. The last three columns compare the total number correct for each of the 16 name pairs. The comparisons share prompts and do not represent independent trials.",
        "",
        "| File | Change | Gained | Lost | Better pairs | Worse pairs | Tied pairs |",
        "|---|---|" + "---:|" * 5,
        *changes,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
