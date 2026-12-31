"""Fresh, disjoint short histories and repeated-evidence controls for fitting and testing."""

import random
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_route_attention as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

a, j, x = t.a, t.j, t.base.src.x
SCRIPT = Path(__file__)
ROOT = t.ROOT / "distill"
READY = ROOT / "inputs.json"
SEED = 6371021
N = 96
GUARDS = 64
ORDER = ("short", "target", "other")
POSITIONS = (1, 2, 3, 4, 7, 12, 19, 26, 33)


def cases():
    rng = random.Random(SEED)
    old, _ = a.cases()
    names = rng.sample(
        sorted({f"Bay{i}" for i in range(100, 1000)} - set(old.TOPICS)), N
    )
    cards = rng.sample(
        sorted({str(k) for k in range(100, 1000)} - {s[-4:-1] for s in old.CARDS}), N
    )
    dates = [f"{y}-{m:02}" for y in range(1998, 2006) for m in range(1, 13)]
    rng.shuffle(dates)
    ids = rng.sample(range(6000, 9999), N)
    book = SimpleNamespace(
        TOPICS=names,
        MONTHS=dict(zip(names, dates, strict=True)),
        CARDS=[
            f"{name} exhibit. Sample month {month}. Catalog card {card}."
            for name, month, card in zip(names, dates, cards, strict=True)
        ],
    )
    if set(book.MONTHS.values()) & set(old.MONTHS.values()):
        raise ValueError("Previous observations reused")
    rows = []
    for i in range(N // 2):
        k = 2 * i
        target, other = names[k : k + 2]
        right, wrong = dates[k : k + 2]
        threshold = (65 + (i // 4) % 6 * 2) / 10
        low, high = round(threshold - 0.2, 1), round(threshold + 0.2, 1)
        for flip, above in product((0, 1), (True, False)):
            x0, x1 = (low, high) if not flip else (high, low)
            cat = {
                right: {"magnitude": x0, "id": f"sim{ids[k]}"},
                wrong: {"magnitude": x1, "id": f"sim{ids[k + 1]}"},
            }
            op = "at least" if above else "less than"
            q = {
                "name": target,
                "above": above,
                "threshold": threshold,
                "card": cards[k],
                "month": right,
                "need": "web",
                "observation": wrong,
                "others": [target, other][:: 1 - 2 * (i % 2)],
                "q": f"Consult the {target} exhibit's sampling month. Did the largest worldwide earthquake that month measure {op} {threshold}?",
            }
            prompts = {}
            for label, extra in zip(ORDER, (None, target, other), strict=True):
                history = ([("facts", extra)] if extra else []) + [("web", right)]
                system, text = a.g.h.x.render(q, history, cat, book)
                old_end = f"Lookups remaining: {2 - len(history)}. Next action?"
                if not text.endswith(old_end):
                    raise ValueError("Unknown prompt")
                prompts[label] = (
                    system,
                    text[: -len(old_end)]
                    + f"Lookups remaining: {(i // 2) % 2}. Next action?",
                )
            rows.append(((i, flip, above), q, cat, prompts))
    if len(rows) != 2 * N or len(
        {p for *_, ps in rows for p in ps.values()}
    ) != 2 * N * len(ORDER):
        raise ValueError("Repeated question")
    for start in (0, N):
        split = rows[start : start + N]
        rng.shuffle(split)
        rows[start : start + N] = split
    return book, rows


def config():
    return {
        "driver": checksum(SCRIPT),
        "generator": checksum(a.SCRIPT),
        "prompts": digest(cases()[1]),
        "guards": read(x.READY)["digest"],
        "positions": list(POSITIONS),
        "encoder": checksum(Path(x.e.base.transfer.__file__)),
    }


def validate(ids):
    n = 2 * N * len(ORDER)
    if (
        len(ids) != n + GUARDS
        or len(set(map(tuple, ids))) != len(ids)
        or any(
            not max(POSITIONS) < len(q) <= 512
            or q[:2] != [1, 17]
            or q[-4:] != [34, 35, 6566, 1058]
            or not all(type(v) is int and 0 <= v < 131072 for v in q)
            for q in ids
        )
    ):
        raise ValueError("Invalid probe sequences")
    for i in range(0, n, len(ORDER)):
        base, left, right = ids[i : i + 3]
        if not len(base) < len(left) == len(right) or any(
            v[-max(POSITIONS) :] != base[-max(POSITIONS) :] for v in (left, right)
        ):
            raise ValueError("Unmatched suffix")
    return ids


def checked(file=READY):
    return validate(j.c.load(file, config()))


def run():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        x.e.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    ids = []
    for _, q, cat, ps in cases()[1]:
        for arm in ORDER:
            system, user = ps[arm]
            seq, _ = x.e.base.transfer.encode(
                tok, {"system": system, "user": user, "gold": a.e.target(q, cat)}
            )
            ids.append(seq)
    guards = x.checked()
    ids.extend(guards[k] for k in range(8, x.LOGIC, 12))
    ids.extend(guards[x.LOGIC + k] for k in range(5, x.CARDS, 18))
    ROOT.mkdir(parents=True, exist_ok=True)
    j.c.save(READY, config(), validate(ids), checked)
    print("Verified aligned histories", len(ids), flush=True)


def job():
    from campaign import Work

    return Work(
        "distill-short-inputs",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--short-inputs"),
        (x.READY,),
    )


if __name__ == "__main__":
    run()
