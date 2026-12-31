"""On fresh synthetic observations separate an extra step from the card repeated."""

import random
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_joint_budget_trial as budgets
import dense_route_duplicate as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

g, e, t, j, b = d.g, d.e, d.t, d.j, budgets.b
SCRIPT = Path(__file__)
ROOT = d.ROOT / "synthetic"
WIDTHS = (*j.WIDTHS, *b.WIDTHS)
SEED = 932051
CASES = ("target", "other", "short")
ARMS = tuple(f"{name}{counter}" for counter, name in product((0, 1), CASES))
ORDER = (*ARMS, "again")


def marker(w):
    if w not in WIDTHS:
        raise ValueError("Unknown file")
    return ROOT / (w + ".json")


def cases():
    rng = random.Random(SEED)
    names = [f"Bay{i}" for i in rng.sample(range(200, 900), 24)]
    days = [f"201{y}-{m:02}" for y in (1, 3) for m in range(1, 13)]
    rng.shuffle(days)
    cards = list(map(str, rng.sample(range(100, 999), 24)))
    book = SimpleNamespace(
        TOPICS=names,
        MONTHS=dict(zip(names, days, strict=True)),
        CARDS=[
            f"{name} exhibit. Sample month {month}. Catalog card {card}."
            for name, month, card in zip(names, days, cards, strict=True)
        ],
    )
    rows = []
    for i in range(12):
        k = 2 * i
        name, other = names[k : k + 2]
        curr, wrong = days[k : k + 2]
        threshold = (66 + 2 * (i % 5)) / 10
        low, high = round(threshold - 0.2, 1), round(threshold + 0.2, 1)
        for flip, above in product((0, 1), (True, False)):
            x, y = (low, high) if flip == 0 else (high, low)
            source = {
                curr: {"magnitude": x, "id": f"sim{5000 + k}"},
                wrong: {"magnitude": y, "id": f"sim{5001 + k}"},
            }
            op = "at least" if above else "less than"
            q = {
                "name": name,
                "above": above,
                "threshold": threshold,
                "card": cards[k],
                "month": curr,
                "need": "web",
                "observation": wrong,
                "others": [name, other][:: 1 - 2 * (i % 2)],
                "q": f"Consult the {name} exhibit's sampling month. Did the largest worldwide earthquake that month measure {op} {threshold}?",
            }
            prompts = {}
            for arm in ARMS:
                repeated = {"short": None, "target": name, "other": other}[arm[:-1]]
                calls = [("web", curr)]
                if repeated:
                    calls.insert(0, ("facts", repeated))
                system, text = g.h.x.render(q, calls, source, book)
                end = f"Lookups remaining: {2 - len(calls)}. Next action?"
                if not text.endswith(end):
                    raise ValueError("Changed display")
                prompts[arm] = (
                    system,
                    text[: -len(end)] + f"Lookups remaining: {arm[-1]}. Next action?",
                )
            rows.append(((i, flip, above), q, source, prompts))
    rng.shuffle(rows)
    if len({p for *_, ps in rows for p in ps.values()}) != 288:
        raise ValueError("Duplicate condition")
    return book, rows


def setup(w):
    marker(w)
    ref = t if w in j.WIDTHS else budgets.stage()
    cfg = ref.tool_config(w, j.JOINT)
    files = (j if w in j.WIDTHS else b).files(w, j.JOINT)
    book, rows = cases()
    args = {
        "driver": checksum(SCRIPT),
        "scorer": checksum(d.SCRIPT),
        "reference": cfg,
        "file": w,
        "inputs": digest([book.CARDS, rows]),
        "order": list(ORDER),
        "prior": {v: read(d.marker(v))["digest"] for v in j.WIDTHS},
    }
    return args, files, book, rows


def paired(keys):
    comparisons = {(i, z) for i, z, side in keys if side and (i, z, False) in keys}
    magnitudes = {(i, side) for i, z, side in keys if z == 0 and (i, 1, side) in keys}
    complete = {i for i, z in comparisons if z == 0 and (i, 1) in comparisons}
    return len(comparisons), len(magnitudes), len(complete)


def classify(q, action, cat):
    kind, key, _ = action
    if kind != "answer":
        return d.classify(q, action, cat)
    verdict, number, value = key.split()
    cites = number == q["card"] and float(value) == cat[q["month"]]["magnitude"]
    good = verdict == e.target(q, cat)
    synthetic = SimpleNamespace(MONTHS={q["name"]: q["month"]})
    result = e.score(q, [["web", q["month"], 0], action], cat, d.LIMIT, synthetic)
    if result["minimal"] != (cites and good):
        raise ValueError("Wrong synthetic score")
    return False, True, cites, good, cites and good


def summarize(data, rows):
    replies = data["replies"]
    if (
        set(replies) != set(ORDER)
        or replies["target0"] != replies["again"]
        or not 0 < data["seconds"] < 3600
        or not 0 < sum(data["buffers"].values()) < 1e6
    ):
        raise ValueError("Invalid repeated condition")
    scores, hits = {}, {}
    for arm in ARMS:
        solved = set()
        values = []
        for (key, q, source, _), action in zip(rows, replies[arm], strict=True):
            measures = classify(q, action, source)
            values.append(measures)
            if measures[-1]:
                solved.add(key)
        hits[arm] = solved
        scores[arm] = [*map(sum, zip(*values, strict=True)), *paired(solved)]
    return scores, hits


def checked(w, file=None):
    cfg, _, _, rows = setup(w)
    data = j.c.load(file or marker(w), cfg)
    if (
        set(data["lengths"]) != set(ARMS)
        or any(len(z) != 48 or min(z) < 1 for z in data["lengths"].values())
        or any(
            data["lengths"]["target" + i] != data["lengths"]["other" + i] for i in "01"
        )
    ):
        raise ValueError("Unmatched prompt lengths")
    return summarize(data, rows), data


def verify(ref, files):
    if [checksum(x) for x in files] != [ref[k] for k in ("model", "adapter")]:
        raise ValueError("Changed deployment")


def run(w):
    out = marker(w)
    if out.exists():
        return checked(w)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, files, book, rows = setup(w)
    ref = cfg["reference"]
    verify(ref, files)
    model, edit = files
    slots = ref["batch"]
    log = out.with_suffix(".log")
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(d.search.c.m.runtime.SERVER),
            slots=slots,
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=edit,
        ) as client,
    ):
        e.pr.check_template(client)
        d.search.criterion.verify_adapter(client, edit)
        student = e.Student(client, "direct", slots)
        replies, lengths = {}, {}
        for k in ORDER:
            arm = k if k != "again" else "target0"
            group = [ps[arm] for *_, ps in rows]
            replies[k] = [
                [*e.parse(text, done, book), n]
                for text, n, done in student.generate(group, d.LIMIT)
            ]
            lengths[arm] = [len(student.engine.ids[p]) for p in group]
    data = {
        "replies": replies,
        "lengths": lengths,
        "seconds": sum(x[-1] for x in student.engine.calls),
        "buffers": d.search.criterion.t.budgets(
            log.read_text(errors="replace"), w, adapter=True
        ),
    }
    verify(ref, files)
    j.c.save(out, cfg, data, lambda z: checked(w, z))
    print("Verified offline controls", w, summarize(data, rows)[0], flush=True)


def jobs():
    from campaign import Work

    for w in (j.NARROW, j.WIDE, *b.WIDTHS):
        deps = [d.marker(v) for v in j.WIDTHS]
        if w in b.WIDTHS:
            deps.extend((b.DONE, budgets.stage().tool_marker(w, budgets.RELOAD)))
        yield Work(
            "route-identity-" + w,
            marker(w),
            (*j.c.d.job().command[:-2], SCRIPT.name, w),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
