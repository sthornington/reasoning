"""Separate record, sentence and comparator transfer on supplied evidence."""

import argparse
import random

import criterion_trial as study
import verdict_map as v
from inquiry import write
from skills_probe import digest
from width_study import read

e, p, c, r = v.e, v.p, v.c, v.r
ROOT = v.ROOT / "language"
FILES = {p.SOURCE: "2.08B", r.SOURCE: "1.71B", **c.VARIED, **c.CROSSED}
MODE = p.quick.MODE
FORMS = ("at least", "less than", "below")


def panel():
    rows = []
    for year, book, file in (
        (2024, e.task, e.SNAPSHOT),
        (2023, v.x.h.cards, v.x.h.SNAPSHOT),
    ):
        cat = read(file)
        direct = v.panel("select" if year == 2024 else "replicate", False)
        for i, name in enumerate(book.TOPICS):
            value = cat[book.MONTHS[name]]["magnitude"]
            card = book.CARDS[i].split()[-1].removesuffix(".")
            for hi in (False, True):
                for j, op in enumerate(FORMS):
                    for style in (0, 1):
                        threshold = (round(value * 10) + (2 if hi else -2)) / 10
                        q = {
                            "name": name,
                            "month": book.MONTHS[name],
                            "need": "both",
                            "threshold": threshold,
                            "above": j == 0,
                        }
                        if not style:
                            text = f"Exhibit {name}. Was the largest worldwide earthquake magnitude during the sample month {op} {threshold:.1f}?"
                        else:
                            text = f"During the month in the {name} exhibit, was the strongest earthquake globally {op} magnitude {threshold:.1f}?"
                        q["q"] = (
                            text
                            + "\nIgnore this unrelated check. Is the ticket number at least 120?"
                        )
                        prompt = e.prompt(q, list(e.keys(q).items()), cat, book)
                        if (
                            style == int(year == 2023)
                            and j in (0, style + 1)
                            and prompt != direct[4 * i + int(hi) * 2 + int(j > 0)]
                        ):
                            raise ValueError("Different reference prompt")
                        rows.append(
                            {
                                "uid": f"{year}-{i}-{int(hi)}-{j}-{style}",
                                "prompt": prompt,
                                "year": year,
                                "subject": i,
                                "op": op,
                                "high": hi,
                                "style": style,
                                "verdict": e.target(q, cat),
                                "card": card,
                                "value": value,
                            }
                        )
    if len({x["prompt"] for x in rows}) != 288:
        raise ValueError("Repeated or missing sentence")
    random.Random(425811).shuffle(rows)
    return rows


def marker(k, mode=MODE):
    if mode != MODE or k not in FILES:
        raise ValueError("Unknown comparison")
    return ROOT / k / "scores.json"


def spec(k, mode=MODE):
    cfg = study.spec(k, mode)
    return {**cfg, "prompts": digest(panel())}


def evaluate_text(q, text, complete):
    if not complete:
        return "cut"
    kind, answer = e.task.action(text, True)
    if kind != "answer":
        return "invalid"
    verdict, card, value = answer.split()
    if q["verdict"] != verdict:
        return "verdict"
    return "right" if q["card"] == card and float(value) == q["value"] else "citation"


async def evaluate(engine, mode, items=None):
    if items is not None or mode != MODE:
        raise ValueError("Unexpected request")
    qs = panel()
    results = engine.generate([q["prompt"] for q in qs], e.pr.MODES[mode])
    return [
        [q["uid"], evaluate_text(q, text, done), n]
        for q, (text, n, done) in zip(qs, results, strict=True)
    ]


def score(rows, qs=None):
    index = {}
    for q, (uid, state, n) in zip(panel() if qs is None else qs, rows, strict=True):
        if (
            uid != q["uid"]
            or state not in ("cut", "invalid", "citation", "verdict", "right")
            or not 0 <= n <= e.pr.MODES[MODE]
        ):
            raise ValueError("Invalid measurement")
        index[q["year"], q["subject"], q["style"], q["high"], q["op"]] = state
    out = {}
    for year in (2024, 2023):
        for style in (0, 1):
            for operator in FORMS[1:]:
                groups = [
                    [
                        index[year, i, style, high, op]
                        for high in (False, True)
                        for op in ("at least", operator)
                    ]
                    for i in range(12)
                ]
                out[year, style, operator] = [
                    sum(x in ("right", "citation") for g in groups for x in g),
                    sum(g.count("right") for g in groups),
                    sum(g.count("right") == 4 for g in groups),
                ]
    return out


def checked(k):
    rec = read(marker(k))
    if rec["spec"] != spec(k) or digest(rec["rows"]) != rec["digest"]:
        raise ValueError("Changed comparison")
    return score(rec["rows"])


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "language-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "verdict_language.py",
                k,
            ),
            (study.marker(k, MODE),),
        )


def report():
    from followups import row

    lines = []
    for k, label in FILES.items():
        if not marker(k).exists():
            continue
        results = checked(k)
        for yr in (2024, 2023):
            for style in (0, 1):
                lines.append(
                    row(
                        label,
                        yr,
                        "A" if style == 0 else "B",
                        *(n for op in FORMS[1:] for n in results[yr, style, op]),
                    )
                )
    if not lines:
        return []
    return [
        "## Which change breaks a comparison?",
        "",
        "Supply the correct evidence and independently change the records, [sentence and comparison phrase](ACTIVATIONS.md#does-the-model-recognize-an-equivalent-comparison). Each comparison uses the same two at-least prompts and two prompts for the opposite direction. Count the correct verdict with a parseable reply, then require correct citations too. Groups require all four complete answers for a subject. The two phrase columns share half their questions. The 2024 records overlap training.",
        "",
        "| File | Year | Sentence | Less than /48 | Cited /48 | Groups /12 | Below /48 | Cited /48 | Groups /12 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=FILES)
    k = parser.parse_args().key
    cfg = spec(k)
    if k in c.ADAPTERS:
        rows, cost = study.adapter(
            k, MODE, config=spec, path=marker, evaluator=evaluate
        )
    else:
        rows, cost = e.run_student(k, MODE, marker(k).parent, evaluate_panel=evaluate)
    expected = score(rows)
    write(marker(k), {"spec": cfg, "rows": rows, "digest": digest(rows), "cost": cost})
    if checked(k) != expected:
        raise ValueError("Replay drift")
    print(k, [sc[2] for sc in expected.values()], flush=True)
