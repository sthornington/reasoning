"""Test whether a lookup edit has made the model mistake irrelevant evidence for a missing record."""

import argparse
import random

import state_tools as st
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

t = st.task
e = t.e
ROOT = st.repair.ROOT / "cards"
ARMS = (st.INTACT, st.repair.LIFT, *st.repair.FILES, st.repair.CUT, *st.order.FILES)
SEED = 891403
MODES = ("alone", "first", "last", "missing", "unrelated")


def panel():
    result = []
    for q in t.panel():
        if q["need"] != "read":
            continue
        for m in MODES:
            result.append(
                {
                    **q,
                    "uid": q["uid"] + "/" + m,
                    "parent": q["uid"],
                    "layout": m,
                    "need": "catalog" if m in MODES[3:] else "read",
                }
            )
    random.Random(SEED).shuffle(result)
    if len(result) != 120 or len({q["uid"] for q in result}) != 120:
        raise ValueError("Missing contrasts")
    return result


def render(q, history, cat, directory=t.book):
    if (
        directory is not t.book
        or q["observation"] != q["month"]
        or len(q["others"]) != 2
    ):
        raise ValueError("Different evidence")
    cards = [q["name"]] if q["need"] == "read" else []
    if q["layout"] in ("first", "unrelated"):
        cards.extend(q["others"])
    elif q["layout"] == "last":
        cards = list(q["others"]) + cards
    lines = [
        q["q"],
        *[e.source_text(cat, "facts", key, directory) for key in cards],
        e.source_text(cat, "web", q["month"], directory),
    ]
    return e.prompt(
        {**q, "q": "\n".join(lines), "need": "both"}, history, cat, directory
    )


def marker(k, mode="direct"):
    if k not in ARMS or mode != "direct":
        raise ValueError("Unknown trial")
    return ROOT / k / "direct.json"


def config(k, mode="direct"):
    marker(k, mode)
    cat = read(t.x.h.SNAPSHOT)
    items = panel()
    prompts = [render(q, [], cat) for q in items]
    if len(set(prompts)) != len(items) or any(
        t.render(q, [], cat) != text
        for q, text in zip(items, prompts, strict=True)
        if q["layout"] in ("first", "unrelated")
    ):
        raise ValueError("Changed reference prompt")
    return {**st.spec(k, mode), "version_cards": 1, "design": digest((items, prompts))}


async def evaluate(engine, mode, items=None):
    from mcp_client import connect

    if items is not None or mode != "direct":
        raise ValueError("Unexpected prompts")
    await t.evaluate(None, mode)
    cat = read(t.x.h.SNAPSHOT)
    async with connect() as call:
        return await e.assess(engine, call, mode, cat, panel(), t.book, render=render)


def score(rows):
    cat = read(t.x.h.SNAPSHOT)
    out = {
        m: {k: set() for k in ("right", "type", "web", "grounded", "again")}
        for m in MODES
    }
    for q, rec in zip(panel(), rows, strict=True):
        if q["uid"] != rec["uid"]:
            raise ValueError("Wrong order")
        v = e.score(q, rec["actions"], cat, e.pr.MODES["direct"], t.book)
        bucket = out[q["layout"]]
        for key, good in (
            ("type", v["first"]),
            ("right", v["minimal"]),
            ("grounded", v["correct"]),
            (
                "again",
                q["need"] == "catalog" and v["first"] and rec["actions"][1][0] == "web",
            ),
            ("web", rec["actions"][0][0] == "web"),
        ):
            if good:
                bucket[key].add(q["parent"])
    return out


def checked(k):
    rec = read(marker(k))
    if config(k) != rec["config"] or digest(rec["data"]) != rec["digest"]:
        raise ValueError("Different reading test")
    return score(rec["data"]["rows"])


def by_exhibit(results):
    first = results["first"]["right"]
    last = results["last"]["right"]
    pairs = {name: set() for name in t.book.TOPICS}
    for q in panel():
        pairs[q["name"]].add(q["parent"])
    if len(pairs) != 12 or any(len(s) != 2 for s in pairs.values()):
        raise ValueError("Incomplete comparison directions")
    change = [len(s & last) - len(s & first) for s in pairs.values()]
    return (
        len(last - first),
        len(first - last),
        sum(x > 0 for x in change),
        sum(x < 0 for x in change),
    )


def run(k):
    cfg = config(k)
    if k == st.INTACT:
        rows, cost = e.run_student(
            k, "direct", marker(k).parent, evaluate_panel=evaluate
        )
    else:
        rows, cost = st.trial.adapter(
            k,
            "direct",
            config=config,
            path=marker,
            evaluator=evaluate,
            files=st.adapter_files(k),
        )
    data = {"rows": rows, "cost": cost}
    expected = score(rows)
    if cfg != config(k):
        raise ValueError("Different adapter")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(k) != expected:
        raise ValueError("Changed scores")
    print(k, [len(expected[m]["right"]) for m in MODES], flush=True)


def jobs(arms=ARMS):
    from campaign import Work

    for k in arms:
        yield Work(
            "lift-cards-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "lift_cards.py",
                k,
            ),
            (st.marker(k, "direct"), st.repair.DONE),
        )


def report():
    records = {k: checked(k) for k in ARMS if marker(k).exists()}
    if not records:
        return []
    lines = [
        "### Does an unrelated card trigger a redundant lookup?",
        "",
        "These [paired versions](ACTIVATIONS.md#does-the-reader-know-which-card-belongs-to-the-question) share each question and its observation. Alone includes just the relevant card. First and Last place it before or after two unrelated cards. Missing has no cards and Unrelated has only the two unrelated cards. Both require a catalog lookup. No question requires a web call. Two layouts repeat existing prompts. Each score counts complete decisions out of 24, with no unnecessary lookups.",
        "",
        "| File | Alone | First | Last | Both orders | Missing | Unrelated | All five |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in records.items():
        a, b, c, m, u = [d[key]["right"] for key in MODES]
        lines.append(
            row(
                st.ALL[k],
                len(a),
                len(b),
                len(c),
                len(b & c),
                len(m),
                len(u),
                len(a & b & c & m & u),
            )
        )
    lines += [
        "",
        "Each cell below counts correct first actions and redundant first web calls. A reading question requires a valid answer action, independently of whether the verdict is correct. A lookup requires the exact card request.",
        "",
        "| File | Alone | First | Last | Missing | Unrelated |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, d in records.items():
        lines.append(
            row(
                st.ALL[k], *(f"{len(d[m]['type'])} / {len(d[m]['web'])}" for m in MODES)
            )
        )
    lines += [
        "",
        "Moving the relevant card from first to last keeps the records fixed. The first two counts compare individual questions. The final two compare the number correct across both directions for each of the 12 exhibits. Exhibits can tie, including if the model trades one direction for the other. All files share the same examples.",
        "",
        "| File | Gained /24 | Lost /24 | Exhibits improved /12 | Exhibits declined /12 |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(row(st.ALL[k], *by_exhibit(d)) for k, d in records.items())
    lines += [
        "",
        "### How many answers were right despite an extra call?",
        "",
        "Both conditions supply the observation and require a card lookup. Card first counts correct first requests. Then web counts the subset that requested an unnecessary observation next. Grounded counts correct final verdicts with matching evidence and all required lookups, allowing extra calls and any order. Strict also requires the minimal sequence. These are different assessments of the same raw responses.",
        "",
        "| File | Condition | Card first /24 | Then web | Grounded /24 | Strict /24 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, d in records.items():
        for m in ("missing", "unrelated"):
            lines.append(
                row(
                    st.ALL[k],
                    m,
                    *(len(d[m][key]) for key in ("type", "again", "grounded", "right")),
                )
            )
    return [*lines, ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ARMS)
    run(parser.parse_args().model)
