"""Change the requested subject and reverse the display order independently."""

import argparse
import itertools
import random

import card_focus as f
import channel_deploy
import next_lookup
import pair_catalog as book
import record_swap as s
from inquiry import write
from skills_probe import digest
from width_study import read

e, h = f.e, f.h
FILES = {
    "teacher": "120B teacher",
    f.SOURCE: "Original order, refitted",
    f.n.TEACHER: "Nineteen refitted",
    "gain-after": "All sorted, refitted",
    **f.TRAINED,
    **channel_deploy.EVIDENCE,
    **next_lookup.FILES,
}
LONG = ("teacher", f.SOURCE, *f.TRAINED)
ROOT = f.ROOT / "two-cards"
ROLES = {
    "web": "Measurement missing",
    "read": "Both readings supplied",
    "both": "Neither card applies",
}


def questions():
    rows = []
    for pair, role, above in itertools.product(range(6), ROLES, (False, True)):
        start = 2 * pair
        subjects = range(2) if role != "both" else (2 + pair % 2,)
        for target, cards, events in itertools.product(
            subjects, range(2), range(2) if role == "read" else (0,)
        ):
            name = book.TOPICS[(start + target) % 12]
            row_id = f"{pair}-{role}-{int(above)}-{target}-{cards}-{events}"
            op = "at least" if above else "less than"
            rows.append(
                {
                    "uid": row_id,
                    "group": f"{pair}-{int(above)}",
                    "need": role,
                    "names": book.TOPICS[start : start + 2],
                    "card_order": cards,
                    "web_order": events,
                    "name": name,
                    "month": book.MONTHS[name],
                    "card": book.NUMBERS[name],
                    "above": above,
                    "threshold": 7.2,
                    "q": f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} 7.2?",
                }
            )
    random.Random(728514).shuffle(rows)
    return rows


def render(q, history, catalog, directory=book):
    if directory is not book:
        raise ValueError("Unmatched directory")
    names = q["names"]
    cards = names[::-1] if q["card_order"] else names
    evidence = [e.source_text(catalog, "facts", name, directory) for name in cards]
    if q["need"] == "read":
        events = names[::-1] if q["web_order"] else names
        evidence.extend(
            e.source_text(catalog, "web", book.MONTHS[name], directory)
            for name in events
        )
    custom = {**q, "need": "both", "q": "\n".join([q["q"], *evidence])}
    return e.prompt(custom, history, catalog, directory)


def design(catalog):
    if (
        len(set(book.TOPICS)) != 12
        or set(book.TOPICS) & (set(e.task.TOPICS) | set(h.cards.TOPICS) | set(s.TOPICS))
        or len(set(book.NUMBERS.values())) != 12
        or set(book.NUMBERS.values())
        & {x["card"] for x in e.questions() + h.questions() + s.items(0)}
        or set(book.MONTHS.values()) != set(catalog)
    ):
        raise ValueError("Overlapping exhibits")
    rows = questions()
    inputs = []
    for q in rows:
        shown = q["names"]
        if (q["name"] in shown) != (q["need"] != "both") or sum(
            catalog[book.MONTHS[n]]["magnitude"] >= 7.2 for n in shown
        ) != 1:
            raise ValueError("Faulty comparison")
        inputs.append(render(q, [], catalog))
    if len(set(inputs)) != 168 or len({q["uid"] for q in rows}) != 168:
        raise ValueError("Repeated item")
    return digest([rows, inputs, book.CARDS, e.NEEDS])


async def evaluate(engine, mode, items=None):
    from mcp_client import connect

    if mode not in e.pr.MODES or items is not None:
        raise ValueError("Unrecognized task")
    catalog = read(h.SNAPSHOT)
    design(catalog)
    async with connect() as call:
        for key in book.TOPICS:
            month = book.MONTHS[key]
            if await call("peak_event", month=month) != catalog[month]:
                raise ValueError("Changed public record")
            for kind, arg in (("facts", key), ("web", month)):
                if await book.evidence(call, kind, arg) != e.source_text(
                    catalog, kind, arg, book
                ):
                    raise ValueError("Evidence mismatch")
        if engine is None:
            return
        return await e.assess(
            engine, call, mode, catalog, questions(), book, render=render
        )


def marker(k, mode):
    return ROOT / k / (mode + ".json")


def spec(k, mode):
    catalog = read(h.SNAPSHOT)
    return {
        "version": 1,
        "questions": design(catalog),
        "source": h.validate(catalog),
        "model": e.rev.fingerprint(k),
        "mode": mode,
        "tokens": e.pr.MODES[mode],
    }


def score(rows, catalog, mode):
    results = {}
    stages = {"web": 0, "early": 0, "other": 0}
    for answer, q in zip(rows, questions(), strict=True):
        key = q["uid"]
        if key != answer["uid"] or key in results:
            raise ValueError("Unpaired response")
        metrics = e.score(q, answer["actions"], catalog, e.pr.MODES[mode], book)
        results[key] = metrics
        if q["need"] == "both" and metrics["first"]:
            kind, argument, _ = answer["actions"][1]
            if kind == "web" and argument == e.keys(q)["web"]:
                stages["web"] += 1
            elif kind == "answer":
                stages["early"] += 1
            else:
                stages["other"] += 1
    out = {}
    for role in ROLES:
        qs = [q for q in questions() if q["need"] == role]
        wins = {q["uid"] for q in qs if results[q["uid"]]["minimal"]}
        groups = {q["group"] for q in qs}
        all_ok = {
            g for g in groups if all(q["uid"] in wins for q in qs if q["group"] == g)
        }
        by_pos = [
            sum(
                q["uid"] in wins
                for q in qs
                if q["names"][pos ^ q["card_order"]] == q["name"]
            )
            for pos in (0, 1)
        ]
        out[role] = {
            "count": len(qs),
            "wins": wins,
            "all": all_ok,
            "positions": by_pos,
            **{
                name: sum(results[q["uid"]][name] for q in qs)
                for name in ("first", "correct", "cut")
            },
        }
    if sum(stages.values()) != out["both"]["first"]:
        raise ValueError("Incomplete second actions")
    out["both"]["stages"] = stages
    return out


def checked(k, mode):
    data = read(marker(k, mode))
    if data["spec"] != spec(k, mode) or digest(data["rows"]) != data["digest"]:
        raise ValueError("Changed evaluation")
    return score(data["rows"], read(h.SNAPSHOT), mode)


def save(k, mode, rows, resources):
    score(rows, read(h.SNAPSHOT), mode)
    write(
        marker(k, mode),
        {
            "spec": spec(k, mode),
            "rows": rows,
            "digest": digest(rows),
            "resources": resources,
        },
    )
    checked(k, mode)


async def teacher(engine, k, meta):
    if k != "teacher":
        raise ValueError("Wrong engine")
    mode = meta["mode"]
    if not marker(k, mode).exists():
        save(k, mode, await evaluate(engine, mode), {})
    checked(k, mode)
    if mode == "direct":
        import quick_reasoning

        await quick_reasoning.teacher(engine, k, meta)


def jobs(mode):
    from campaign import Work

    for k in FILES if mode == "direct" else LONG:
        cmd = (".local/research-tools/bin/python", "-u")
        if k != "teacher":
            cmd = ("flock", ".local/gpu.lock", *cmd, "memory_watch.py")
        yield Work(
            f"paired-cards-{k}-{mode}",
            marker(k, mode),
            (*cmd, "paired_evidence.py", k, mode),
            (h.SNAPSHOT, h.marker(k, "direct")),
        )


def report():
    from followups import row

    table = []
    steps = []
    for mode, limit in e.pr.MODES.items():
        seen = {k: checked(k, mode) for k in FILES if marker(k, mode).exists()}
        for k, scores in seen.items():
            both = scores["both"]
            stages = both["stages"]
            steps.append(
                row(
                    limit,
                    FILES[k],
                    both["first"],
                    stages["web"],
                    stages["early"],
                    stages["other"],
                    len(both["wins"]),
                )
            )
            for role, sc in scores.items():
                miss = (
                    len(seen["teacher"][role]["wins"] - sc["wins"])
                    if k != "teacher" and "teacher" in seen
                    else "–"
                )
                table.append(
                    row(
                        limit,
                        FILES[k],
                        ROLES[role],
                        sc["count"],
                        sc["first"],
                        sc["correct"],
                        len(sc["wins"]),
                        *(sc["positions"] if role != "both" else ["–", "–"]),
                        len(sc["all"]),
                        miss,
                        sc["cut"],
                    )
                )
    if not table:
        return []
    return [
        "## Does the decision follow the right subject in either card order?",
        "",
        "With [two cards](ACTIVATIONS.md#which-of-two-cards-is-relevant) on screen, a subject change can reverse the answer. The same two cards are also presented in reverse order. Reading supplies both observations in both orders, independently of the cards. In the third condition neither card matches and the student has to look up a different card first. The twelve exhibits are new. The underlying public measurements are reused.",
        "",
        "First counts the correct request and argument, or a formatted answer for reading. Correct requires both sources, the right verdict, card and value. Minimal also forbids redundant actions. Left and Right divide minimal successes by whether the needed card appeared first or second. Each position has half the trials in that row. All requires every version in a group to pass. Missed counts minimal teacher successes lost under the same budget. Cut counts unfinished replies.",
        "",
        "| Tokens | File | Condition | Trials | First | Correct | Minimal | Left | Right | All /12 | Missed | Cut |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "### After finding the right card, does the model request the measurement?",
        "",
        "Neither displayed card applies. Of the 24 trials, Card counts correct first requests. Among those, Web counts requests for the right month, Early counts answers given before retrieving a measurement, and Other counts all remaining second actions. Complete requires a grounded decision after both correct calls.",
        "",
        "| Tokens | File | Card /24 | Web | Early | Other | Complete /24 |",
        "|---:|---|---:|---:|---:|---:|---:|",
        *steps,
        "",
    ]


if __name__ == "__main__":
    import asyncio

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("k", choices=(*FILES, "inputs"))
    p.add_argument("mode", choices=e.pr.MODES)
    args = p.parse_args()
    k, mode = args.k, args.mode
    if k == "inputs":
        asyncio.run(evaluate(None, mode))
    elif k == "teacher":
        from tool_names import run_session

        run_session(
            k,
            {"mode": mode},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        save(
            k,
            mode,
            *e.run_student(k, mode, marker(k, mode).parent, evaluate_panel=evaluate),
        )
