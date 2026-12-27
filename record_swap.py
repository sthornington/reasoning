"""Require the same question to track a new record across two catalog editions."""

import argparse

import card_focus
import channel_deploy
import norm_transfer as n
from inquiry import write
from skills_probe import digest
from swapped_catalog import TOPICS, Directory
from width_study import read

h, e = n.h, n.e
MODE = "direct"
FILES = {
    "teacher": "120B teacher",
    n.TEACHER: "Teacher scales",
    n.SOURCE: "Joint reduction",
    h.LEAD: "Selected nineteen",
    "cmd-tight": "Conditional, no space",
    n.PARENT: "Parent scales",
    "gain-attn": "Attention scales",
    "gain-ffn": "Feed-forward scales",
    **n.MIXED,
    **n.b.CONTROLS,
    **n.ORDERED,
    **n.REPLAY,
    **card_focus.ALL,
    **channel_deploy.EVIDENCE,
}
ROOT = h.ROOT / "counterfactual-cards"
BOOKS = tuple(Directory(j) for j in range(2))


def marker(k):
    return ROOT / k / "complete.json"


def items(j):
    directory = BOOKS[j]
    return [
        {
            "uid": f"{role}-{i}-{kind}-{int(above)}",
            "need": role,
            "name": name,
            "card": directory.numbers[name],
            "month": directory.MONTHS[name],
            "above": above,
            "threshold": threshold,
            "condition": kind,
            "q": f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {threshold:.1f}?",
        }
        for role in e.NEEDS
        for i, name in enumerate(TOPICS)
        for kind, threshold in (("flip", 7.2), ("stable", 6.7 if i % 2 else 7.9))
        for above, op in ((True, "at least"), (False, "less than"))
    ]


def verify_design(catalog):
    a, z = BOOKS
    if (
        set(TOPICS) & (set(h.cards.TOPICS) | set(e.task.TOPICS))
        or len(set(TOPICS)) != 12
        or set(a.numbers.values()) & {q["card"] for q in h.questions() + e.questions()}
        or a.numbers != z.numbers
        or len(set(a.numbers.values())) != 12
        or any(set(book.MONTHS.values()) != set(catalog) for book in BOOKS)
    ):
        raise ValueError("Unmatched catalogs")
    for x, y in zip(items(0), items(1), strict=True):
        if (
            x["month"] == y["month"]
            or {**x, "month": y["month"]} != y
            or (e.target(x, catalog) != e.target(y, catalog))
            != (x["condition"] == "flip")
        ):
            raise ValueError("Inconsistent intervention")
        if x["need"] == "both" and e.prompt(x, [], catalog, a) != e.prompt(
            y, [], catalog, z
        ):
            raise ValueError("Edition leaked into initial prompt")
    return digest([[book.CARDS, items(i)] for i, book in enumerate(BOOKS)])


def spec(k):
    catalog = read(h.SNAPSHOT)
    return {
        "version": 1,
        "model": e.rev.fingerprint(k),
        "teacher": k == "teacher",
        "mode": MODE,
        "limit": e.pr.MODES[MODE],
        "system": digest((e.SYSTEM, e.NEEDS)),
        "sources": h.validate(catalog),
        "inputs": verify_design(catalog),
    }


def as_decimal(catalog):
    changed = {m: {**r, "magnitude": float(r["magnitude"])} for m, r in catalog.items()}
    diffs = [
        (str(r["magnitude"]), str(changed[m]["magnitude"]))
        for m, r in catalog.items()
        if str(r["magnitude"]) != str(changed[m]["magnitude"])
    ]
    if changed != catalog or diffs != [("7", "7.0")]:
        raise ValueError("Unexpected formatting change")
    return changed


async def evaluate(engine, mode, unused=None, *, decimal=False):
    from mcp_client import connect

    if mode not in e.pr.MODES or unused is not None:
        raise ValueError("Unknown test mode or inputs")
    catalog = read(h.SNAPSHOT)
    verify_design(catalog)
    out = []
    async with connect() as call:
        for month, record in catalog.items():
            if await call("peak_event", month=month) != record:
                raise ValueError("Changed public record")
        if decimal:
            catalog = as_decimal(catalog)
        for j, directory in enumerate(BOOKS):
            if decimal:
                directory = Directory(j, decimal=True)
            for name in TOPICS:
                if await directory.evidence(call, "facts", name) != e.source_text(
                    catalog, "facts", name, directory
                ):
                    raise ValueError("Changed card")
            if engine is not None:
                print("Catalog edition", j, flush=True)
                out.append(
                    await e.assess(engine, call, mode, catalog, items(j), directory)
                )
    return out


def verdicts(parts, questions, kind):
    keys = [
        q["uid"]
        for q in questions
        if q["condition"] == kind and all(p[q["uid"]]["cited"] for p in parts)
    ]
    changed = sum(parts[0][k]["verdict"] != parts[1][k]["verdict"] for k in keys)
    right = sum(all(p[k]["correct"] for p in parts) for k in keys)
    return [len(keys), changed, right]


def metrics(rows, catalog, mode=MODE):
    parts = []
    for j, (panel, directory) in enumerate(zip(rows, BOOKS, strict=True)):
        data = {}
        for q, rec in zip(items(j), panel, strict=True):
            if rec["uid"] != q["uid"] or q["uid"] in data:
                raise ValueError("Missing or repeated answer")
            score = e.score(q, rec["actions"], catalog, e.pr.MODES[mode], directory)
            score["unsupported"] = (
                rec["actions"][-1][0] == "answer" and not score["sufficient"]
            )
            last = rec["actions"][-1]
            score.update(verdict=None, cited=False)
            if last[0] == "answer" and score["sufficient"]:
                verdict, card, value = last[1].split()
                score.update(
                    verdict=verdict,
                    cited=card == q["card"]
                    and float(value) == catalog[q["month"]]["magnitude"],
                )
            data[q["uid"]] = score
        parts.append(data)
    result = {}
    for role in e.NEEDS:
        questions = [q for q in items(0) if q["need"] == role]
        attempts = [panel[q["uid"]] for q in questions for panel in parts]
        successes = {
            q["uid"]
            for q in questions
            if all(panel[q["uid"]]["minimal"] for panel in parts)
        }
        result[role] = {
            "verdicts": {k: verdicts(parts, questions, k) for k in ("flip", "stable")},
            **{
                key: sum(x[key] for x in attempts)
                for key in ("first", "correct", "minimal", "unsupported", "cut")
            },
            **{
                kind: {
                    q["uid"]
                    for q in questions
                    if q["condition"] == kind and q["uid"] in successes
                }
                for kind in ("flip", "stable")
            },
            "all": {
                name
                for name in TOPICS
                if all(q["uid"] in successes for q in questions if q["name"] == name)
            },
        }
    return result


def checked(k):
    rec = read(marker(k))
    if rec["spec"] != spec(k) or rec["digest"] != digest(rec["rows"]):
        raise ValueError("Changed paired test")
    return metrics(rec["rows"], read(h.SNAPSHOT))


def save(k, rows, resources):
    metrics(rows, read(h.SNAPSHOT))
    write(
        marker(k),
        {"spec": spec(k), "rows": rows, "resources": resources, "digest": digest(rows)},
    )
    checked(k)


async def teacher(engine, k, meta):
    if k != "teacher":
        raise ValueError("Teacher required")
    if not marker(k).exists():
        save(k, await evaluate(engine, MODE), {})
    checked(k)


def jobs():
    from campaign import Work

    for k in FILES:
        cmd = (".local/research-tools/bin/python", "-u")
        if k != "teacher":
            cmd = ("flock", ".local/gpu.lock", *cmd, "memory_watch.py")
        yield Work(
            "month-change-" + k,
            marker(k),
            (*cmd, "record_swap.py", k),
            (h.SNAPSHOT, h.marker(k, MODE)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=(*FILES, "inputs"))
    key = p.parse_args().key
    if key == "inputs":
        import asyncio

        asyncio.run(evaluate(None, MODE))
    elif key == "teacher":
        from tool_names import run_session

        run_session(
            key,
            {},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        save(
            key, *e.run_student(key, MODE, marker(key).parent, evaluate_panel=evaluate)
        )


def report():
    from choice_report import NEEDS
    from followups import row
    from trained_report import overlap

    seen = {k: checked(k) for k in FILES if marker(k).exists()}
    if not seen:
        return []
    counts, details = [], []
    for k, result in seen.items():
        for role, d in result.items():
            missed = (
                len(seen["teacher"][role]["all"] - d["all"])
                if "teacher" in seen and k != "teacher"
                else "–"
            )
            counts.append(
                row(
                    FILES[k],
                    NEEDS[role],
                    *(
                        d[q]
                        for q in ("first", "correct", "minimal", "unsupported", "cut")
                    ),
                    *(len(d[q]) for q in ("flip", "stable", "all")),
                    missed,
                )
            )
            if k != "teacher" and "teacher" in seen:
                for name, label in (("flip", "Crossing"), ("stable", "Stable")):
                    details.append(
                        row(
                            FILES[k],
                            NEEDS[role],
                            label,
                            *overlap(seen["teacher"][role][name], d[name]),
                        )
                    )
    decisions = [
        row(FILES[k], NEEDS[role], *d["verdicts"]["flip"], *d["verdicts"]["stable"])
        for k, result in seen.items()
        for role, d in result.items()
    ]
    lines = [
        "## Does the answer follow the changed record?",
        "",
        "Two [catalog editions](ACTIVATIONS.md#will-the-decision-follow-a-changed-record-for-the-same-question) give the same new exhibit a different month. Both use the same twelve public records. When neither source is supplied, the first prompt is identical. At a threshold of 7.2 the decision must reverse. At a second threshold it must stay fixed while the reported value changes. Each comparison is also asked in the opposite direction.",
        "",
        "Each row covers 96 trials across two editions, with 24 tokens per turn. First checks the required request and argument, or a properly formed answer for reading. Correct requires both records and the right verdict, identifier and value. Minimal also forbids extra calls. Unsupported counts answers submitted with missing evidence. Cut counts unfinished replies.",
        "",
        "Crossing and Stable count questions with minimal success in both editions, each out of 24. All counts exhibits where both directions passed at both thresholds in both editions. Missed counts exhibits where the direct 120B teacher achieved this and the student did not.",
        "",
        "| File | Missing | First | Correct | Minimal | Unsupported | Cut | Crossing | Stable | All /12 | Missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *counts,
        "",
        "### When both citations are accurate, does the verdict change appropriately?",
        "",
        "Cited counts questions where both editions yielded the right card number and magnitude after obtaining the required evidence. There are at most 24 per threshold condition. Changed counts verdict reversals among those questions. Right requires both verdicts to be correct. A reversal is required for Crossing and is an error for Stable. This diagnostic allows extra calls. Compare the counts with their own denominators.",
        "",
        "| File | Missing | Crossing cited | Changed | Right | Stable cited | Changed | Right |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *decisions,
        "",
    ]
    if details:
        lines += [
            "The matched comparison counts how many of the teacher's paired decisions each student kept, lost and added on the same 24 questions.",
            "",
            "| File | Missing | Threshold | Kept | Lost | Added |",
            "|---|---|---|---:|---:|---:|",
            *details,
            "",
        ]
    return lines
