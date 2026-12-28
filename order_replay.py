"""Replay the independent MCP catalog with the two original cards exchanged."""

import argparse
import asyncio
import re
from collections import Counter

import gate_trial as g
import order_pair as p
from card_order_report import pair_counts
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = g.ROOT / "card-reversal"
MODE = "direct"
PARENTS = {"intact": p.f.r.LIFT, "cut": p.f.r.CUT}


def variants(kind):
    zero, full, *_ = p.o.arms(kind)
    return (PARENTS[kind], zero, full, *p.arms(kind))


FILES = {k: g.FILES[k] for k in ("teacher", *variants("intact"), *variants("cut"))}


def cases():
    return [{**q, "others": q["others"][::-1]} for q in g.panel()]


def verify(catalog, changed):
    original = g.panel()
    if len(changed) != 144 or len({q["uid"] for q in changed}) != 144:
        raise ValueError("Incomplete catalog")
    prompts = []
    for a, b in zip(original, changed, strict=True):
        if b != {**a, "others": a["others"][::-1]} or a == b:
            raise ValueError("Only the two cards may change order")
        history = []
        for step in (*g.e.NEEDS[a["need"]], None):
            sys, first = g.render(a, history, catalog)
            other, second = g.render(b, history, catalog)
            left, right = first.splitlines(), second.splitlines()
            if (
                sys != other
                or first == second
                or sorted(left) != sorted(right)
                or sum(x != y for x, y in zip(left, right, strict=True)) != 2
            ):
                raise ValueError("Different prompt outside the card swap")
            prompts.append((sys, second))
            if step:
                history.append((step, g.e.keys(a)[step]))
    if len(set(prompts)) != len(prompts):
        raise ValueError("Repeated history")
    return digest((changed, prompts))


def marker(k, mode=MODE):
    if k not in FILES or mode != MODE:
        raise ValueError("Unknown paired deployment")
    return ROOT / (k + ".json")


def spec(k, mode=MODE):
    marker(k, mode)
    original = read(g.marker(k, mode))
    if (
        original["config"] != g.spec(k, mode)
        or digest(original["data"]) != original["digest"]
    ):
        raise ValueError("Changed original run")
    return {
        **original["config"],
        "original": original["digest"],
        "reversed": verify(read(g.h.x.h.SNAPSHOT), cases()),
        "audit": 1,
    }


async def evaluate(engine, mode):
    if mode != MODE:
        raise ValueError("Mismatched token budget")
    changed = cases()
    verify(read(g.h.x.h.SNAPSHOT), changed)
    return await g.evaluate(engine, mode, cases=changed)


def checked(k):
    doc = read(marker(k))
    if doc["config"] != spec(k) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Different order replay")
    d = doc["data"]
    if k == "teacher":
        validate_diagnostic(d["cost"])
    if k != "teacher":
        cost = d["cost"]
        if (
            not 0 < cost["seconds"] < 1e5
            or set(cost["buffers"]) != {"model", "adapter", "KV", "compute"}
            or not all(0 < v < 1e6 for v in cost["buffers"].values())
        ):
            raise ValueError("Missing deployment costs")
    return g.checked(k, MODE)[0], g.score(d["rows"], MODE, cases=cases())


def save(k, cfg, rows, cost):
    if cfg != spec(k):
        raise ValueError("Conditions changed")
    scored = g.score(rows, MODE, cases=cases())
    data = {"rows": rows, "cost": cost}
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    before, after = checked(k)
    if after != scored:
        raise ValueError("Failed score replay")
    print(k, summary(before, after), flush=True)


REASONS = ("case", "punctuation", "unknown", "malformed", "verdict", "empty", "other")


def classify(text, q):
    """Classify a rejected initial response without accepting or saving its content."""
    text = text.strip()
    if not text:
        return "empty"
    kind = g.e.NEEDS[q["need"]][0]
    gold = ("FACT" if kind == "facts" else "WEB") + " " + g.e.keys(q)[kind]
    if " ".join(text.split()).casefold() == gold.casefold():
        return "case"
    words = re.findall(r"[A-Za-z0-9]+", text.casefold())
    if words == re.findall(r"[A-Za-z0-9]+", gold.casefold()) and text.isascii():
        return "punctuation"
    if words and words[0] in ("web", "fact"):
        return "unknown" if len(text.split()) == 2 else "malformed"
    if words and words[0] in ("yes", "no"):
        return "verdict"
    return "other"


def audit(questions, responses, rows):
    counts = Counter()
    same = 0
    for q, (text, n, done), record in zip(questions, responses, rows, strict=True):
        if q["uid"] != record["uid"]:
            raise ValueError("Different replay question")
        if q["need"] == "read":
            continue
        action = g.e.parse(text, done, g.book)
        same += [*action, n] == record["actions"][0]
        if action[0] == "invalid":
            counts[classify(text, q)] += 1
    result = {"matched": same, "invalid": sum(counts.values()), "reasons": dict(counts)}
    validate_diagnostic(result)
    return result


def validate_diagnostic(stats):
    if (
        set(stats) != {"matched", "invalid", "reasons"}
        or not set(stats["reasons"]) <= set(REASONS)
        or not all(
            isinstance(v, int) and 0 <= v <= 120
            for v in (stats["matched"], stats["invalid"], *stats["reasons"].values())
        )
        or sum(stats["reasons"].values()) != stats["invalid"]
    ):
        raise ValueError("Unaccounted initial responses")


async def teacher(engine, k, cfg):
    # Reproduce the first batch of the original run to classify rejected commands.
    # All recorded scores continue to use the original strict parser.
    old = read(g.marker(k, MODE))["data"]["rows"]
    catalog = read(g.h.x.h.SNAPSHOT)
    questions = g.panel()
    replies = engine.generate(
        [g.render(q, [], catalog) for q in questions], g.t.MODE[MODE]
    )
    diagnostic = audit(questions, replies, old)
    save(k, cfg, await evaluate(engine, MODE), diagnostic)


def run(k):
    cfg = spec(k)
    if k == "teacher":
        from tool_names import run_session

        run_session(
            k,
            cfg,
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
        return
    rows, cost = g.t.trial.adapter(
        k,
        MODE,
        config=spec,
        path=marker,
        evaluator=evaluate,
        files=g.t.adapter_files(k),
    )
    save(k, cfg, rows, cost)


def job(k):
    from campaign import Work

    python = ".local/research-tools/bin/python"
    cmd = (python, "-u", "order_replay.py", k)
    if k != "teacher":
        cmd = (
            "flock",
            ".local/gpu.lock",
            python,
            "-u",
            "memory_watch.py",
            "order_replay.py",
            k,
        )
    return Work("order-replay-" + k, marker(k), cmd, (g.marker(k, MODE),))


def summary(before, after):
    common = before["minimal"] & after["minimal"]
    complete = before["pairs"] & after["pairs"]
    readings = before["reading"] & after["reading"]
    if {(x, c) for x, c, b in common if b and (x, c, False) in common} != complete:
        raise ValueError("Misaligned directions")
    return [
        len(before["minimal"]),
        len(after["minimal"]),
        len(common),
        len(complete),
        len(before["correct"] & after["correct"]),
        len(readings),
        len(before["whole"] & after["whole"]),
    ]


def first_report(mode):
    if not g.marker("teacher", mode).exists():
        return []
    limit = g.t.MODE[mode]
    data = read(g.marker("teacher", mode))["data"]["rows"]
    groups = {name: [] for name in g.e.NEEDS}
    for q, r in zip(g.panel(), data, strict=True):
        if q["uid"] != r["uid"]:
            raise ValueError("Teacher panel changed")
        groups[q["need"]].append(r["actions"][0])
    lines = []
    for key, title in (
        ("both", "Both tools"),
        ("catalog", "Card only"),
        ("web", "Measurement only"),
        ("read", "Reading"),
    ):
        turns = groups[key]
        labels = Counter(a for a, b, n in turns)
        values = [labels[k] for k in ("facts", "web", "answer", "invalid", "cutoff")]
        if sum(values) != len(turns):
            raise ValueError("Unrecognized first reply")
        lengths = Counter(n for a, b, n in turns if a == "invalid")
        common = lengths.most_common(1)
        lines.append(
            row(
                title,
                len(turns),
                *values,
                f"{common[0][0]} / {common[0][1]}" if common else "–",
            )
        )
    return [
        f"### How does the teacher start each task at {limit} tokens?",
        "",
        "The initial action table counts command types before checking their arguments against the task. Invalid means generation finished but the parser rejected the reply. Cutoff means the reply did not finish. The final column gives the most frequent length among invalid replies and its count. The original records omit rejected text, so length alone cannot identify what went wrong.",
        "",
        "| Required | Tasks | Card | Measurement | Answer | Invalid | Cutoff | Tokens / count |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def diagnostic_report():
    if not marker("teacher").exists():
        return []
    data = read(marker("teacher"))["data"]["cost"]
    validate_diagnostic(data)
    return [
        f"The teacher repeated the first turn with the original order. Its parsed action and token count matched the earlier record for {data['matched']} of 120 tool questions. Rejected text was discarded. We classified {data['invalid']} completed invalid responses. The first two categories check whether the text matches the required command after normalizing case or comparing words and numbers. These diagnostic counts never change the score.",
        "",
        "| Case only | Punctuation or spacing | Other two-part command | Other command shape | Verdict-like | Empty | Other |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        row(*(data["reasons"].get(k, 0) for k in REASONS)),
        "",
    ]


def report():
    states = {k: checked(k) for k in FILES if marker(k).exists()}
    if not states:
        return []
    gold = (
        set.intersection(*(v["minimal"] for v in states["teacher"]))
        if "teacher" in states
        else None
    )
    lines = []
    pairs = []
    for k, (one, two) in states.items():
        keep = one["minimal"] & two["minimal"]
        kept = [len(gold & keep), len(gold - keep)] if gold is not None else ["–", "–"]
        lines.append(row(FILES[k], *summary(one, two), *kept))
    for kind in p.f.MODELS:
        parent, zero, full, packed, donors, chosen, other = variants(kind)
        for a, b in [
            (parent, full),
            (zero, full),
            (full, packed),
            (donors, chosen),
            (other, chosen),
            (parent, chosen),
        ]:
            if a not in states or b not in states:
                continue
            cells = []
            for key in ("minimal", "pairs", "correct", "reading"):
                x, y = (states[k][0][key] & states[k][1][key] for k in (a, b))
                cells.append(pair_counts(x, y))
            pairs.append(row(FILES[a], FILES[b], *cells))
    return [
        "### Which complete tool decisions survive reversing the two cards?",
        "",
        "The [paired replay](ACTIVATIONS.md#does-the-model-complete-the-same-task-in-either-card-order) reverses the two original cards in every turn, including after the model chooses a tool. Both runs give 24 tokens per turn. The first three columns count complete grounded decisions with the required calls in order, first in each layout and then in both. Four requires both inequality directions in both orders. Grounded allows extra calls. Reading supplies both records. Whole requires all twelve tasks for an exhibit. The last columns count strict teacher successes in both orders that the model retained or missed.",
        "",
        "| Deployment | Original /120 | Reversed /120 | Both /120 | Four /60 | Grounded both /120 | Reading both /24 | Whole /12 | Teacher kept | Teacher missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        *diagnostic_report(),
        *(
            [
                "Each cell requires success in both layouts and gives the left file only, both files and the right file only.",
                "",
                "| Left | Right | Strict | Four | Grounded | Reading |",
                "|---|---|---:|---:|---:|---:|",
                *pairs,
                "",
            ]
            if pairs
            else []
        ),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=["check", *FILES])
    key = parser.parse_args().key
    if key == "check":
        asyncio.run(evaluate(None, MODE))
    else:
        run(key)
