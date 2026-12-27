"""Localize deduction failures without letting the evaluator solve a step for a model."""

import argparse
import re
import time

import logic_groups as g
import logic_teacher as strong
import next_lookup as x
from inquiry import write
from skills_probe import digest
from width_study import read

e = x.e
ROOT = g.BASE / "staged"
SOURCE = "lookup-fit-all"
FILES = {
    SOURCE: "2.08B direct refit",
    x.SOURCE: "2.08B before refit",
    x.DONOR: "2.69B donor",
    e.TRAINED: "3.22B trained Q4",
    "teacher": "120B direct",
}
MODE = "direct"
LIMIT = e.pr.MODES[MODE]
CLAIM = re.compile(r"The holder is (not )?one of \[([A-Z](?:, [A-Z])?)\]\.")


def statements(q):
    matches = list(CLAIM.finditer(q.prompt))
    if len(matches) != 4 or len(set(q.choices)) != 4:
        raise ValueError("Incomplete claims")
    return matches


def truth(q):
    """Independent key for scoring and supplied-state controls only."""
    bits = tuple(
        "".join(
            str(int((letter in m[2].split(", ")) != bool(m[1]))) for m in statements(q)
        )
        for letter in q.choices
    )
    counts = tuple(row.count("1") for row in bits)
    if (
        counts != q.counts
        or counts.count(q.need) != 1
        or q.choices[counts.index(q.need)] != q.gold
    ):
        raise ValueError("Incorrect deduction key")
    return bits


def judge(q, candidate):
    claims = " ".join(m[0] for m in statements(q))
    return (
        g.DIRECT,
        f"Assume {candidate} holds the key. {claims} In statement order, write 1 for true and 0 for false. Give exactly four digits.",
    )


def count(rows):
    return (
        g.DIRECT,
        "Count the ones separately in each row. Give the four counts in row order as four digits.\n"
        + "\n".join(rows),
    )


def choose(q, totals):
    text = ", ".join(f"{name} = {v}" for name, v in zip(q.choices, totals, strict=True))
    return (
        g.DIRECT,
        f"Number of true statements for each possible holder: {text}. Which holder has exactly {q.need} true statements? Give only the letter.",
    )


def digits(text, highest):
    if not re.fullmatch(rf"[0-{highest}](?:[ ,]*[0-{highest}]){{3}}", text):
        return ""
    return text.replace(" ", "").replace(",", "")


def spec(k):
    tests = g.panel("test")
    controls = []
    for q in tests:
        rows = truth(q)
        controls.append(
            ([judge(q, c) for c in q.choices], count(rows), choose(q, q.counts))
        )
    return {
        "version": 1,
        "model": e.rev.fingerprint(k),
        "limit": LIMIT,
        "questions": g.identity("test"),
        "stages": digest(controls),
    }


class Replay:
    """Evaluate all stages in order or replay each saved response on exactly its input."""

    def __init__(self, engine=None, calls=None):
        self.engine = engine
        self.calls = list(calls or [])
        self.totals = {}

    def ask(self, stage, prompts):
        if stage in self.totals:
            raise ValueError("Duplicate stage")
        if self.engine is not None:
            start = time.monotonic()
            replies = self.engine.generate(prompts, LIMIT) if prompts else []
            replies = [list(r) for r in replies]
            self.calls.append(
                [stage, digest(prompts), replies, time.monotonic() - start]
            )
        else:
            name, fp, replies, elapsed = self.calls.pop(0)
            if name != stage or fp != digest(prompts) or not 0 <= elapsed < 1e6:
                raise ValueError("Changed stage or timing")
        if len(replies) != len(prompts) or any(
            not (
                isinstance(s, str)
                and type(n) is int
                and 0 <= n <= LIMIT
                and type(done) is bool
            )
            for s, n, done in replies
        ):
            raise ValueError("Invalid response")
        self.totals[stage] = sum(n for _, n, _ in replies)
        return [s.strip() if done else "" for s, _, done in replies]


def execute(actor, qs):
    direct = actor.ask("direct", [(g.DIRECT, q.prompt) for q in qs])
    bits = [
        digits(s, 1)
        for s in actor.ask("judge", [judge(q, c) for q in qs for c in q.choices])
    ]
    rows = [tuple(bits[i : i + 4]) for i in range(0, len(bits), 4)]
    valid = [i for i, v in enumerate(rows) if all(v)]
    sums = [""] * len(qs)
    for i, text in zip(
        valid, actor.ask("count", [count(rows[i]) for i in valid]), strict=True
    ):
        sums[i] = digits(text, 4)
    valid = [i for i, v in enumerate(sums) if v]
    answers = [""] * len(qs)
    for i, text in zip(
        valid, actor.ask("choose", [choose(qs[i], sums[i]) for i in valid]), strict=True
    ):
        answers[i] = text

    # Only after the full autonomous path do we construct supplied-state prompts.
    gold = [truth(q) for q in qs]
    supplied = actor.ask("count_control", [count(r) for r in gold])
    reading = actor.ask("choice_control", [choose(q, q.counts) for q in qs])
    keys = ["".join(map(str, q.counts)) for q in qs]
    tables = {i for i in range(len(qs)) if rows[i] == gold[i]}
    correct = {i for i in range(len(qs)) if sums[i] == keys[i]}
    cert = [a if i in tables & correct else "" for i, a in enumerate(answers)]
    return {
        "fixed": sum(
            direct[i] in qs[i].choices and len(set(direct[i : i + 4])) == 1
            for i in range(0, len(qs), 4)
        ),
        "valid": sum(all(r) for r in rows),
        "rows": sum(
            a == b
            for r, t in zip(rows, gold, strict=True)
            for a, b in zip(r, t, strict=True)
        ),
        "tables": len(tables),
        "counts": len(correct),
        "sum_control": sum(
            digits(s, 4) == v for s, v in zip(supplied, keys, strict=True)
        ),
        "tokens": actor.totals,
        **{
            key: strong.metrics(qs, res)
            for key, res in (
                ("direct", direct),
                ("staged", answers),
                ("verified", cert),
                ("reading", reading),
            )
        },
    }


def marker(k):
    return ROOT / k / "results.json"


async def evaluate(engine, mode, items=None):
    if mode != MODE or items is not None:
        raise ValueError("Wrong evaluation")
    actor = Replay(engine)
    execute(actor, g.panel("test"))
    return actor.calls


def replay(calls):
    actor = Replay(calls=calls)
    stats = execute(actor, g.panel("test"))
    if actor.calls:
        raise ValueError("Trailing actions")
    return stats


def checked(k):
    data = read(marker(k))
    if data["spec"] != spec(k) or data["digest"] != digest(data["calls"]):
        raise ValueError("Altered deduction test")
    return replay(data["calls"])


def save(k, calls, resources):
    stats = replay(calls)
    write(
        marker(k),
        {
            "spec": spec(k),
            "calls": calls,
            "digest": digest(calls),
            "resources": resources,
        },
    )
    if checked(k) != stats:
        raise ValueError("Replay mismatch")
    print(k, stats, flush=True)


async def teacher(engine, k, meta):
    save(k, await evaluate(engine, MODE), {})


def jobs():
    from campaign import Work

    for k in FILES:
        cmd = (".local/research-tools/bin/python", "-u")
        deps = [strong.DONE]
        if k != "teacher":
            cmd = ("flock", ".local/gpu.lock", *cmd, "memory_watch.py")
            deps.append(x.h.marker(k, MODE))
        yield Work(
            "logic-state-" + k, marker(k), (*cmd, "logic_state.py", k), tuple(deps)
        )


def report():
    from followups import row

    done = {k: checked(k) for k in FILES if marker(k).exists()}
    if not done:
        return []
    teacher = strong.metrics(
        g.panel("test"), [r["answer"] for r in strong.responses("test")]
    )
    costs = []
    outcomes = []
    for key, data in done.items():
        tok = data["tokens"]
        costs.append(
            row(
                FILES[key],
                data["rows"],
                data["valid"],
                data["tables"],
                data["counts"],
                data["sum_control"],
                data["reading"]["right"],
                f"{tok['direct']:,}",
                f"{tok['judge'] + tok['count'] + tok['choose']:,}",
            )
        )
        for stage in ("direct", "staged", "verified"):
            a = data[stage]
            compare = set(done["teacher"][stage]["both"]) if "teacher" in done else None
            wins = set(a["both"])
            outcomes.append(
                row(
                    FILES[key],
                    stage,
                    a["right"],
                    a["flip"],
                    a["stable"],
                    len(wins),
                    len(compare - wins)
                    if compare is not None and key != "teacher"
                    else "–",
                    len(set(teacher["both"]) - wins),
                )
            )
    return [
        "## Which step fails in a four-statement deduction?",
        "",
        "In this [staged test](ACTIVATIONS.md#which-step-prevents-a-complete-deduction-after-compression), each of four possible holders gets its own prompt asking which statements would be true. The model then counts its own rows and uses the totals to pick a holder. A malformed intermediate reply ends the attempt. Direct uses the original puzzle in one call. Each call allows 24 tokens.",
        "",
        "Rows and Tables require exact truth values. Valid counts tables with four readable rows. Totals counts four exact counts from the model's own rows. The next two columns isolate counting with the correct rows supplied and selecting a holder with correct counts supplied. Token totals include the runtime's stop accounting, exclude the controls and can be lower when a stage fails.",
        "",
        "| File | Rows /384 | Valid /96 | Tables /96 | Totals /96 | Given rows /96 | Given counts /96 | Direct tokens | Staged tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        "Staged scores the model's final answer. Verified also requires its entire table and counts to be right. Flip requires both replies when the answer changes, Stable when it stays fixed, and All requires all four replies. Missed compares complete groups with the teacher using the same protocol. Long missed uses the earlier 768-token teacher in one call as a separate reference. The 24 groups represent six clue structures.",
        "",
        "| File | Protocol | Right /96 | Flip /24 | Stable /24 | All /24 | Missed | Long missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *outcomes,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=FILES)
    k = parser.parse_args().key
    if k == "teacher":
        from tool_names import run_session

        run_session(
            k,
            {},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        save(k, *e.run_student(k, MODE, marker(k).parent, evaluate_panel=evaluate))
