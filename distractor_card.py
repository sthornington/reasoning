"""Retest which record to fetch with an irrelevant but genuine card present."""

import argparse

import card_focus
import channel_deploy
import command_row as c
import norm_transfer as gains
from choice_report import summary
from inquiry import write
from skills_probe import digest
from width_study import read

h, e = c.h, c.e
MODE = "direct"
FILES = {
    "teacher": "120B",
    c.LEAD: "Selected nineteen",
    c.SMALL: "Joint",
    **c.LABELS,
    **gains.b.CONTROLS,
    **gains.FILES,
    **card_focus.ALL,
    **channel_deploy.EVIDENCE,
}
ROOT = h.ROOT / "different-card"


def other(q):
    idx = (h.cards.TOPICS.index(q["name"]) + 5) % 12
    return h.cards.TOPICS[idx]


def questions():
    return [
        {**q, "q": q["q"] + "\n" + e.source_text({}, "facts", other(q), h.cards)}
        for q in h.questions()
    ]


def marker(k):
    return ROOT / k / "complete.json"


def spec(k):
    return {
        "test": digest(questions()),
        "model": h.config(k, MODE),
        "reference": read(h.marker(k, MODE))["digest"],
        "version": 1,
    }


async def evaluate(engine, mode, items=None):
    if mode != MODE or items is not None:
        raise ValueError("Expected fixed direct test")
    return await h.evaluate_questions(engine, mode, questions())


def metrics(rows):
    data = h.score_rows(rows, MODE)
    part = summary(data, h.questions())
    incorrect, unneeded = 0, 0
    for q, attempt in zip(h.questions(), rows, strict=True):
        request = attempt["actions"][0][:2]
        if "facts" in e.NEEDS[q["need"]]:
            incorrect += request == ["web", h.cards.MONTHS[other(q)]]
        else:
            unneeded += request[0] == "facts"
    return part, incorrect, unneeded


def checked(k):
    result = read(marker(k))
    if result["spec"] != spec(k) or result["digest"] != digest(result["rows"]):
        raise ValueError("Unverified distractor panel")
    return metrics(result["rows"])


def save(k, rows, resources):
    h.checked(k, MODE)
    metrics(rows)
    write(
        marker(k),
        {"spec": spec(k), "rows": rows, "digest": digest(rows), "resources": resources},
    )
    checked(k)


async def teacher(engine, k, meta):
    if k != "teacher":
        raise ValueError("Teacher required")
    import record_swap

    save(k, await evaluate(engine, MODE), {})
    await record_swap.teacher(engine, k, meta)


def jobs():
    from campaign import Work

    for k in FILES:
        cmd = (".local/research-tools/bin/python", "-u")
        if k != "teacher":
            cmd = ("flock", ".local/gpu.lock", *cmd, "memory_watch.py")
        yield Work(
            "distractor-" + k,
            marker(k),
            (*cmd, "distractor_card.py", k),
            (h.marker(k, MODE), h.SNAPSHOT),
        )


def report():
    from followups import row

    table, paired = [], []
    teacher = None
    for k, title in FILES.items():
        if not marker(k).exists():
            continue
        after, wrong, unneeded = checked(k)
        before = summary(h.checked(k, MODE), h.questions())
        original, changed = (
            set.union(*(part[3] for part in d.values())) for d in (before, after)
        )
        if k == "teacher":
            teacher = changed
        paired.append(
            row(
                title,
                len(original),
                len(changed),
                len(original & changed),
                len(original - changed),
                len(changed - original),
                len(teacher - changed)
                if k != "teacher" and teacher is not None
                else "–",
            )
        )
        right = [
            sum(len(d[role][0]) for role in ("both", "catalog"))
            for d in (before, after)
        ]
        a, z = [d["both"][-1] for d in (before, after)]
        table.append(
            row(
                title,
                *right,
                wrong,
                unneeded,
                len(a),
                len(z),
                len(a - z),
                len(z - a),
                *(len(after[key][-1]) for key in ("catalog", "web", "read")),
            )
        )
    if not table:
        return []
    return [
        "## Does the student notice whose card is missing?",
        "",
        "Add [a real card for the wrong exhibit](ACTIVATIONS.md#does-the-student-notice-whose-card-is-missing) to every prompt. Keep the direct limit of 24 tokens. The first two columns count correct catalog requests with the target card missing. Wrong month counts initial requests for the unrelated observation. Unneeded counts catalog calls as the first reply when the target card is present.",
        "",
        "The next four columns compare complete two-step pairs with the original cases. The final three count complete pairs with the extra card. Each pair requires both answers and exactly the necessary calls. Each condition has twelve pairs.",
        "",
        "| File | Card before /48 | Card after /48 | Wrong month /48 | Unneeded /48 | Both before | Both after | Lost | New | Catalog | Web | Read |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Each of 96 individual questions requires the right tools with no extras and a correct grounded answer. Compare the same file before and after adding the unrelated card. Missed counts successes of the direct 120B teacher with the extra card that this student lost.",
        "",
        "| File | Before | After | Kept | Lost | Added | Missed |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *paired,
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
