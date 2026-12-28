"""Identify the first broken action and replay each decision given correct earlier calls."""

from collections import Counter

import lookup_trial as t
import projection_fold as p
from inquiry import write
from skills_probe import digest
from width_study import read

e = t.e
ROOT = p.ROOT / "actions"
MODE = "direct"
FILES = {
    p.SOURCE: "2.08B before",
    "fold-protect": "1.71B protected",
    "fold-random": "Matched replacement",
    "fold-fit-protect": "Protected, refit",
    "fold-fit-random": "Matched, refit",
}
CATS = ("exact", "web", "answer", "off", "missing", "extra", "verb", "cutoff")


def parent(key):
    return t.marker(key, MODE) if key == p.SOURCE else p.marker(key)


def marker(key):
    if key not in FILES:
        raise ValueError("Unknown model")
    return ROOT / key / "states.json"


def history(q):
    return [(step, e.keys(q)[step]) for step in e.NEEDS[q["need"]]]


def stages():
    catalog = read(t.h.SNAPSHOT)
    original = t.panel()
    return [
        [
            (q, t.render(q, history(q)[:j], catalog))
            for q in original
            if len(history(q)) >= j
        ]
        for j in range(3)
    ]


def spec(key):
    return {
        "version": 1,
        "reference": read(parent(key))["digest"],
        "inputs": t.spec(key, MODE),
        "prompts": digest(stages()),
    }


def category(q, text, done):
    if not done:
        return "cutoff"
    words = text.strip().split()
    if not words or words[0] not in ("FACT", "WEB", "YES", "NO"):
        return "verb"
    if words[0] == "WEB":
        return "web"
    if words[0] != "FACT":
        return "answer"
    if len(words) < 2:
        return "missing"
    if len(words) > 2:
        return "extra"
    return "exact" if words[1] == q["name"] else "off"


async def evaluate(engine, mode, items=None):
    if mode != MODE or items is not None:
        raise ValueError("Wrong mode")
    return [
        engine.generate([prompt for _, prompt in block], e.pr.MODES[mode])
        for block in stages()
    ]


def score(raw, reference):
    catalog = read(t.h.SNAPSHOT)
    calls = Counter()
    stats = Counter()
    steps = {}
    rows = {r["uid"]: r["actions"] for r in reference}
    if len(rows) != 96:
        raise ValueError("Incomplete original run")
    t.score(reference, catalog, MODE)
    for j, (batch, responses) in enumerate(zip(stages(), raw, strict=True)):
        for (q, _), (text, n, done) in zip(batch, responses, strict=True):
            if (
                not isinstance(text, str)
                or type(n) != int
                or type(done) != bool
                or not 0 <= n <= e.pr.MODES[MODE]
            ):
                raise ValueError("Invalid generation")
            uid = q["uid"]
            need = history(q)
            kind, key = e.parse(text, done, t.book)
            if j == 0:
                stats["changed"] += int([kind, key, n] != rows[uid][0])
            if not j and need:
                cat = category(q, text, done)
                calls[cat] += 1
                if (cat == "exact") != ((kind, key) == need[0]):
                    raise ValueError("Parse mismatch")
            if j < len(need):
                right = (kind, key) == need[j]
                if j == 1:
                    stats["month"] += int(right)
                    stats["early"] += int(kind == "answer")
            else:
                turns = [[a, b, 1] for a, b in need] + [[kind, key, n]]
                right = (
                    kind == "answer"
                    and e.score(q, turns, catalog, e.pr.MODES[MODE], t.book)["minimal"]
                )
                if not need:
                    stats["read"] += int(right)
                else:
                    stats["final"] += int(right)
                    if kind == "answer":
                        verdict, card, value = key.split()
                        stats["cite"] += int(
                            card == q["card"]
                            and float(value) == catalog[q["month"]]["magnitude"]
                        )
                        stats["verdict"] += int(verdict == e.target(q, catalog))
            steps.setdefault(uid, []).append(right)
    if sum(calls.values()) != 72 or set(calls) - set(CATS) or len(steps) != 96:
        raise ValueError("Unbalanced response test")
    stats["all"] = sum(all(v) for v in steps.values() if len(v) > 1)
    stats["after"] = sum(all(v[1:]) for v in steps.values() if len(v) > 1)
    stats["with_card"] = sum(v[1] for v in steps.values() if len(v) == 2)
    return dict(calls), dict(stats)


def response_digest(raw):
    # The generator returns tuples. JSON rehydrates each as a list.
    return digest([[tuple(x) for x in batch] for batch in raw])


def checked(key):
    rec = read(marker(key))
    if rec["spec"] != spec(key) or rec["digest"] != response_digest(rec["raw"]):
        raise ValueError("Altered record of actions")
    reference = read(parent(key))
    if key == p.SOURCE:
        t.checked(key, MODE)
        rows = reference["rows"]
    else:
        p.replay(key)
        rows = reference["data"]["tools"]
    return score(rec["raw"], rows)


def jobs():
    from campaign import Work

    for key in FILES:
        yield Work(
            "action-replay-" + key,
            marker(key),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "action_replay.py",
                key,
            ),
            (parent(key),),
        )


def report():
    from followups import row

    first, rest = [], []
    for key, name in FILES.items():
        if not marker(key).exists():
            continue
        a, z = checked(key)
        first.append(row(name, *(a.get(k, 0) for k in CATS), z["changed"]))
        rest.append(
            row(
                name,
                *(
                    z.get(k, 0)
                    for k in (
                        "month",
                        "early",
                        "with_card",
                        "cite",
                        "verdict",
                        "final",
                        "after",
                        "all",
                        "read",
                    )
                ),
            )
        )
    if not first:
        return []
    return [
        "## Which action fails after the larger cut?",
        "",
        "Replay the [same 96 opening questions](ACTIVATIONS.md#where-does-the-first-action-break) with the same 24-token limit. The 72 tool trials require a catalog request first. Wrong name, Missing and Extra describe the argument after the right verb. Other verb includes an empty reply. Changed counts differences in the recorded parsed first action or length across all 96 openings, including reading controls.",
        "",
        "| Model | Correct | Web | Answer | Wrong name | Missing | Extra | Other verb | Timeout | Changed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *first,
        "",
        "Supply correct earlier calls and observations independently before each later response. On 48 trials requiring a second request count the exact month and premature answers. On 24 where the measurement is already visible require the complete answer after one call. With all evidence, test citations, verdict and the whole answer separately. After first requires every later step and All steps includes the first. These are separate teacher-forced prompts. Only the original interactive trials count as autonomous decisions.",
        "",
        "| Model | Month /48 | Early /48 | One call /24 | Cites /72 | Verdict /72 | Final /72 | After first /72 | All steps /72 | Read /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rest,
        "",
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=FILES)
    key = parser.parse_args().key
    cfg = spec(key)
    raw, resources = e.run_student(
        key, MODE, marker(key).parent, evaluate_panel=evaluate
    )
    write(
        marker(key),
        {
            "spec": cfg,
            "raw": raw,
            "digest": response_digest(raw),
            "resources": resources,
        },
    )
    print(checked(key))
