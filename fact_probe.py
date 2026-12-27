"""Measure unaided recall, recognition, model-selected retrieval and use of changed records."""

import json
import random
import time

from core_eval import MEMORY, recall_questions
from inquiry import write
from local_archive import Search
from skills_probe import digest
from tasks import normalize

QUERY = "Write a few precise search keywords that will locate the record needed for the question. Output only the keywords."
READ = "Answer using only the reference records. Give just the short answer or UNKNOWN if unsupported."
CHANGE = "This is a fictional exercise. Treat the revised entry as authoritative in this scenario. Give just its short answer."
CHOICE = "Choose the best answer from the four options. Give only the letter."


def cards():
    rows = recall_questions()
    rng = random.Random(74523)
    cards = []
    for i, (q, a) in enumerate(rows):
        same = [
            v
            for u, v in rows
            if u.split()[0].lower() == q.split()[0].lower()
            and normalize(v) != normalize(a)
        ]
        pool = (
            same
            if len({normalize(v) for v in same}) >= 3
            else [v for _, v in rows if normalize(v) != normalize(a)]
        )
        options = {normalize(a): a}
        while len(options) < 4:
            candidate = rng.choice(pool)
            options[normalize(candidate)] = candidate
        opts = list(options.values())
        other = opts[1]
        rng.shuffle(opts)
        cards.append(
            {"id": i, "q": q, "a": a, "other": other, "opts": opts, "doc": f"{q} — {a}"}
        )
    return cards


def measure_memory(engine, path):
    bank = cards()
    key = digest(bank)
    if path.exists():
        assert json.loads(path.read_text())["digest"] == key
        return
    db = Search([c["doc"] for c in bank])
    data = [{"id": c["id"]} for c in bank]
    start = time.monotonic()

    def score(mode, items):
        for i in range(0, len(items), 48):
            chunk = items[i : i + 48]
            outputs = engine.generate([(s, q) for s, q, _ in chunk], 24)
            for r, (_, _, gold), (text, _, done) in zip(
                data[i : i + len(chunk)], chunk, outputs, strict=True
            ):
                if mode == "query":
                    ids = db.query(text, 2) if done else []
                    r["ids"] = ids
                    r[mode] = r["id"] in ids
                else:
                    r[mode] = (
                        bool(
                            done
                            and normalize(text) == normalize(gold)
                            and normalize(gold)
                        )
                        if mode != "choice"
                        else done and text.strip().upper() == gold
                    )
        print(
            path.name,
            mode,
            sum(r[mode] for r in data),
            len(data),
            round(time.monotonic() - start, 1),
            flush=True,
        )

    score("closed", [(MEMORY, c["q"], c["a"]) for c in bank])
    score(
        "alternate",
        [
            (
                "Answer this question from memory. Return just the answer.",
                f"Question {c['q']}",
                c["a"],
            )
            for c in bank
        ],
    )
    score(
        "choice",
        [
            (
                CHOICE,
                c["q"]
                + "\n"
                + "\n".join(
                    f"{k}. {v}" for k, v in zip("ABCD", c["opts"], strict=True)
                ),
                "ABCD"[c["opts"].index(c["a"])],
            )
            for c in bank
        ],
    )
    score("query", [(QUERY, c["q"], "") for c in bank])
    score(
        "read",
        [
            (READ, "\n".join([db.docs[i] for i in r["ids"]] + [c["q"]]), c["a"])
            for r, c in zip(data, bank, strict=True)
        ],
    )
    score(
        "changed",
        [
            (CHANGE, f"Revised entry — {c['q']} {c['other']}\n{c['q']}", c["other"])
            for c in bank
        ],
    )
    write(path, {"digest": key, "rows": data})
