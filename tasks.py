"""Frozen development tasks and a local, offline retrieval tool."""

import hashlib
import json
import random
import re
import sqlite3
import string
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/bdsaglam/musique/resolve/"
    "22873a405dd809893b22ada0b499299fb612d2df/musique_ans_v1.0_dev.jsonl"
)
DIGEST = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
DATA = Path(".local/musique.jsonl")


def dataset():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        part = DATA.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", URL, "-o", str(part)], check=True
        )
        part.replace(DATA)
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected MuSiQue file digest")
    return [json.loads(line) for line in DATA.read_text().splitlines()]


def normalize(value):
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


@dataclass(frozen=True)
class Task:
    uid: str
    domain: str
    question: str
    answers: tuple
    evidence: tuple
    changed: tuple = ()
    changed_answer: str = ""


def make_tasks():
    rows = dataset()
    docs = set()
    for row in rows:
        for p in row["paragraphs"]:
            docs.add(f"{p['title']} — {p['paragraph_text']}")
    real = []
    rng = random.Random(913)
    rng.shuffle(rows)
    for row in rows:
        if not row["id"].startswith("2hop__"):
            continue
        support = [
            f"{p['title']} — {p['paragraph_text']}"
            for p in row["paragraphs"]
            if p["is_supporting"]
        ]
        if len(support) != 2:
            continue
        real.append(
            Task(
                row["id"],
                "real",
                row["question"],
                tuple([row["answer"]] + row["answer_aliases"]),
                tuple(support),
            )
        )
        if len(real) == 50:
            break
    tasks = []
    rng = random.Random(119)
    names = [
        "".join(
            rng.choice("bcdfghklmnprstvz") + rng.choice("aeiou") for _ in range(3)
        ).title()
        for _ in range(300)
    ]
    assert len(set(names)) == len(names)
    for i, question in enumerate(real):
        title, alias, author, other, first, second = names[6 * i : 6 * i + 6]
        year = rng.randint(1860, 1960)
        birth, release = rng.randint(1, 12), rng.randint(1, 12)
        pub = year + rng.randint(21, 64)
        age = pub - year - int(release < birth)
        record = f"Author registry — {first} {author} used the pen name {alias}. Birth date {year}-{birth:02d}-08."

        def catalog(y, title=title, alias=alias, release=release, pub=pub):
            return (
                f"Book catalog — The {title} Letters by {alias} was first published "
                f"on {y}-{release:02d}-17. A second edition appeared in {pub + 12}."
            )

        docs.update(
            [
                record,
                catalog(pub),
                f"Review — {second} {other} reviewed The {title} Letters in {pub + 2}.",
            ]
        )
        fiction = Task(
            f"fiction-{i:02}",
            "fiction",
            f"In this fictional archive, how old in completed years was the author of The {title} Letters "
            "when the book first appeared? Give the integer only.",
            (str(age),),
            (catalog(pub), record),
            (catalog(pub + 5), record),
            str(age + 5),
        )
        y = rng.randint(1800, 1950)
        gap = rng.randint(18, 80)
        m, n = rng.randint(1, 12), rng.randint(1, 12)
        control = Task(
            f"control-{i:02}",
            "control",
            f"A person born on {y}-{m:02d}-07 attended a meeting on {y + gap}-{n:02d}-12. "
            "How old were they in completed years? Give the integer only.",
            (str(gap - int(n < m)),),
            (),
        )
        tasks.extend((question, fiction, control))
    corpus = sorted(docs)
    rng.shuffle(corpus)
    return tasks, corpus


class Search:
    def __init__(self, docs):
        self.docs = docs
        self.ids = {doc: i for i, doc in enumerate(docs)}
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE docs USING fts5(body)")
        self.db.executemany(
            "INSERT INTO docs(rowid, body) VALUES (?, ?)", enumerate(docs)
        )

    def query(self, query, limit=2):
        stop = {
            "a",
            "an",
            "to",
            "in",
            "or",
            "and",
            "the",
            "when",
            "what",
            "is",
            "was",
            "be",
            "at",
            "it",
            "are",
            "did",
            "for",
            "who",
            "of",
            "with",
            "this",
            "from",
            "how",
            "which",
            "by",
            "on",
            "where",
            "as",
            "that",
            "were",
            "does",
            "do",
            "search",
            "find",
            "name",
        }
        terms = [
            w
            for w in dict.fromkeys(re.findall(r"[^\W_]+", query.casefold()))
            if w not in stop
        ][:20]
        if not terms:
            return []
        pattern = " OR ".join(f'"{w}"' for w in terms)
        return [
            row[0]
            for row in self.db.execute(
                "SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY bm25(docs), rowid LIMIT ?",
                (pattern, limit),
            )
        ]


if __name__ == "__main__":
    tasks, docs = make_tasks()
    s = Search(docs)
    print(len(tasks), "tasks,", len(docs), "passages")
    for domain in ["real", "fiction"]:
        cases = [t for t in tasks if t.domain == domain]
        for k in (2, 4):
            hits = [
                len(set(s.query(t.question, k)) & {s.ids[d] for d in t.evidence})
                for t in cases
            ]
            print(
                domain,
                "top",
                k,
                "at least one",
                sum(h > 0 for h in hits),
                "both",
                hits.count(2),
            )
