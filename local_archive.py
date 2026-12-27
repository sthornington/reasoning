"""Shared SQLite search and two-step question answering for native and GGUF models."""

import re
import sqlite3

SYSTEM = "Solve the problem. Return only the requested answer, without any explanation. If a required fact is absent, return UNKNOWN."
LOOKUP = "Consult the local directory. Give only the exact search key needed for the next record. A key is a single name. Do not explain."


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


def ask(
    engine,
    question,
    records=None,
    clue="Which name should be used to look up the next record?",
):
    context = []
    query = ""
    if records is not None:
        index = Search(records)
        ids = index.query(question, 1)
        if not ids:
            return "UNKNOWN", query, context
        context.append(records[ids[0]])
        query, _, done = engine.generate(
            [(LOOKUP, f"Question: {question}\nFirst result: {context[0]}\n{clue}")], 16
        )[0]
        if done and 1 <= len(query.split()) <= 6:
            context.extend(records[i] for i in index.query(query, 2) if i not in ids)
        else:
            query = ""
    prompt = (" ".join(context) + "\n" if context else "") + question
    answer, _, done = engine.generate([(SYSTEM, prompt)], 64)[0]
    return answer if done else "[generation limit reached]", query, context
