"""Measure the effect of changing retrieval while holding the portable reader fixed."""

import json

from mac_core import server
from pilot import Attempt
from research_audit import LAB, Search, make_tasks, read_results
from retrieval_probe import replay


def answer_replay():
    tasks, docs = make_tasks()
    search = Search(docs)
    index = {t.uid: t for t in tasks if t.evidence}
    root = LAB / "mac"
    meta = json.loads((root / "model-info.json").read_text())
    arms = {}
    with (
        (root / "replay.log").open("w") as log,
        server(
            root / meta["gguf"],
            ".local/llama.cpp/build/bin/llama-server",
            slots=12,
            context_per_slot=4096,
            log=log,
        ) as engine,
    ):
        for label in ("original", "refined", "teacher"):
            author = "teacher" if label == "teacher" else "mac"
            source = {
                r["uid"]: r
                for r in read_results(author, tasks, docs)
                if r["condition"] == "staged"
            }
            arms[label] = []
            pending = []
            for uid, task in index.items():
                row = source[uid]
                if len(row["queries"]) != 2:
                    assert not row["correct"]
                    arms[label].append(row)
                    continue
                _, revised = replay(row, task, search)
                ids = revised if label == "refined" else row["retrieved_ids"]
                # The final staged prompt omits the search history once two
                # queries are complete. Never send teacher queries or answers.
                a = Attempt(task, "staged", [docs[i] for i in ids], ids, ["", ""])
                assert "Searches already made:" not in a.prompt()[1]
                pending.append(a)
            for j in range(0, len(pending), 12):
                batch = pending[j : j + 12]
                outputs = engine.generate([a.prompt() for a in batch], 48)
                for attempt, output in zip(batch, outputs, strict=True):
                    arms[label].append(attempt.step(output, search))
            print(label, len(arms[label]), flush=True)
    (root / "replay.json").write_text(
        json.dumps({"sha256": meta["sha256"], "arms": arms})
    )


if __name__ == "__main__":
    answer_replay()
