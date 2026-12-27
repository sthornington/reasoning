"""Check reading and independent retrieval on the original pilot archive with the actual GGUF."""

import argparse
import json
import time
from pathlib import Path

from download import MODELS
from mac_core import server
from pilot import Attempt, group_key, load
from skills_probe import LAB, digest
from tasks import Search, make_tasks

MODES = ("supplied", "search", "staged")
LABELS = {"teacher": "120B teacher", "mac_base": "Starting GGUF", "mac": "Trained GGUF"}


def gather(label):
    tasks, docs = make_tasks()
    search = Search(docs)
    attempts = [
        Attempt(t, k, list(t.evidence) if k == "supplied" else [])
        for k in MODES
        for t in tasks
        if t.evidence
    ]
    attempts.sort(key=group_key)
    root = LAB / label
    out = root / "independent.json"
    meta = json.loads((root / "model-info.json").read_text())
    rows = []
    start = time.monotonic()
    with (
        (root / "retrieval.log").open("w") as log,
        server(
            root / meta["gguf"],
            ".local/llama.cpp/build/bin/llama-server",
            slots=12,
            context_per_slot=4096,
            log=log,
        ) as engine,
    ):
        while attempts:
            batch, attempts = attempts[:12], attempts[12:]
            outputs = engine.generate([a.prompt() for a in batch], 48)
            for a, output in zip(batch, outputs, strict=True):
                row = a.step(output, search)
                if row is None:
                    attempts.append(a)
                else:
                    rows.append(row)
            print(
                label,
                len(rows),
                len(attempts),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    out.write_text(
        json.dumps(
            {"sha256": meta["sha256"], "digest": digest((tasks, docs)), "rows": rows}
        )
    )


def read_results(label, tasks, docs):
    if label == "teacher":
        base = Path(".local/results")
        direct = load(base / "teacher-direct-48.jsonl")
        staged = load(base / "teacher-direct-48-staged.jsonl")
        rows = [r for r in direct + staged if r["condition"] in MODES]
        assert all(
            r["revision"] == MODELS["teacher"][1]
            and r["mode"] == "direct"
            and r["budget"] == 48
            for r in rows
        )
    else:
        results = json.loads((LAB / label / "independent.json").read_text())
        assert results["digest"] == digest((tasks, docs))
        assert (
            results["sha256"]
            == json.loads((LAB / label / "model-info.json").read_text())["sha256"]
        )
        rows = results["rows"]
    gold = {t.uid: t for t in tasks if t.evidence}
    assert len(rows) == len(MODES) * len(gold) == 300
    assert {(r["uid"], r["condition"]) for r in rows} == {
        (k, c) for k in gold for c in MODES
    }
    for row in rows:
        task = gold[row["uid"]]
        assert row["domain"] == task.domain
        if row["condition"] != "supplied":
            assert (
                len(
                    set(task.evidence).intersection(
                        docs[i] for i in row["retrieved_ids"]
                    )
                )
                == row["support_count"]
            )
    return rows


def replay_table(tasks, docs, runs):
    from retrieval_probe import replay, summarize

    search = Search(docs)
    by_id = {t.uid: t for t in tasks if t.evidence}
    staged = {
        label: {r["uid"]: r for r in rows if r["condition"] == "staged"}
        for label, rows in runs.items()
    }
    lines = [
        "## Which part of the search failed?",
        "",
        "For a fictional book, the first lookup should yield a catalog entry containing a pen name. The second lookup needs to find the registry entry for that name. The table counts when the first search found the catalog and when the second query mentioned the correct alias. A copied miss is a query pair that included the alias in the second query but still missed a supporting record. Each row covers 50 books.",
        "",
        "| Model | Catalog first | Alias in query | Copied miss | Both originally | Both after cleanup |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, stage in staged.items():
        stats = summarize(list(stage.values()), by_id, search)["fiction"]
        cells = (
            stats[k]
            for k in (
                "catalog_first",
                "alias_copied",
                "copied_miss",
                "original",
                "revised",
            )
        )
        lines.append(f"| {LABELS[label]} | " + " | ".join(map(str, cells)) + " |")
    lines += [
        "",
        "Cleanup is a fixed rule from the earlier pilot. When the second query has exactly one new alphabetic word copied from a first-round passage, search for just that word. Otherwise keep the query. The rule never sees the answer key. On the real questions, the copied word may be a poor search term.",
        "",
    ]
    path = LAB / "mac" / "replay.json"
    if not path.is_file():
        return lines
    result = json.loads(path.read_text())
    assert (
        result["sha256"]
        == json.loads((LAB / "mac" / "model-info.json").read_text())["sha256"]
    )
    lines += [
        "## Does fixing retrieval fix the answer?",
        "",
        "The same trained GGUF read the records again in a fixed task order. We compared its own original selections, its selections after cleanup, and the records selected by the 120B teacher. The final prompt contains records and the question, without either model’s search strings or the teacher’s answer. This last condition measures the effect of giving the student a better selection of records. It requires the teacher’s saved actions and is excluded from local capability scores. Incomplete searches count as failures.",
        "",
        "| Questions | Record selection | Both found | Correct | Both and correct | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for domain, name in [("real", "MuSiQue"), ("fiction", "Fictional books")]:
        baseline = {}
        for key, label in [
            ("original", "Student"),
            ("refined", "Student plus cleanup"),
            ("teacher", "Teacher"),
        ]:
            rows = result["arms"][key]
            assert len(rows) == len(by_id) and {r["uid"] for r in rows} == set(by_id)
            supported = {}
            both = correct = 0
            for row in rows:
                uid = row["uid"]
                task = by_id[uid]
                if task.domain != domain:
                    continue
                origin = staged["teacher" if key == "teacher" else "mac"][uid]
                expected = (
                    replay(origin, task, search)[1]
                    if key == "refined"
                    else origin["retrieved_ids"]
                )
                assert row["retrieved_ids"] == expected
                found = set(task.evidence).issubset(docs[i] for i in expected)
                both += found
                correct += row["correct"]
                supported[uid] = found and row["correct"]
            if key == "original":
                baseline = supported
            gains = sum(not baseline[k] and v for k, v in supported.items())
            losses = sum(baseline[k] and not v for k, v in supported.items())
            lines.append(
                f"| {name} | {label} | {both} | {correct} | {sum(supported.values())} | {gains} | {losses} |"
            )
    lines += [
        "",
        "Gains and losses compare supported answers against the student’s original selections in this replay. The original replay uses new batches so it can differ from the full search run above. This pilot is useful for diagnosing a failure. Confirm the rule on a new collection before adopting it as the default.",
        "",
    ]
    return lines


def report():
    tasks, docs = make_tasks()
    runs = {name: read_results(name, tasks, docs) for name in LABELS}
    lines = [
        "# Can the local model find its own evidence?",
        "",
        "The trained student answered 45 of 50 fictional book questions with both records supplied. It produced just 8 supported answers when asked to find the records itself. The starting model produced 16, so the arithmetic training coincided with worse search performance. A simple change to the second query recovered many of these cases. On real questions it helped little.",
        "",
        "The earlier gallery test supplies a first record and a specific clue. Here the model starts with the question alone in both search conditions. We used the same archive of 21,250 passages and the same original pilot questions for the 120B teacher, the starting student GGUF and the 120B-trained GGUF. Each model has a 48-token limit per call. The first two tables use each model’s own searches.",
        "",
        "Each section has 50 questions. The reading control supplies both reference passages. Optional search lets the model decide when to issue a SEARCH command. The two-query condition instructs it to generate two keyword queries followed by a final answer. In each search condition the model must choose its own keywords. SQLite BM25 returns at most two records per query.",
        "",
    ]
    for domain, title in [
        ("real", "Two-hop MuSiQue questions"),
        ("fiction", "Fictional books and authors"),
    ]:
        lines += [
            f"## {title}",
            "",
            "| Model | Read correctly | Used optional search | Optional supported | Two queries completed | Found both | Answer correct | Both and correct |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, rows in runs.items():
            supplied, optional, staged = (
                [r for r in rows if r["domain"] == domain and r["condition"] == k]
                for k in MODES
            )
            values = [
                sum(r["correct"] for r in supplied),
                sum(bool(r["queries"]) for r in optional),
                sum(r["support_count"] == 2 and r["correct"] for r in optional),
                sum(len(r["queries"]) == 2 for r in staged),
                sum(r["support_count"] == 2 for r in staged),
                sum(r["correct"] for r in staged),
                sum(r["correct"] and r["support_count"] == 2 for r in staged),
            ]
            lines.append(f"| {LABELS[label]} | " + " | ".join(map(str, values)) + " |")
        lines.append("")
    lines += [
        "The last four columns describe the two-query condition. A supported answer needs both designated passages and an exact normalized answer. This can miss alternative valid evidence. It does not prove that the model used the passages. A staged query can retrieve both documents while the final computation still fails. Neither the trained student nor the teacher issued a valid optional search command on any of the 100 questions. The command format and short generation budget may contribute. This protocol cannot establish whether either model would use a different tool interface effectively.",
        "",
        *replay_table(tasks, docs, runs),
        "These questions were previously used in the [pilot](RESULTS.md). This is a regression check on an existing benchmark. The teacher scores are reused from that run. The small models were evaluated in llama.cpp with matched instructions, search budgets and scoring for each condition. The earlier 3B training included related synthetic search tasks. Neither this benchmark nor the arithmetic suite measures whether a model can weigh conflicting research and defend a decision. See the [research objective](MISSION.md).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["mac", "mac_base", "report"])
    a = p.parse_args()
    if a.mode == "report":
        Path("reports/research-audit.md").write_text(report())
    else:
        gather(a.mode)
