"""Run the native training references through the identical short MCP task loop."""

import argparse
import time
from collections import Counter

import trade_actions as a
import writer_reference as v
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

f, g = a.f, a.g
ROLES = {"dense": "14B", "middle": "8B", "student": "3B"}
MODE = "direct"
BUDGET = 24


def marker(role):
    if role not in ROLES:
        raise ValueError("Unknown native reference")
    return a.t.ROOT / f"native-tools-{role}.json"


def config(role):
    marker(role)
    first = f.task.config("teacher", MODE)
    second = g.spec("teacher", MODE)
    if first["limit"] != BUDGET or second["budget"] != BUDGET:
        raise ValueError("Wrong short budget")
    return {
        "protocol": 1,
        "budget": BUDGET,
        "model": list(v.w.MODELS[role]),
        "templates": [first, second],
        "vocabulary": v.w.VOCAB,
        "batch": v.RESUME_BATCH,
    }


class Native:
    def __init__(self, model):
        self.reader = v.Native(model, MODE)
        self.tok = model.tok
        if (
            digest(sorted(self.tok.get_vocab().items())) != v.w.VOCAB
            or self.tok.pad_token_id != 11
        ):
            raise ValueError("Different vocabulary")

    def generate(self, requests, limit):
        if limit != BUDGET or not requests:
            raise ValueError("Unexpected task")
        encoded = v.live.pr.tokenize(self.tok, requests)[MODE]
        out = []
        for j in range(0, len(encoded), v.BATCH):
            batch = encoded[j : j + v.BATCH]
            for reply in self.reader.complete(batch, limit):
                text, n, done = self.reader.decode(reply, limit)
                out.append((text, n + int(done), done))
        if len(out) != len(requests):
            raise ValueError("Missing response")
        return out


def verify(doc, cfg):
    data = doc["data"]
    if (
        cfg != doc["config"]
        or digest(data) != doc["digest"]
        or set(data) != {"first", "independent"}
    ):
        raise ValueError("Changed reference experiment")
    results = {}
    for label, item in data.items():
        if not 0 < item["seconds"] < 1e5:
            raise ValueError("Missing runtime")
        rows = item["rows"]
        score, questions = (
            (f.task.score(rows, MODE, read(f.task.x.h.SNAPSHOT)), f.task.panel())
            if label == "first"
            else (g.score(rows, MODE), g.panel())
        )
        a.decisions(questions, rows)
        results[label] = score
    return results


def checked(role):
    return verify(read(marker(role)), config(role))


def run(role):
    from tool_names import run_session

    cfg = config(role)
    data = {}

    async def assess(engine, name, meta):
        if name != role or meta != cfg:
            raise ValueError("Wrong role")
        for label, benchmark in (("first", f.task), ("independent", g)):
            before = time.monotonic()
            rows = await benchmark.evaluate(engine, MODE)
            data[label] = {"rows": rows, "seconds": time.monotonic() - before}
            print(name, label, len(rows), flush=True)

    run_session(
        role,
        cfg,
        assess,
        command=["./torch-run", "native_actions.py", role, "--worker"],
    )
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(doc, config(role))
    write(marker(role), doc)
    checked(role)


def job(role):
    from campaign import Work

    return Work(
        f"native-actions-{role}",
        marker(role),
        (".local/research-tools/bin/python", "-u", "native_actions.py", role),
        (f.task.marker("teacher", MODE), g.marker("teacher", MODE)),
    )


def stats(label, score, rows, reference):
    first = label == "first"
    questions = f.task.panel() if first else g.panel()
    field = "tools" if first else "minimal"
    results = score[field]
    needed = reference[field]
    counts = Counter(r["actions"][0][0] for r in rows)
    data = a.decisions(questions, rows)
    return [
        data[0],
        counts["answer"],
        counts["web"],
        counts["facts"],
        counts["invalid"],
        counts["cutoff"],
        data[5],
        len(results),
        len(results & needed),
        len(needed - results),
        score["read"] if first else len(score["reading"]),
    ]


def report():
    table = []
    for role, name in ROLES.items():
        if not marker(role).exists():
            continue
        native = checked(role)
        for tag, bench in (("first", f), ("independent", g)):
            ref = bench.checked("teacher", MODE)[0]
            rows = read(marker(role))["data"][tag]["rows"]
            table.append(
                row(
                    tag.capitalize(),
                    name + " native",
                    *stats(tag, native[tag], rows, ref),
                )
            )
            key = a.z.keys(a.u.N, name)[0] if name in a.z.TEACHERS else a.u.BASE
            if bench.marker(key, MODE).exists():
                rows = read(bench.marker(key, MODE))["data"]["rows"]
                table.append(
                    row(
                        tag.capitalize(),
                        a.t.FILES[key],
                        *stats(tag, bench.checked(key, MODE)[0], rows, ref),
                    )
                )
    if not table:
        return []
    return [
        "### Can the training teachers issue valid actions at the short budget?",
        "",
        "Each [native model](ACTIVATIONS.md#can-the-training-teachers-issue-valid-actions-at-the-short-budget) and each gradient cut receives the same tools, template, parser and 24 tokens per turn. The native checkpoints use BF16 in Transformers. The smaller files use llama.cpp. The 3B native checkpoint is compared to its starting cut. The first five action columns count opening responses. Repeated counts successive requests for the identical web measurement on the first two turns. Kept and missed refer to complete minimal searches solved by the 120B reference under the same budget.",
        "",
        "| Catalog | File | Cases | Answer | Web | Facts | Invalid | Cutoff | Repeated | Search | Kept | Missed | Read |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    if args.worker:
        import torch

        from research_trial import serve_engine

        torch.set_num_threads(2)
        serve_engine(Native(v.w.Student(role=args.role, direct=True)))
    else:
        run(args.role)
