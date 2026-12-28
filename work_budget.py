"""Cross the generator and reader of the same fixed-length work at two widths."""

import argparse
from contextlib import contextmanager

import work_relearn as local
import work_repeat as r
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

z, live = r.z, r.live
END, LIMIT = live.reserve.END, live.reserve.LIMIT
FILES = {
    "intact": (r.o.PARENTS["intact"], r.o.TARGETS["intact"]),
    "cut": (local.PARENT, local.FULL),
}
LENGTHS = (96, 320)
ROOT = r.ROOT / "matched"
NAMES = ("Parent", "Repair")
SEED = 1917
BLOCK = [2, 35]


def marker(kind):
    if kind not in FILES:
        raise ValueError("Unknown base")
    return ROOT / (kind + ".json")


def config(kind):
    models = [r.spec(k) for k in FILES[kind]]
    if (
        models[0]["model"] != models[1]["model"]
        or models[0]["adapter"] == models[1]["adapter"]
    ):
        raise ValueError("Expected two adapters for the same model")
    return {
        "models": models,
        "lengths": list(LENGTHS),
        "seed": SEED,
        "block": BLOCK,
        "end": END,
        "limit": LIMIT,
        "version": 1,
    }


def questions():
    lookup = r.cached()
    prompts = [lookup[live.DIRECT, q.prompt] for q in r.panel()[0]]
    if any(
        p[-1:] != [34] or len(p) + max(LENGTHS) + len(END) + LIMIT > live.pr.CONTEXT
        for p in prompts
    ):
        raise ValueError("Wrong work prompt or insufficient context")
    return prompts


def batches(prompts):
    for start in range(0, len(prompts), live.BATCH):
        yield prompts[start : start + live.BATCH]


def generate(client, prompts):
    """Generate once per writer. Keep work in RAM and slice exactly the same run."""
    work = []
    for group in batches(prompts):
        replies = client.request(
            "/completion",
            {
                "prompt": group,
                "temperature": 0,
                "n_predict": max(LENGTHS),
                "seed": SEED,
                "return_tokens": True,
                "cache_prompt": True,
                "logit_bias": [[token, False] for token in BLOCK],
            },
            timeout=360,
        )
        results = replies if isinstance(replies, list) else [replies]
        for i, reply in zip(range(len(group)), results, strict=True):
            ids = reply["tokens"]
            if (
                reply["index"] != i
                or reply["truncated"]
                or reply["stop_type"] != "limit"
                or len(ids) != max(LENGTHS)
                or reply["tokens_predicted"] != len(ids)
                or not all(type(t) is int and t >= 0 and t not in BLOCK for t in ids)
            ):
                raise ValueError("Unequal work or reordered generation")
            work.append(ids)
    return work


def replay(prompts, work, n):
    if n == 0 and work is None:
        return [p + END for p in prompts]
    if n not in LENGTHS or work is None or any(len(v) != max(LENGTHS) for v in work):
        raise ValueError("Unregistered work length")
    return [p + v[:n] + END for p, v in zip(prompts, work, strict=True)]


def repetitive(ids):
    """At least half the four-token windows have already occurred in the prefix."""
    return 2 * len({tuple(ids[i : i + 4]) for i in range(len(ids) - 3)}) <= len(ids) - 3


def answer(reader, prompts, cases):
    outputs = []
    for group in batches(prompts):
        for res in reader.complete(group, LIMIT):
            answer, _, done = reader.decode(res, LIMIT)
            outputs.append((answer if done else "", done, len(res["tokens"])))
    return [
        {
            "uid": q.uid,
            "domain": q.domain,
            "done": done,
            "length": length,
            "pred": text,
            "correct": done and text.casefold() == q.answer.casefold(),
        }
        for q, (text, done, length) in zip(cases, outputs, strict=True)
    ]


@contextmanager
def engine(plan, stage):
    key = plan["role"]
    model, adapter = z.adapter_base(key), z.adapter_info(key)[0]

    def verify():
        if (
            live.checksum(model) != plan["model"]
            or live.checksum(adapter) != plan["adapter"]
        ):
            raise ValueError("Changed reader or writer")

    verify()
    with (
        (ROOT / f"{key}-{stage}.log").open("w") as log,
        live.server(
            model,
            str(live.BINS / "llama-server"),
            slots=live.BATCH,
            log=log,
            context_per_slot=live.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        live.pr.check_template(client)
        live.verify_adapter(client, adapter)
        yield client
        live.verify_adapter(client, adapter)
    verify()


def experiment(cfg, prompts, cases):
    work = []
    for model in cfg["models"]:
        with engine(model, "write") as client:
            work.append(generate(client, prompts))
        print(model["role"], "generated", len(work[-1]), flush=True)
    cells = []
    for reader, model in enumerate(cfg["models"]):
        with engine(model, "read") as client:
            direct = live.pr.Portable(client, live.BATCH, "direct")
            for writer, n in conditions():
                v = work[writer] if n else None
                inputs = replay(prompts, v, n)
                rows = answer(direct, inputs, cases)
                cells.append(
                    {
                        "reader": reader,
                        "writer": writer,
                        "n": n,
                        "inputs": digest(inputs),
                        "rows": rows,
                        "loops": sum(repetitive(ids[:n]) for ids in v) if n else 0,
                    }
                )
                print(model["role"], writer, n, len(rows), flush=True)
    return cells


def conditions():
    return [(None, 0), *((writer, n) for n in LENGTHS for writer in range(2))]


def validate(cells, prompts, cases):
    stats = {}
    for cell, key in zip(
        cells, [(w, i, n) for i in range(2) for w, n in conditions()], strict=True
    ):
        w, i, n = key
        rows = cell["rows"]
        if (
            (cell["writer"], cell["reader"], cell["n"]) != key
            or len(cell["inputs"]) != 64
            or not 0 <= cell["loops"] <= len(cases)
            or (
                not n
                and (
                    cell["inputs"] != digest(replay(prompts, None, 0)) or cell["loops"]
                )
            )
            or any(
                q.uid != rep["uid"]
                or type(rep["done"]) is not bool
                or not 1 <= rep["length"] <= LIMIT
                or (not rep["done"] and rep["pred"])
                for q, rep in zip(cases, rows, strict=True)
            )
        ):
            raise ValueError("Invalid crossing")
        if i and any(cell[k] != stats[w, 0, n][k] for k in ("inputs", "loops")):
            raise ValueError("Readers saw different work")
        hits = live.scores({"digest": digest(cases), "rows": rows}, cases)
        pairs, _ = live.paired_questions(cases, hits)
        stats[key] = {
            "inputs": cell["inputs"],
            "loops": cell["loops"],
            "answers": sum(hits.values()),
            "pairs": {k for k, v in pairs.items() if v},
        }
    return stats


def run(kind):
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(kind)
    prompts, cases = questions(), r.panel()[0]
    cells = experiment(cfg, prompts, cases)
    validate(cells, prompts, cases)
    if cfg != config(kind):
        raise ValueError("Changed files")
    write(marker(kind), {"config": cfg, "data": cells, "digest": digest(cells)})


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed inputs or results")
    return validate(doc["data"], questions(), r.panel()[0])


def jobs():
    from campaign import Work

    for kind, arms in FILES.items():
        yield Work(
            "work-budget-" + kind,
            marker(kind),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "work_budget.py",
                kind,
            ),
            (r.INPUTS, *(z.marker(k) for k in arms)),
        )


def report():
    runs = {kind: checked(kind) for kind in FILES if marker(kind).exists()}
    if not runs:
        return []
    teacher = r.checked("teacher")["pairs"] if r.marker("teacher").exists() else None
    lines = [
        "### Does the repair help when both students write the same number of tokens?",
        "",
        "Each [fixed-length replay](ACTIVATIONS.md#does-the-repair-improve-reasoning-at-the-same-work-length) gives the two readers identical work from one writer. Within each width, parent means its own tool adapter. Repair means the correction learned at that width. Blank work closes the work field immediately. All answers get up to 24 tokens. Forced continuation can induce repetition. Loops counts prompts where at least half the four-token windows have already occurred.",
        "",
        "| Width | Work | Writer | Reader | Loops /112 | Answers /112 | Pairs /56 | Teacher pairs lost |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]
    contrasts = []
    for kind, stats in runs.items():
        width = "3.22B" if kind == "intact" else "2.69B"
        for w, n in conditions():
            for i in range(2):
                s = stats[w, i, n]
                lost = len(teacher - s["pairs"]) if teacher is not None else "–"
                lines.append(
                    row(
                        width,
                        n,
                        NAMES[w] if n else "Blank",
                        NAMES[i],
                        s["loops"],
                        s["answers"],
                        len(s["pairs"]),
                        lost,
                    )
                )
        for n in LENGTHS:
            for name, left, right in [
                ("Both", (0, 0), (1, 1)),
                ("Writer, parent reads", (0, 0), (1, 0)),
                ("Writer, repair reads", (0, 1), (1, 1)),
                ("Reader, parent writes", (0, 0), (0, 1)),
                ("Reader, repair writes", (1, 0), (1, 1)),
            ]:
                a, b = (stats[x, y, n]["pairs"] for x, y in (left, right))
                contrasts.append(
                    row(width, n, name, r.pair_counts(a, b), *r.paired_interval(a, b))
                )
    return [
        *lines,
        "",
        "Each contrast switches the indicated step from parent to repair. Counts give pairs solved by the original alone, both and the changed version alone. Descriptive 95% intervals resample within each task family. This is a diagnostic on the same questions, with no new games or tool calls.",
        "",
        "| Width | Work | Step changed | Pairs | Change /56 | Interval |",
        "|---|---:|---|---:|---:|---:|",
        *contrasts,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=FILES)
    run(parser.parse_args().kind)
