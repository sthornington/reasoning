"""Check the full tool protocol on an unedited 14B student before fitting."""

import rule_cross as c
from inquiry import write
from skills_probe import digest
from width_study import read

ROLE = "dense"
SOURCE = "379b2d945110118110bde858e628650b2fa4386495cf08c7cbb956b578c143dc"
ROOT = c.r.ROOT / "native-fourteen"
DONE = ROOT / "baseline.json"


def config():
    return {
        "version": 1,
        "model": list(c.infer.MODELS[ROLE]),
        "source": SOURCE,
        "batch": c.BATCH,
        "limit": c.direct.LIMIT,
        "tools": c.g.inputs(read(c.g.h.x.h.SNAPSHOT)),
        "puzzles": c.r.TOKENS["eval"],
    }


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed native baseline")
    data = doc["data"]
    c.first_counts(data["tools"])
    return data, c.grade(data)


def run():
    import torch

    torch.set_num_threads(3)
    cfg = config()
    if c.signature(ROLE) != SOURCE:
        raise ValueError("Changed checkpoint")
    engine = c.infer.Student(role=ROLE, direct=True)
    c.setup(engine.tok)
    c.n.m.examples(engine.tok)
    c.n.p.web.batches(engine.tok, "cpu")
    engine.model.requires_grad_(False)
    with torch.no_grad():
        data = c.measure(engine)
    scores = c.grade(data)
    if cfg != config():
        raise ValueError("Changed test")
    print(
        ROLE,
        {k: len(v) for k, v in scores.items()},
        c.first_counts(data["tools"]),
        flush=True,
    )
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def job():
    from campaign import Work

    return Work(
        "rule-baseline-14b",
        DONE,
        ("./torch-run", "rule_baseline.py"),
        (c.r.INPUTS, c.direct.marker("teacher"), c.g.marker("teacher", "direct")),
    )


def report():
    if not DONE.exists():
        return []
    from followups import row

    data, measured = checked()
    teacher = {
        **c.g.checked("teacher", "direct")[0],
        "puzzles": {k for k, ok in c.direct.checked("teacher")[1].items() if ok},
    }
    lines = [
        "### Can the unedited 14B student complete independent searches?",
        "",
        "This [baseline](ACTIVATIONS.md#can-the-14b-checkpoint-complete-independent-searches-before-editing) uses 24 tokens per reply, with the same short-budget 120B reference and test cases as the 8B student. Search requires the shortest correct lookup sequence and a grounded final answer. Pairs require both comparison directions.",
        "",
        "| Task | Solved | Teacher | Kept | Missed | Student only |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("minimal", "Search /120"),
        ("pairs", "Search pairs /60"),
        ("reading", "Reading /24"),
        ("puzzles", "Puzzles /96"),
    ):
        a, b = measured[key], teacher[key]
        lines.append(row(label, len(a), len(b), len(a & b), len(b - a), len(a - b)))
    return [
        *lines,
        "",
        *c.first_table({"Unedited 14B": data["tools"]}),
        f"Peak PyTorch allocation during generation was {data['peak_bytes'] / 2**30:.2f} GiB. Tool evaluation and evidence checks took {data['tool_seconds']:.1f} seconds. Puzzles took {data['puzzles']['seconds']:.1f} seconds. Timing excludes loading.",
        "",
    ]


if __name__ == "__main__":
    run()
