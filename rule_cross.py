"""Repeat the activation projection on an independent dense checkpoint."""

import argparse
import asyncio
import math
import sys
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import gate_trial as g
import infer
import rule_direct as direct
import rule_null as n
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f, r = n.f, n.r
ROOT = r.ROOT / "native-eight"
DONE = ROOT / "complete.json"
BASE = "native"
SITES = [4, 7, 17, 25]
DIMS = (14336, 4096)
RANKS = {n.PARENT: 8, **n.RANKS}
ARMS = [BASE, *RANKS]
ROLE = "middle"
BATCH = 24
SOURCE = "4cd84d90a41f2fa59e3da82c8186b64380110be243e9d553b12cdbceef02a03f"


@dataclass(frozen=True)
class Student:
    name: str
    role: str
    dims: tuple
    depth: int
    root: Path
    source: str

    @property
    def done(self):
        return self.root / "complete.json"


EIGHT = Student("8B", ROLE, DIMS, 34, ROOT, SOURCE)
FOURTEEN = Student(
    "14B",
    "dense",
    (16384, 5120),
    40,
    r.ROOT / "native-fourteen",
    "379b2d945110118110bde858e628650b2fa4386495cf08c7cbb956b578c143dc",
)
REPLAY = tuple(i + j for i in (0, 48, 96) for j in range(8))


def baseline_identity(result):
    return digest((result["tools"], result["puzzles"]["rows"]))


def preflight():
    import rule_baseline

    result, scores = rule_baseline.checked()
    if not scores["minimal"]:
        raise ValueError("No baseline search to protect")
    return baseline_identity(result)


@contextmanager
def recompute(body):
    """Save memory without changing evaluation mode or the gradient path."""
    from torch.utils.checkpoint import checkpoint

    def wrap(fn):
        def call(*args, **kwargs):
            return checkpoint(fn, *args, use_reentrant=False, **kwargs)

        return call

    changed = []
    try:
        for layer in body.layers[SITES[0] :]:
            module = layer.mlp
            if "forward" in vars(module):
                raise ValueError("Unexpected forward override")
            module.forward = wrap(module.forward)
            changed.append(module)
        yield
    finally:
        for module in changed:
            del module.forward


def signature(role=ROLE):
    src = infer.path_for(role)
    return digest(
        {
            p.name: checksum(p)
            for p in sorted(src.iterdir())
            if p.is_file() and p.suffix in (".safetensors", ".json", ".jinja")
        }
    )


def config(student=EIGHT):
    cfg, pairs = f.configuration(n.PARENT)
    if cfg["layers"] != SITES or direct.LIMIT != g.t.MODE["direct"]:
        raise ValueError("Changed donor protocol")
    return (
        {
            "version": 1,
            "model": list(infer.MODELS[student.role]),
            "source": student.source,
            **(
                {"replay": list(REPLAY), "preflight": preflight(), "checkpoint": True}
                if student == FOURTEEN
                else {}
            ),
            "recipe": digest(cfg),
            "sites": SITES,
            "dimensions": list(student.dims),
            "ranks": RANKS,
            "calibration": n.m.SAMPLES,
            "cutoff": n.CUTOFF,
            "batch": BATCH,
            "limit": direct.LIMIT,
            "tools": g.inputs(read(g.h.x.h.SNAPSHOT)),
            "puzzles": r.TOKENS["eval"],
        },
        cfg,
        pairs,
    )


def path(k, student=EIGHT):
    if k not in RANKS:
        raise ValueError("Unknown adapter")
    return student.root / (k + ".safetensors")


def tensors(sites, pairs, rank, dims):
    result = {}
    for i, (a, b) in zip(sites, pairs, strict=True):
        if a.shape != (rank, dims[0]) or b.shape != (dims[1], rank):
            raise ValueError("Wrong adapter dimensions")
        result[f"{i}.input"] = a.detach().cpu().contiguous()
        result[f"{i}.output"] = b.detach().cpu().contiguous()
    return result


def export(k, pairs, student=EIGHT):
    import torch
    from safetensors.torch import load_file, save_file

    values = tensors(SITES, pairs, RANKS[k], student.dims)
    target = path(k, student)
    save_file(values, str(target))
    saved = load_file(str(target))
    if values.keys() != saved.keys() or any(
        v.dtype != torch.float16
        or not torch.equal(v, saved[key])
        or not torch.isfinite(v).all()
        for key, v in values.items()
    ):
        raise ValueError("Factor reload failed")
    return [(saved[f"{i}.input"].cuda(), saved[f"{i}.output"].cuda()) for i in SITES]


def fit(engine, body, cfg, pairs, student=EIGHT):
    lessons = n.work.lessons(pairs)
    epochs = n.work.encoded(engine.tok, lessons, n.PARENT)
    if digest(epochs) != cfg["process_tokens"] or digest(lessons) != cfg["curriculum"]:
        raise ValueError("Training changed")
    with recompute(body) if student == FOURTEEN else nullcontext():
        parent, losses = f.train(
            engine, body, cfg, epochs[0], epochs=epochs, dimensions=student.dims
        )
    if len(losses) != cfg["steps"] or not all(map(math.isfinite, losses)):
        raise ValueError("Invalid training")
    calibration = n.inputs(engine, body, SITES)
    projected = {k: [] for k in n.RANKS}
    layers = []
    for i, pair in zip(SITES, parent, strict=True):
        files, stats = n.project(pair, calibration.pop(i))
        for k, values in files.items():
            projected[k].append(tuple(v.cuda() for v in values))
        layers.append({"site": i, "stats": stats})
        print("Projected", i, flush=True)
    return {n.PARENT: parent, **projected}, layers


def verify_replay(tok, body, adapters, layers, student=EIGHT):
    import torch

    batch, _ = n.b.probes(tok, "cuda")
    base, states = n.b.capture(body, SITES, batch)
    for j, site in enumerate(SITES):
        old = tuple(x.cpu() for x in adapters[n.PARENT][j])
        files = {k: tuple(x.cpu() for x in adapters[k][j]) for k in n.RANKS}
        for label, values in zip(
            ("web", "argument", "rules"), states[site].split([48, 48, 96]), strict=True
        ):
            layers[j][label] = n.residuals(values, old, files)
    if student == FOURTEEN:
        ids, (_, positions) = batch
        idx = ids.new_tensor(REPLAY)
        batch = (
            ids.index_select(0, idx),
            (torch.arange(len(idx), device=ids.device), positions.index_select(0, idx)),
        )
        base = n.b.s.x.forward(body, batch)
    saved = {}
    for k, pairs in adapters.items():
        saved[k] = export(k, pairs, student)
        with f.install(body, SITES, pairs):
            expected = n.b.s.x.forward(body, batch)
        with f.install(body, SITES, saved[k]):
            actual = n.b.s.x.forward(body, batch)
        if not torch.equal(expected, actual) or torch.equal(base, actual):
            raise ValueError("No verified change on reload")
        if not torch.equal(base, n.b.s.x.forward(body, batch)):
            raise ValueError("Failed rollback")
    return saved


class Batches:
    def __init__(self, engine):
        self.engine = engine

    def generate(self, prompts, budget):
        if budget != direct.LIMIT:
            raise ValueError("Wrong direct limit")
        return [
            out
            for i in range(0, len(prompts), BATCH)
            for out in self.engine.generate(prompts[i : i + BATCH], budget)
        ]


def grade(result):
    tools = g.score(result["tools"], "direct")
    qs = r.validate_cases()["eval"]
    puzzle = result["puzzles"]
    hits = direct.live.scores(puzzle, qs)
    for q, row in zip(qs, puzzle["rows"], strict=True):
        if (
            q.uid != row["uid"]
            or not 0 < row["length"] <= direct.LIMIT
            or (not row["done"] and row["pred"])
        ):
            raise ValueError("Invalid puzzle response")
    if any(
        not 0 < t < math.inf
        for t in (result["peak_bytes"], result["tool_seconds"], puzzle["seconds"])
    ):
        raise ValueError("Missing costs")
    return {**tools, "puzzles": {k for k, ok in hits.items() if ok}}


def measure(engine):
    import torch

    torch.cuda.reset_peak_memory_stats()
    runner = Batches(engine)
    start = time.monotonic()
    tools = asyncio.run(
        g.evaluate(runner, "direct", python="/work/.local/research-tools/bin/python")
    )
    duration = time.monotonic() - start
    puzzles = direct.collect(BASE, runner, r.validate_cases()["eval"], BATCH)
    return {
        "tools": tools,
        "tool_seconds": duration,
        "puzzles": puzzles,
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


def validate(data, student=EIGHT):
    if (
        [v["site"] for v in data["layers"]] != SITES
        or set(data["results"]) != set(ARMS)
        or set(data["files"]) != set(RANKS)
    ):
        raise ValueError("Incomplete experiment")
    for site in data["layers"]:
        n.verify(site["stats"])
        if site["stats"][n.FULL]["positions"] != 504:
            raise ValueError("Changed calibration positions")
        for label in ("web", "argument", "rules"):
            v = site[label]
            if set(v) != set(n.RANKS) or any(
                len(x) != 2 or any(not 0 <= num < math.inf for num in x)
                for x in v.values()
            ):
                raise ValueError("Missing residuals")
    for k, expected in data["files"].items():
        if expected != checksum(path(k, student)):
            raise ValueError("Changed export")
    if student == FOURTEEN and baseline_identity(data["results"][BASE]) != preflight():
        raise ValueError("Baseline decisions changed after rollback")
    return {k: grade(v) for k, v in data["results"].items()}


def checked(student=EIGHT):
    doc = read(student.done)
    if doc["config"] != config(student)[0] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed transfer test")
    return doc["data"], validate(doc["data"], student)


def setup(tok):
    for split in ("replication", "eval"):
        prompts = r.prompts(split)
        if digest((prompts, r.live.pr.tokenize(tok, prompts))) != r.TOKENS[split]:
            raise ValueError("Unexpected puzzle formatting")
    tools = Path("/work/.local/research-tools/lib/python3.12/site-packages")
    sys.path.append(str(tools))
    asyncio.run(
        g.evaluate(None, "direct", python="/work/.local/research-tools/bin/python")
    )


def run(student=EIGHT):
    import torch

    torch.set_num_threads(3)
    spec, cfg, pairs = config(student)
    if signature(student.role) != student.source:
        raise ValueError("Wrong checkpoint")
    student.root.mkdir(exist_ok=True, parents=True)
    engine = infer.Student(role=student.role, direct=True)
    setup(engine.tok)
    engine.model.requires_grad_(False)
    body = f.s.t.core.backbone_of(engine)
    if len(body.layers) != student.depth:
        raise ValueError("Wrong backbone")
    with torch.no_grad():
        adapters, layers = fit(engine, body, cfg, pairs, student)
        saved = verify_replay(engine.tok, body, adapters, layers, student)
        data = {
            "layers": layers,
            "files": {k: checksum(path(k, student)) for k in RANKS},
            "results": {},
        }
        for k in ARMS:
            context = nullcontext() if k == BASE else f.install(body, SITES, saved[k])
            with context:
                trial = measure(engine)
            scores = grade(trial)
            print(k, {key: len(v) for key, v in scores.items()}, flush=True)
            data["results"][k] = trial
    validate(data, student)
    if config(student)[0] != spec:
        raise ValueError("Changed run protocol")
    write(student.done, {"config": spec, "data": data, "digest": digest(data)})
    checked(student)


def job(student=EIGHT):
    from campaign import Work

    return Work(
        "rule-input-transfer-" + student.name.lower(),
        student.done,
        ("./torch-run", "rule_cross.py")
        + (("--fourteen",) if student == FOURTEEN else ()),
        (
            r.INPUTS,
            f.s.DONE,
            r.marker("teacher", "train"),
            direct.marker("teacher"),
            g.marker("teacher", "direct"),
        )
        + ((student.root / "baseline.json",) if student == FOURTEEN else ()),
    )


def retention(baseline, parent, trial, teacher):
    lost = baseline - parent
    return (
        len(trial),
        len(teacher),
        len(teacher & trial),
        len(teacher - trial),
        len(trial - baseline),
        len(baseline - trial),
        len(lost & trial),
        len(lost),
    )


def first_counts(rows):
    counts = Counter(r["actions"][0][0] for r in rows)
    order = ("facts", "web", "answer", "cutoff", "invalid")
    if set(counts) - set(order) or len(rows) != 144:
        raise ValueError("Invalid first action panel")
    return [counts[k] for k in order]


def first_table(results):
    from followups import row

    return [
        "Initial replies cover all 144 cases including the 24 reading controls. Requests count any parseable first lookup regardless of the argument. An invalid reply finished but failed the command parser. A cutoff exhausted the 24-token allowance.",
        "",
        "| File | Database | Web | Answer | Cutoff | Invalid |",
        "|---|---:|---:|---:|---:|---:|",
        *[row(name, *first_counts(rows)) for name, rows in results.items()],
        "",
    ]


def paired_tasks(scores):
    result = dict(scores)
    result["mismatch"] = {x for x in scores["minimal"] if x[1] == "mismatch"}
    qs = r.validate_cases()["eval"]
    for kind in r.DOMAINS:
        result[kind] = {
            a.uid
            for a, b in zip(qs[::2], qs[1::2], strict=True)
            if a.domain == kind and {a.uid, b.uid} <= scores["puzzles"]
        }
    return result


def report(student=EIGHT):
    if not student.done.exists():
        return []
    from followups import row

    data, measured = checked(student)
    teacher = {
        **g.checked("teacher", "direct")[0],
        "puzzles": {k for k, ok in direct.checked("teacher")[1].items() if ok},
    }
    teacher = paired_tasks(teacher)
    measured = {k: paired_tasks(v) for k, v in measured.items()}
    names = {BASE: "Unedited " + student.name, **{k: r.ALL[k] for k in RANKS}}
    outcomes, costs, layers = [], [], []
    for k in ARMS:
        for item, label in (
            ("minimal", "Search /120"),
            ("pairs", "Search pairs /60"),
            ("mismatch", "Wrong month /24"),
            ("reading", "Reading /24"),
            ("puzzles", "Puzzles /96"),
            ("logic", "Logic pairs /24"),
            ("riddle", "Letter pairs /24"),
        ):
            values = retention(
                measured[BASE][item],
                measured[n.PARENT][item],
                measured[k][item],
                teacher[item],
            )
            outcomes.append(row(names[k], label, *values))
        result = data["results"][k]
        costs.append(
            row(
                names[k],
                f"{path(k, student).stat().st_size if k != BASE else 0:,}",
                f"{result['tool_seconds']:.1f}",
                f"{result['puzzles']['seconds']:.1f}",
                f"{result['peak_bytes'] / 2**30:.2f}",
            )
        )
    for layer in data["layers"]:
        for k in n.RANKS:
            layers.append(
                row(
                    names[k],
                    layer["site"],
                    layer["stats"][k]["dimension"],
                    *(
                        f"{layer[label][k][0]:.3%}"
                        for label in ("web", "argument", "rules")
                    ),
                )
            )
    return [
        f"### Does protecting tool inputs work on the {student.name} student?",
        "",
        f"We [froze the recipe](ACTIVATIONS.md#does-input-projection-protect-a-second-student) from the 2.69B experiment and refitted the calculation adapter and protected directions on native {student.name} weights. Both students belong to the same model family. The layers have the same indices. Each file passed a hidden state replay and rollback check.",
        "",
        f"These direct tests allow 24 tokens per reply for every model including the 120B teacher. Search requires a minimal sequence of valid calls and the correct answer. A pair needs both directions of the comparison. The puzzle reference is the short answer teacher. Its performance is well below the deliberating teacher’s. Added and Lost compare all student successes with the unedited {student.name} model. Recovered counts the original successes lost by the calculation adapter that this file solves. At risk counts all those original losses.",
        "",
        "Wrong month is the subset of searches with the requested card and a measurement for a different month. Both puzzle variants must be correct to earn a logic or letter pair.",
        "",
        *(
            [
                "The [14B test](ACTIVATIONS.md#does-the-projection-protect-14b-search-decisions) also required that the unadapted replay reproduce every decision from the earlier 14B baseline. It used exact tensor checks and a 24-prompt hidden state replay with all 192 independent probe positions retained for the energy measurement.",
                "",
            ]
            if student == FOURTEEN
            else []
        ),
        "| File | Task | Solved | Teacher | Teacher kept | Missed | Added | Lost | Recovered | At risk |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *outcomes,
        "",
        *first_table({names[k]: data["results"][k]["tools"] for k in ARMS}),
        f"Response energy relative to the original {student.name} adapter uses fixed independent activations before generation. Dimension counts the calibration directions.",
        "",
        "| File | Layer | Dimension | Web | Argument | Rules |",
        "|---|---:|---:|---:|---:|---:|",
        *layers,
        "",
        "All variants share the native BF16 checkpoint. Timing excludes loading. Tool time includes checking the evidence service. Memory is the peak PyTorch allocation during evaluation. It includes the shared model and the set of adapters held for the comparison.",
        "",
        "| File | Added bytes | Tool seconds | Puzzle seconds | Peak GiB |",
        "|---|---:|---:|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fourteen", action="store_true")
    run(FOURTEEN if cli.parse_args().fourteen else EIGHT)
