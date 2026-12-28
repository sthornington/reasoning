"""Test the same two projection fits on independently trained dense checkpoints."""

import argparse
import math
import time
from contextlib import ExitStack, contextmanager
from functools import lru_cache

import projection_refit as r
import stream_transfer as tr
from inquiry import write
from skills_probe import digest
from width_study import read

SEEDS = (851307, 851607)
SIGNATURE = "a9f904598cdb8efea5256f5f313464193c3a16fdd98f845e274ff7fa38cc407b"
BUDGET = 24
BATCH = 32
LABELS = {"teacher": "120B", **tr.LABELS}
FIT = ("refrozen", "reflow")
ARMS = {"intact": "Intact", "cut": "Cut", **{k: r.KINDS[k] for k in FIT}}


@lru_cache(maxsize=1)
def panels():
    items = [tr.bal.fresh(seed) for seed in SEEDS]
    prompts = {q.prompt for cases in items for q in cases}
    old = {
        q.prompt
        for seed in (tr.bal.SEED, 546318, 621142, 621442)
        for q in tr.bal.fresh(seed)
    }
    if digest(items) != SIGNATURE or len(prompts) != 256 or old & prompts:
        raise ValueError("Panel overlap or changed problems")
    return items


def marker(role):
    if role not in LABELS:
        raise ValueError("Unexpected checkpoint")
    return tr.ROOT / role / "projection-refit.json"


def spec(role):
    marker(role)
    cfg = {
        "protocol": 1,
        "checkpoint": list(tr.MODELS[role]),
        "budget": BUDGET,
        "batch": BATCH,
        "panels": digest(panels()),
        "instruction": tr.bal.s.lessons.DIRECT,
    }
    if role != "teacher":
        cfg.update(
            {
                "source": digest(read(tr.marker(role))),
                "base": tr.config(role),
                "tokens": r.t.TOKENS,
                "samples": r.pg.SAMPLES,
                "ridge": r.RIDGE,
            }
        )
    return cfg


def generate(engine, cases, budget=BUDGET):
    start = time.monotonic()
    rows = []
    for offset in range(0, len(cases), BATCH):
        group = cases[offset : offset + BATCH]
        output = engine.generate(
            [(tr.bal.s.lessons.DIRECT, q.prompt) for q in group], budget
        )
        for q, (text, n, done) in zip(group, output, strict=True):
            rows.append([q.uid, text.strip() if done else "", n, done])
    return {"rows": rows, "seconds": time.monotonic() - start}


def outcome(record, cases, budget=BUDGET):
    if not 0 < record["seconds"] < math.inf:
        raise ValueError("Bad timing")
    hits = set()
    for i, (q, (uid, answer, n, done)) in enumerate(
        zip(cases, record["rows"], strict=True)
    ):
        if (
            uid != q.uid
            or type(done) != bool
            or type(n) != int
            or not 0 <= n <= budget
            or not isinstance(answer, str)
            or (not done and (answer or n != budget))
        ):
            raise ValueError("Changed or incomplete reply")
        if done and answer.casefold() == q.answer.casefold():
            hits.add(i)
    return hits, {i // 2 for i in range(0, len(cases), 2) if {i, i + 1} <= hits}


def capture(engine, ids, pos, keep):
    """Save the two training arrays on the host, before narrowing any layer."""
    arrays = []

    def pre(module, args):
        x = args[0][pos]
        y = x.float() @ module.weight.float().T
        arrays.append((x.index_select(1, keep[len(arrays)]).cpu(), y.cpu()))

    with ExitStack() as stack:
        for layer in tr.core.layers_of(engine):
            stack.callback(layer.mlp.down_proj.register_forward_pre_hook(pre).remove)
        tr.core.backbone_of(engine)(input_ids=ids, use_cache=False)
    if len(arrays) != len(keep):
        raise ValueError("Incomplete capture")
    return arrays


@contextmanager
def repaired(engine, kind, ids, pos, arrays):
    """Keep original surviving columns for exact restoration before unslicing."""
    if kind not in FIT:
        raise ValueError("Unknown refit")
    layers = tr.core.layers_of(engine)
    snapshots = []

    def hook(module, args):
        fixed, target = arrays[len(snapshots)]
        w = module.weight
        snapshots.append((w, w.detach().to("cpu", copy=True)))
        w.copy_(
            r.project(kind, w, fixed.to(w.device), args[0][pos], target.to(w.device))
        )

    try:
        with ExitStack() as stack:
            for layer in layers:
                stack.callback(
                    layer.mlp.down_proj.register_forward_pre_hook(hook).remove
                )
            tr.core.backbone_of(engine)(input_ids=ids, use_cache=False)
        if len(snapshots) != len(layers):
            raise ValueError("Incomplete edit")
        yield
    finally:
        for w, source in snapshots:
            w.copy_(source)
            if not w.equal(source.to(w.device)):
                raise ValueError("Projection rollback failed")


def trial(role, engine, cfg, *, questions=None, budget=BUDGET):
    import torch

    questions = panels() if questions is None else questions
    base = cfg["base"]
    info = tr.checked(role)
    batches = tr.batches(engine)
    _, indices = tr.calibrate(engine, batches["fit"], base)
    keep = indices["cut"]
    ids, points = r.t.calibration(engine.tok, "cuda")
    pos = r.pg.sample_points(points[1][-len(ids) :])
    arrays = capture(engine, ids, pos, keep)
    control = tr.probe(engine, batches)
    fresh = [tr.bal.direct(engine.tok, "cuda", seed=seed) for seed in SEEDS]

    def states():
        return [tr.p.run_layers(engine, x)[0][-1][: len(x[0])] for x in fresh]

    targets = states()

    def evaluate(arm):
        size = tr.count(engine)
        expected = info["original" if arm == "intact" else "narrowed"]
        if size != expected:
            raise ValueError("Changed parameter budget")
        measured = states()
        torch.cuda.reset_peak_memory_stats()
        replies = [generate(engine, items, budget) for items in questions]
        err = [
            r.t.paired_energy([a], [b]) for a, b in zip(measured, targets, strict=True)
        ]
        print(
            role,
            arm,
            [
                len(outcome(s, c, budget)[1])
                for s, c in zip(replies, questions, strict=True)
            ],
            flush=True,
        )
        return {
            "answers": replies,
            "errors": err,
            "parameters": size,
            "peak": torch.cuda.max_memory_allocated(),
        }

    data = {"intact": evaluate("intact")}
    with tr.sliced(tr.core.layers_of(engine), keep, base):
        cut = tr.probe(engine, batches)
        if tr.p.compare(cut, control, cut) != info["scores"]["cut"]:
            raise ValueError("Earlier calibrated cut changed")
        data["cut"] = evaluate("cut")
        for arm in FIT:
            with repaired(engine, arm, ids, pos, arrays):
                data[arm] = evaluate(arm)
            tr.same(cut, tr.probe(engine, batches))
    tr.same(control, tr.probe(engine, batches))
    if tr.count(engine) != info["original"]:
        raise ValueError("Rollback width changed")
    return data


def verify(role, cfg, doc):
    data = doc["data"]
    teacher = role == "teacher"
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(data) != ({"teacher"} if teacher else set(ARMS))
    ):
        raise ValueError("Different transfer record")
    for arm, item in data.items():
        for answers, cases in zip(item["answers"], panels(), strict=True):
            outcome(answers, cases)
        if teacher:
            continue
        source = read(tr.marker(role))["data"]
        expected = source["original" if arm == "intact" else "narrowed"]
        if (
            item["parameters"] != expected
            or item["peak"] <= 0
            or len(item["errors"]) != len(SEEDS)
        ):
            raise ValueError("Different deployment")
        for i, (err, den) in enumerate(item["errors"]):
            if (
                len(err) != 64
                or len(den) != 64
                or min(den) <= 0
                or min(err) < 0
                or not all(map(math.isfinite, [*err, *den]))
                or den != data["intact"]["errors"][i][1]
                or (arm == "intact") != (not any(err))
            ):
                raise ValueError("Bad held-out error")
    return data


def checked(role):
    return verify(role, spec(role), read(marker(role)))


def run(role):
    cfg = spec(role)
    if role == "teacher":
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=1536, memory_fraction=0.695)
        data = {"teacher": {"answers": [generate(engine, c) for c in panels()]}}
    else:
        import torch

        torch.set_num_threads(2)
        engine = tr.Student(role=role, direct=True)
        engine.model.requires_grad_(False)
        with torch.no_grad():
            data = trial(role, engine, cfg)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(role, spec(role), doc)
    marker(role).parent.mkdir(parents=True, exist_ok=True)
    write(marker(role), doc)
    checked(role)


def job(role):
    from campaign import Work

    cmd = ("./vllm-run", "memory_watch.py") if role == "teacher" else ("./torch-run",)
    deps = () if role == "teacher" else (tr.marker(role),)
    return Work(
        "refit-transfer-" + role, marker(role), (*cmd, "refit_transfer.py", role), deps
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=LABELS)
    run(cli.parse_args().role)
