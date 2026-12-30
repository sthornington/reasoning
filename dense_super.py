"""Measure causal interactions in the 120B teacher with reversible single-token edits."""

import math
import os
from pathlib import Path
from statistics import mean
from time import monotonic

import dense_cross_direct as d
import dense_preference as p
from binding_portable import checksum
from dense_super_tap import LAYERS, D
from skills_probe import digest
from width_study import read

ROOT = p.ROOT / "teacher-repeat"
IDS = (57445, 14089)
SEED = 373441
BATCH = 16
HOLD = ("remove", "weak", "add", "scramble")
OPEN, REPLAY = "intact", "replay"
DONE = ROOT / "complete.json"


def marker(split):
    if split not in p.SPLITS:
        raise ValueError("Unknown panel")
    return ROOT / (split + ".json")


def config(panels):
    return {
        "teacher": d.live.model_id(d.TEACHER),
        "ids": list(IDS),
        "seed": SEED,
        "batch": BATCH,
        "sites": list(LAYERS),
        "programs": {
            name: checksum(Path(name))
            for name in (
                "teach_large.py",
                "dense_super.py",
                "dense_super_tap.py",
                "dense_super_worker.py",
                "dense_preference.py",
                "gb10_worker.py",
            )
        },
        "cases": {
            name: digest([(q.domain, q.prompt, q.yes) for q in rows])
            for name, rows in panels.items()
        },
        "system": p.c.SYSTEM,
        "thinking": False,
        "context": 512,
        "in_process": True,
        "replications": 2,
    }


def conditions(split):
    return (OPEN, *([str(l + 1) for l in LAYERS] if split == p.FIT else HOLD), REPLAY)


def selection(scores, items):
    def loss(k):
        return mean(
            (a - b) * (1 if v.yes else -1)
            for a, b, v in zip(scores[OPEN], scores[str(k + 1)], items, strict=True)
        )

    losses = {k: loss(k) for k in LAYERS}
    leader = max(LAYERS, key=losses.get)
    weak = min((k for k in LAYERS if k != leader), key=lambda k: abs(losses[k]))
    return [leader, weak]


def patch(values, k, pair):
    import numpy as np

    if k not in (*HOLD, *(str(l + 1) for l in LAYERS)):
        raise ValueError("Invalid arm")
    l = pair[int(k == "weak")] if k in HOLD else int(k) - 1
    h = values[:, LAYERS.index(l)]
    x = (h[::4] - h[1::4] - h[2::4] + h[3::4]) * 0.25
    if k == "scramble":
        x = x[:, np.random.default_rng(SEED).permutation(D)]
    directions = np.array([1, -1, -1, 1], dtype="<f4") * (1 if k == "add" else -1)
    out = (x[:, None, :] * directions[None, :, None]).reshape(-1, D)
    if not np.isfinite(out).all() or not np.linalg.norm(out) > 0:
        raise ValueError("Invalid teacher interaction")
    return l, out.astype("<f4").tobytes()


def encode(tok, items):
    if [
        tok.encode("Response: " + s, add_special_tokens=False) for s in ("YES", "NO")
    ] != [[6566, 1058, i] for i in IDS]:
        raise ValueError("Unexpected teacher answer tokens")
    prompts = []
    for v in items:
        text = (
            tok.apply_chat_template(
                [
                    {"role": "system", "content": p.c.SYSTEM},
                    {"role": "user", "content": v.prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + "Response:"
        )
        ids = tok.encode(text, add_special_tokens=False)
        if ids[-2:] != [6566, 1058] or len(ids) > 128:
            raise ValueError("Changed teacher prompt")
        prompts.append(ids)
    return prompts


def measure(engine, prompts, mode, pair, values):
    import numpy as np
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0, max_tokens=1, logprob_token_ids=list(IDS), logprobs=2
    )
    llm = engine.model
    if mode != REPLAY:
        site, delta = (-1, b"") if mode == OPEN else patch(values, mode, pair)
        if llm.collective_rpc(
            "begin_residual_measurement", args=(prompts, site, delta)
        ) != [True]:
            raise ValueError("Expected one teacher worker")
    batch = llm.generate(
        [{"prompt_token_ids": v} for v in prompts], params, use_tqdm=False
    )
    if mode != REPLAY:
        (raw,) = llm.collective_rpc("finish_residual_measurement")
        if mode == OPEN:
            values = np.frombuffer(raw, dtype="<f4").reshape(
                len(prompts), len(LAYERS), D
            )
        elif raw:
            raise ValueError("Unexpected extra activations")
    scores = []
    for prior, r in zip(prompts, batch, strict=True):
        if (
            list(r.prompt_token_ids) != prior
            or len(r.outputs) != 1
            or len(r.outputs[0].token_ids) != 1
        ):
            raise ValueError("Teacher tokenization changed")
        probs = r.outputs[0].logprobs[0]
        scores.append(probs[IDS[0]].logprob - probs[IDS[1]].logprob)
    return scores, values


def confirm(scores, split, n, *, strict=True):
    if set(scores) != set(conditions(split)):
        raise ValueError("Missing intervention arm")
    for k, v in scores.items():
        if len(v) != n:
            raise ValueError(f"{k} returned {len(v)} scores for {n} prompts")
        if not all(math.isfinite(z) for z in v):
            raise ValueError(f"Nonfinite {k} score")
    drift = [x - y for x, y in zip(scores[OPEN], scores[REPLAY], strict=True)]
    changes = sum(
        (x >= 0) != (y >= 0) for x, y in zip(scores[OPEN], scores[REPLAY], strict=True)
    )
    if changes and strict:
        raise ValueError(
            f"Unmodified replay flipped {changes}/{n} decisions with maximum drift {max(map(abs, drift)):.6f}"
        )


def drift(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Missing replay")
    return sum((x >= 0) != (y >= 0) for x, y in zip(a, b, strict=True))


def average(runs, split, n):
    if len(runs) != 2:
        raise ValueError("Need two complete comparisons")
    for run in runs:
        confirm(run, split, n, strict=False)
    return {
        k: [(x + y) * 0.5 for x, y in zip(runs[0][k], runs[1][k], strict=True)]
        for k in conditions(split)
    }


def collect(engine, group, split, pair, reverse):
    values = None
    out = {}
    arms = conditions(split)[1:-1]
    for k in (OPEN, *(arms[::-1] if reverse else arms), REPLAY):
        result, values = measure(engine, group, k, pair, values)
        out[k] = result
    confirm(out, split, len(group), strict=False)
    return out, values


def checked(cfg, panels, split, file=None):
    data = p.m.load(file or marker(split), cfg)
    rows = data["scores"]
    if rows != average(data["runs"], split, len(panels[split])):
        raise ValueError("Replicate scores changed")
    path = marker(split).with_suffix(".bin")
    if (
        path.stat().st_size != 2 * len(panels[split]) * len(LAYERS) * D * 4
        or checksum(path) != data["states"]
        or not 0 < data["seconds"] < 1e6
        or not data["inputs"]
    ):
        raise ValueError("Changed teacher activations")
    if split == p.FIT:
        pair = selection(rows, panels[split])
    else:
        pair = checked(cfg, panels, p.FIT)["pair"]
    if data["pair"] != pair:
        raise ValueError("Incorrect depths")
    return data


def inspect_split(engine, cfg, panels, split):
    import numpy as np

    target = marker(split)
    if target.is_file():
        return checked(cfg, panels, split)
    pair = checked(cfg, panels, p.FIT)["pair"] if split != p.FIT else None
    inputs = encode(engine.tok, panels[split])
    repeats = [{k: [] for k in conditions(split)} for _ in range(2)]
    path = target.with_suffix(".bin")
    tmp = path.with_suffix(".partial")
    start = monotonic()
    with tmp.open("wb") as output:
        for j in range(0, len(inputs), BATCH):
            group = inputs[j : j + BATCH]
            if len(group) != BATCH:
                raise ValueError("Incomplete teacher batch")
            for rep, record in enumerate(repeats):
                batch, values = collect(engine, group, split, pair, bool(rep))
                for k, bucket in record.items():
                    bucket.extend(batch[k])
                if not np.isfinite(values).all():
                    raise ValueError("Bad teacher features")
                values.tofile(output)
                print(
                    "Teacher",
                    split,
                    j + BATCH,
                    "repeat",
                    rep + 1,
                    "replay changes",
                    drift(batch[OPEN], batch[REPLAY]),
                    flush=True,
                )
    scores = average(repeats, split, len(inputs))
    tmp.replace(path)
    data = {
        "pair": pair or selection(scores, panels[split]),
        "scores": scores,
        "runs": repeats,
        "states": checksum(path),
        "inputs": digest(inputs),
        "seconds": monotonic() - start,
    }
    p.m.save(target, cfg, data, lambda f: checked(cfg, panels, split, f))
    print("Verified", split, data["pair"], flush=True)
    return data


def complete(file=DONE):
    panels = p.items()
    cfg = config(panels)
    state = p.m.load(file, cfg)
    for split in p.SPLITS:
        checked(cfg, panels, split)
    if state != {k: read(marker(k))["digest"] for k in p.SPLITS}:
        raise ValueError("Invalid teacher panel")
    return state


def run():
    if DONE.is_file():
        complete()
        return
    # Enqueue each whole prefill locally before the scheduler may execute.
    # In a separate engine process requests can arrive mid-batch.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from teach_large import LargeTeacher

    ROOT.mkdir(parents=True, exist_ok=True)
    panels = p.items()
    cfg = config(panels)
    engine = None
    for split in p.SPLITS:
        if engine is None and not marker(split).exists():
            engine = LargeTeacher(
                context=cfg["context"], memory_fraction=0.695, residuals=True
            )
        inspect_split(engine, cfg, panels, split)
    p.m.save(DONE, cfg, {k: read(marker(k))["digest"] for k in p.SPLITS}, complete)


def job():
    from campaign import Work

    return Work(
        "super-repeat",
        DONE,
        ("./vllm-run", "memory_watch.py", "dense_super.py"),
        (p.marker(p.t.RESET),),
    )


if __name__ == "__main__":
    run()
