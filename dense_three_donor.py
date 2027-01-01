"""Observe a 120B teacher and exchange one final prompt state between paired premises."""

import math
import os
from functools import cache
from pathlib import Path
from time import monotonic

import dense_super as probe
import dense_three_offset_data as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = data.ROOT / "donor"
READY = ROOT / "teacher.json"
BATCH, COUNT, SEED = 12, 384, 8191273
SITES = probe.LAYERS
SITE = 65
NATIVE, RESTORE = probe.OPEN, probe.REPLAY
SHUFFLE = "permuted"
ARMS = (NATIVE, *(str(k) for k in SITES), SHUFFLE, RESTORE)
t = data.t


@cache
def questions():
    # Gather (low, high) for one rule and one code at a time.
    qs = sorted(
        (q for q in data.questions(data.TRAIN) if q.code == "word"),
        key=lambda q: (q.group, q.direction, q.side),
    )
    if len(qs) != COUNT or len({q.prompt for q in qs}) != COUNT:
        raise ValueError("Expected separate training cases")
    for i in range(0, len(qs), 4):
        a = qs[i : i + 4]
        if len({q.group for q in a}) != 1 or [(q.direction, q.side) for q in a] != [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        ]:
            raise ValueError("Unmatched teacher cases")
    return qs


def config():
    return {
        "script": checksum(SCRIPT),
        "sources": {
            name: checksum(Path(name + ".py"))
            for name in (
                "dense_super",
                "dense_super_worker",
                "dense_super_tap",
                "gb10_worker",
                "infer",
                "teach_large",
                "dense_three_offset_data",
            )
        },
        "model": probe.d.live.model_id(probe.d.TEACHER),
        "inputs": digest([(q.uid, q.prompt) for q in questions()]),
        "panel": read(data.READY)["digest"],
        "system": data.panel.s.SYSTEM,
        "arms": list(ARMS),
        "context": 512,
        "thinking": False,
        "batch": BATCH,
        "seed": SEED,
    }


def patch(values, arm, _pair=None):
    """Replace each receiver's final residual, keeping its earlier tokens intact."""
    import numpy as np

    site = SITE if arm == SHUFFLE else int(arm)
    if values.shape != (BATCH, len(SITES), probe.D) or site not in SITES:
        raise ValueError("Wrong 120B activations")
    h = values[:, SITES.index(site)]
    delta = h[np.arange(len(h)) ^ 1] - h
    if not np.isfinite(delta).all() or not np.any(delta):
        raise ValueError("Empty or nonfinite paired response")
    if arm == SHUFFLE:
        delta = delta[:, np.random.default_rng(SEED).permutation(probe.D)]
    return site, delta.astype("<f4").tobytes()


def encode(tok):
    if [
        tok.encode("Response: " + s, add_special_tokens=False) for s in ("YES", "NO")
    ] != [[6566, 1058, i] for i in probe.IDS]:
        raise ValueError("Teacher vocabulary mismatch")
    seq = []
    for q in questions():
        text = (
            tok.apply_chat_template(
                [
                    {"role": "system", "content": data.panel.s.SYSTEM},
                    {"role": "user", "content": q.prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + "Response:"
        )
        ids = tok.encode(text, add_special_tokens=False)
        if ids[-2:] != [6566, 1058] or len(ids) > 3072 // BATCH:
            raise ValueError("Teacher prefill cannot fit in one batch")
        seq.append(ids)
    if len(set(map(tuple, seq))) != COUNT:
        raise ValueError("Teacher token collision")
    return seq


def path(index):
    if not 0 <= index < COUNT // BATCH:
        raise ValueError("Unexpected batch")
    return ROOT / f"part-{index:02d}.json"


def part(cfg, index, file=None):
    p = path(index)
    group = questions()[index * BATCH : (index + 1) * BATCH]
    doc = t.j.c.load(
        file or p,
        {**cfg, "index": index, "batch_cases": digest([q.uid for q in group])},
    )
    trace = p.with_suffix(".bin")
    scores = doc["scores"]
    if (
        set(scores) != set(ARMS)
        or any(
            len(row) != BATCH or not all(map(math.isfinite, row))
            for row in scores.values()
        )
        or trace.stat().st_size != BATCH * len(SITES) * probe.D * 4
        or doc["states"] != checksum(trace)
        or not 0 < doc["seconds"] < 7200
        or len(doc["tokens"]) != 64
    ):
        raise ValueError("Invalid teacher contrast")
    return doc


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    out = {name: [] for name in ARMS}
    for index in range(COUNT // BATCH):
        group = part(cfg, index)
        for arm in ARMS:
            out[arm].extend(group["scores"][arm])
    if doc != [read(path(i))["digest"] for i in range(COUNT // BATCH)]:
        raise ValueError("Mismatched teacher batches")
    return out


def run():
    if READY.exists():
        return checked()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from teach_large import LargeTeacher

    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    engine = None
    stage = isolated(probe)
    stage.patch = patch
    for i in range(COUNT // BATCH):
        p = path(i)
        if p.exists():
            part(cfg, i)
            continue
        if engine is None:
            engine = LargeTeacher(context=512, memory_fraction=0.695, residuals=True)
            ids = encode(engine.tok)
        seq = ids[i * BATCH : (i + 1) * BATCH]
        start = monotonic()
        scores = {}
        values = None
        middle = ARMS[1:-1]
        for arm in (NATIVE, *(middle[::-1] if i % 2 else middle), RESTORE):
            scores[arm], values = stage.measure(engine, seq, arm, None, values)
        trace = p.with_suffix(".bin")
        trace.write_bytes(values.astype("<f4").tobytes())
        doc = {
            "seconds": monotonic() - start,
            "tokens": digest(seq),
            "states": checksum(trace),
            "scores": scores,
        }
        batch = questions()[i * BATCH : (i + 1) * BATCH]
        t.j.c.save(
            p,
            {**cfg, "index": i, "batch_cases": digest([q.uid for q in batch])},
            doc,
            lambda file, index=i: part(cfg, index, file),
        )
        print(
            "Verified 120B teacher exchanges",
            (i + 1) * BATCH,
            COUNT,
            "replay drift",
            probe.drift(scores[NATIVE], scores[RESTORE]),
            flush=True,
        )
    t.j.c.save(
        READY, cfg, [read(path(i))["digest"] for i in range(COUNT // BATCH)], checked
    )


def job():
    from campaign import Work

    return Work(
        "premise-donor-teacher",
        READY,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (data.READY, probe.DONE),
    )


if __name__ == "__main__":
    run()
