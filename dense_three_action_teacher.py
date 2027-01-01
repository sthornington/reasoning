"""Measure how a frozen 120B teacher changes its next tool choice with evidence."""

import math
import os
from functools import cache
from pathlib import Path
from time import monotonic

import dense_three_action_cross as cross
import dense_three_donor as donor
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
probe, data, t = donor.probe, cross.fit.e.data, cross.t
ROOT = cross.ROOT / "teacher"
READY = ROOT / "teacher.json"
BATCH = 10
GROUPS = data.N // BATCH
PAIRS = ((0, 3), (1, 4), (2, 5), (6, 7), (8, 9))
INDEX = tuple(i for pair in PAIRS for i in pair)
IDS = (19267, 1488, *probe.IDS)
EARLY, LATE = "43", "65"
BASE, SHAM, RESET = donor.NATIVE, donor.SHUFFLE, donor.RESTORE
ARMS = (BASE, EARLY, LATE, SHAM, RESET)
SEED = 419803


@cache
def questions():
    cases = list(data.examples(data.checked()["names"]))[: data.N]
    if (
        len(cases) != 960
        or len({q["user"] for q in cases}) != data.N
        or any(
            q["index"] >= data.TRAIN or q["domain"] or q["state"] != i % BATCH
            for i, q in enumerate(cases)
        )
    ):
        raise ValueError("Expected only development subjects")
    out = []
    for i in range(0, data.N, BATCH):
        group = cases[i : i + BATCH]
        if len({q["user"].splitlines()[0] for q in group}) != 1:
            raise ValueError("Changed question while varying evidence")
        out.append([group[j] for j in INDEX])
    return out


def config():
    return {
        "script": checksum(SCRIPT),
        "source": checksum(donor.SCRIPT),
        "workers": {
            k: checksum(Path(k + ".py"))
            for k in (
                "dense_super",
                "dense_super_worker",
                "dense_super_tap",
                "gb10_worker",
                "infer",
                "teach_large",
                "dense_three_span",
            )
        },
        "model": probe.d.live.model_id(probe.d.TEACHER),
        "development": read(data.READY)["digest"],
        "inputs": digest(questions()),
        "pairs": [list(p) for p in PAIRS],
        "seed": SEED,
        "arms": list(ARMS),
        "ids": list(IDS),
        "context": 512,
        "thinking": False,
    }


def encode(tok, group):
    if [
        tok.encode("Response: " + word, add_special_tokens=False)
        for word in ("FACT", "WEB", "YES", "NO")
    ] != [
        [6566, 1058, IDS[0], 4061],
        [6566, 1058, IDS[1], 34112],
        [6566, 1058, IDS[2]],
        [6566, 1058, IDS[3]],
    ]:
        raise ValueError("Changed action vocabulary")
    seq = []
    for q in group:
        text = (
            tok.apply_chat_template(
                [
                    {"role": "system", "content": q["system"]},
                    {"role": "user", "content": q["user"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + "Response:"
        )
        ids = tok.encode(text, add_special_tokens=False)
        if ids[-2:] != [6566, 1058] or len(ids) >= 512:
            raise ValueError("Unexpected response cue")
        seq.append(ids)
    if len(set(map(tuple, seq))) != BATCH or sum(map(len, seq)) > 3072:
        raise ValueError("Expected a single unsplit prefill")
    return seq


@cache
def operator():
    z = isolated(donor)
    z.BATCH, z.SEED = BATCH, SEED
    if str(z.SITE) != LATE:
        raise ValueError("Wrong permutation control")
    return z


def measure(model, seq, arm, values):
    import numpy as np
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0, max_tokens=1, logprob_token_ids=list(IDS), logprobs=len(IDS)
    )
    if arm != RESET:
        site, delta = (-1, b"") if arm == BASE else operator().patch(values, arm)
        if model.collective_rpc(
            "begin_residual_measurement", args=(seq, site, delta)
        ) != [True]:
            raise ValueError("Expected one teacher worker")
    outputs = model.generate(
        [{"prompt_token_ids": s} for s in seq], params, use_tqdm=False
    )
    if arm != RESET:
        (raw,) = model.collective_rpc("finish_residual_measurement")
        if arm == BASE:
            values = np.frombuffer(raw, dtype="<f4").reshape(
                BATCH, len(probe.LAYERS), probe.D
            )
        elif raw:
            raise ValueError("Unexpected extra trace")
    rows = []
    for expected, result in zip(seq, outputs, strict=True):
        if (
            list(result.prompt_token_ids) != expected
            or len(result.outputs) != 1
            or len(result.outputs[0].token_ids) != 1
        ):
            raise ValueError("Mismatched first-step evaluation")
        v = result.outputs[0]
        rows.append(
            [int(v.token_ids[0]), *(float(v.logprobs[0][k].logprob) for k in IDS)]
        )
    return rows, values


def path(i):
    if not 0 <= i < GROUPS:
        raise ValueError("Unknown question")
    return ROOT / f"query-{i:02d}.json"


def part(cfg, i, file=None):
    p = path(i)
    doc = t.j.c.load(file or p, {**cfg, "group": i})
    trace = p.with_suffix(".bin")
    if (
        set(doc["rows"]) != set(ARMS)
        or len(doc["tokens"]) != 64
        or not 0 < doc["seconds"] < 7200
        or trace.stat().st_size != BATCH * len(probe.LAYERS) * probe.D * 4
        or checksum(trace) != doc["trace"]
    ):
        raise ValueError("Unverified action capture")
    for rows in doc["rows"].values():
        if len(rows) != BATCH or any(
            len(r) != 5
            or type(r[0]) is not int
            or not 0 <= r[0] < 131072
            or not all(math.isfinite(v) and v < 0.001 for v in r[1:])
            for r in rows
        ):
            raise ValueError("Missing teacher probabilities")
    return doc["rows"]


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    out = {arm: [] for arm in ARMS}
    for i in range(GROUPS):
        values = part(cfg, i)
        for arm in ARMS:
            out[arm].extend(values[arm][INDEX.index(j)] for j in range(BATCH))
    if doc != [read(path(i))["digest"] for i in range(GROUPS)]:
        raise ValueError("Teacher groups changed")
    return out


def run():
    if READY.exists():
        return checked()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from teach_large import LargeTeacher

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    engine = None
    for i, group in enumerate(questions()):
        p = path(i)
        if p.exists():
            part(cfg, i)
            continue
        if engine is None:
            engine = LargeTeacher(context=512, memory_fraction=0.695, residuals=True)
        seq = encode(engine.tok, group)
        start = monotonic()
        rows = {}
        values = None
        mid = ARMS[1:-1]
        for arm in (BASE, *(mid[::-1] if i % 2 else mid), RESET):
            rows[arm], values = measure(engine.model, seq, arm, values)
        trace = p.with_suffix(".bin")
        trace.write_bytes(values.astype("<f4").tobytes())
        doc = {
            "rows": rows,
            "seconds": monotonic() - start,
            "tokens": digest(seq),
            "trace": checksum(trace),
        }
        t.j.c.save(
            p, {**cfg, "group": i}, doc, lambda file, index=i: part(cfg, index, file)
        )
        print("Verified evidence exchange", i + 1, GROUPS, flush=True)
    t.j.c.save(READY, cfg, [read(path(i))["digest"] for i in range(GROUPS)], checked)


def job():
    from campaign import Work

    return Work(
        "tool-action-teacher",
        READY,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (data.READY, donor.READY),
    )


if __name__ == "__main__":
    run()
