"""Compare local rescue with damage to the intact donor, then move groups at fixed cost."""

import math
import random
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from statistics import fmean

import dense_pair_native as instrument
import dense_parcel_check as parcels
import dense_rebalance_pack as allocations
from binding_portable import checksum
from skills_probe import digest
from width_study import read

native, cap = instrument.runner, instrument.cap
study, plan = allocations.study, allocations.plan
YES, NO = cap.cases.n.YES, cap.cases.n.NO
LAYERS, STEP = 26, 3
FIT = "training"
CHECKS = ("exhibits", "parcels")
GUARD = "reasoning-tools"
BASE, LOCAL, INVERSE, ISOLATED, KL, RANDOM = RULES = (
    "original",
    "local",
    "reverse",
    "isolated",
    "kl",
    "random",
)
SEED = 629204
SCRIPT = "dense_pair_sweep.py"
UNMASKED = [0] * LAYERS


def marker(stage):
    if stage not in (FIT, *CHECKS, GUARD):
        raise ValueError("Unexpected panel")
    return instrument.ROOT / (stage + ".json")


def inputs(stage):
    marker(stage)
    if stage == GUARD:
        prompts = plan.prompts(True)
        if set(map(tuple, prompts)) & set(map(tuple, inputs(FIT))):
            raise ValueError("Overlapping evaluation and fitting histories")
        return prompts
    if stage == FIT:
        examples = cap.cases.training()
        encoded = cap.cases.checked()
        n = 8
    else:
        module = parcels if stage == CHECKS[1] else parcels.prior
        examples = list(module.cases())
        encoded = [p for p, _ in module.checked()]
        n = 12
    rows = [
        (q, p)
        for q, p in zip(examples, encoded, strict=True)
        if q["form"] == cap.cases.CARD and abs(q["step"]) == 1
    ]
    for (q, _), key in zip(
        rows, product(range(n), (-1, 1), (-2, 2), (True, False)), strict=True
    ):
        if parcels.prior.key(q) != key or (q["gold"] == "YES") != (
            key[3] == (key[1] > 0)
        ):
            raise ValueError("Wrong comparison")
    return [p for _, p in rows]


def measure(seq):
    # Every eight rows vary value, unrelated value and question, in that order.
    if not seq or len(seq) % 8:
        raise ValueError("Unpaired prompts")
    signed = []
    hit = []
    pairs = []
    flips = 0
    for offset in range(0, len(seq), 8):
        group = seq[offset : offset + 8]
        signs = [-1, 1, -1, 1, 1, -1, 1, -1]
        margins = [s * v[2] for s, v in zip(signs, group, strict=True)]
        winners = [v[0] for v in group]
        good = [
            w == (YES if s > 0 else NO) for w, s in zip(winners, signs, strict=True)
        ]
        hit.extend(good)
        for i in range(4):
            if good[i] and good[i + 4]:
                pairs.append(offset // 2 + i)
        for i in (0, 1, 4, 5):
            signed.append(min(margins[i], margins[i + 2]))
            flips += {winners[i], winners[i + 2]} == {YES, NO}
    return {
        "worst": fmean(signed),
        "kl": fmean(v[1] for v in seq),
        "right": sum(hit),
        "pairs": pairs,
        "flips": flips,
        "other": sum(v[0] not in (YES, NO) for v in seq),
    }


def differentials(values):
    if len(values) != 2 + 3 * LAYERS + 4:
        raise ValueError("Wrong sweep")
    wide, base = values[:2]
    scores = []
    for i in range(LAYERS):
        up, down, alone = values[2 + 3 * i : 5 + 3 * i]
        scores.append(
            {
                LOCAL: (up["worst"] - down["worst"]) / 2,
                ISOLATED: wide["worst"] - alone["worst"],
                KL: (down["kl"] - up["kl"]) / 2,
                "rescue": up["worst"] - base["worst"],
                "damage": base["worst"] - down["worst"],
            }
        )
    return scores


def trading(scores):
    if len(scores) != LAYERS:
        raise ValueError("Incomplete layer scores")
    rng = random.Random(SEED)
    noise = [rng.random() for _ in scores]
    changes = {BASE: [0] * LAYERS}
    for method in (LOCAL, ISOLATED, KL, RANDOM):
        values = noise if method == RANDOM else [v[method] for v in scores]
        trade = [0] * LAYERS
        for indices in plan.a.PARTS:
            order = sorted(
                (i for i in indices if i != 25), key=lambda i: (values[i], i)
            )
            for i in order[:2]:
                trade[i] = -STEP
            for i in order[-2:]:
                trade[i] = STEP
        changes[method] = trade
    changes[INVERSE] = [-v for v in changes[LOCAL]]
    return changes


def widths():
    src = study.checked(23, study.FIT)["plan"]["widths"]
    return {key: src[key] for key in (plan.GUIDED, plan.PEAK)}


def off(ids):
    return (1 << 33) - 1 - sum(1 << i for i in ids)


def exploration(profile, base):
    initial = [off(p[n][2]) for p, n in zip(profile, base, strict=True)]
    masks = [UNMASKED, initial]
    for i, n in enumerate(base):
        up, down, alone = initial.copy(), initial.copy(), UNMASKED.copy()
        up[i] = off(profile[i][n + STEP][2])
        down[i] = off(profile[i][n - STEP][2])
        alone[i] = initial[i] ^ up[i]
        if (
            alone[i].bit_count() != STEP
            or (initial[i] ^ down[i]).bit_count() != STEP
            or (up[i] & initial[i]) != up[i]
            or (down[i] & initial[i]) != initial[i]
        ):
            raise ValueError("Unmatched gate groups")
        masks.extend((up, down, alone))
    return [*masks, *masks[2:5], UNMASKED]


def transfers(profile, layouts, trades):
    masks = [UNMASKED]
    for key in (plan.GUIDED, plan.PEAK):
        base = layouts[key]
        for rule in RULES:
            delta = trades[rule]
            if delta[25] or any(sum(delta[i] for i in part) for part in plan.a.PARTS):
                raise ValueError("Adapter count changed")
            width = [n + d for n, d in zip(base, delta, strict=True)]
            layout = plan.physical(23, width, profile)
            masks.append([off(ids) for ids in layout["keep"]])
    return [*masks, *masks[1:4], UNMASKED]


def files():
    return cap.stage(cap.WIDE).prior.pack.verify(cap.WIDE)


def setup(stage):
    xs = inputs(stage)
    layer_widths = widths()
    profile = plan.profiles()
    if stage == FIT:
        bits = exploration(profile, layer_widths[plan.GUIDED])
    else:
        train = checked(FIT)
        bits = transfers(profile, layer_widths, train["trades"])
    meta, paths = files()
    cfg = {
        "code": checksum(Path(__file__)),
        "native": native.built(),
        "parent": [meta[k] for k in ("model", "adapter")],
        "mask": digest(bits),
        "prompt": digest(xs),
        "stage": stage,
        "fit": read(marker(FIT))["digest"] if stage != FIT else None,
        "layout": read(study.marker(23, study.FIT))["digest"],
    }
    return cfg, xs, bits, paths


def parse(text):
    lines = text.splitlines()
    if not lines or lines[-1] != "VERIFIED":
        raise ValueError("Missing final confirmation")
    result = []
    for i, line in enumerate(lines[:-1]):
        name, index, *values = line.split()
        if name != "RESULT" or int(index) != i:
            raise ValueError("Misordered mask")
        result.append(
            [
                [int(w), float(d), float(m)]
                for w, d, m in zip(values[::3], values[1::3], values[2::3], strict=True)
            ]
        )
    return result


def analyze(stage, bits, n, rows):
    if (
        len(rows) != len(bits)
        or any(len(row) != n for row in rows)
        or any(
            type(w) is not int
            or not 0 <= w < 131072
            or not 0 <= d < math.inf
            or not math.isfinite(m)
            for row in rows
            for w, d, m in row
        )
    ):
        raise ValueError("Wrong sample")
    seen = {}
    for mask, row in zip(bits, rows, strict=True):
        if tuple(mask) in seen and seen[tuple(mask)] != row:
            raise ValueError("Replay changed")
        seen[tuple(mask)] = row
    if any(d != 0 for _, d, _ in rows[0]) or rows[-1] != rows[0]:
        raise ValueError("Unsuccessful restore")
    if stage == GUARD:
        if n != 96:
            raise ValueError("Unexpected transfer panel")

        def guard(values):
            same = [int(x[0] == y[0]) for x, y in zip(values, rows[0], strict=True)]
            means = [
                fmean(val[1] for val in values[a:b])
                for a, b in ((0, 16), (16, 32), (32, 48), (48, 96))
            ]
            return [sum(same[:48]), sum(same[48:]), *means]

        return {"metrics": list(map(guard, rows))}
    metrics = list(map(measure, rows))
    values = {"metrics": metrics}
    if stage == FIT:
        scores = differentials(metrics)
        values.update(scores=scores, trades=trading(scores))
    return values


def checked(stage, path=None):
    cfg, xs, bits, _ = setup(stage)
    doc = study.c.load(path or marker(stage), cfg)
    result = analyze(stage, bits, len(xs), doc["observations"])
    if not 0 < doc["seconds"] < 1e5 or any(doc[key] != v for key, v in result.items()):
        raise ValueError("Different score or selection")
    return doc


def run(stage):
    dst = marker(stage)
    if dst.exists():
        return checked(stage)
    cfg, xs, bits, paths = setup(stage)

    def line(items):
        return " ".join(map(str, items)) + "\n"

    payload = (
        line([len(xs)])
        + "".join(line([len(p), *p]) for p in xs)
        + line([len(bits)])
        + "".join(map(line, bits))
    )
    log = dst.with_suffix(".log")
    start = time.perf_counter()
    with log.open("w") as err:
        proc = subprocess.run(
            [native.EXE, *paths],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            check=True,
            env=native.e.m.p.env(),
        )
    elapsed = time.perf_counter() - start
    if (
        "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace")
        or paths != files()[1]
    ):
        raise ValueError("Changed execution")
    rows = parse(proc.stdout)
    data = analyze(stage, bits, len(xs), rows)
    study.c.save(
        dst,
        cfg,
        {**data, "observations": rows, "seconds": elapsed},
        lambda p: checked(stage, p),
    )
    print(
        "Verified mask experiment",
        stage,
        len(rows),
        len(xs),
        round(elapsed, 2),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield instrument.job()
    for stage, ready in zip(
        (FIT, *CHECKS, GUARD),
        (cap.cases.READY, parcels.prior.READY, parcels.READY, plan.turns.READY),
        strict=True,
    ):
        requires = (
            native.BUILD,
            ready,
            study.marker(23, study.FIT),
            cap.stage(cap.WIDE).marker(cap.WIDE),
        )
        if stage != FIT:
            requires += (marker(FIT),)
        yield Work(
            "pair-margin-" + stage,
            marker(stage),
            (*study.base.t.d.CMD[:-1], SCRIPT, stage),
            requires,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
