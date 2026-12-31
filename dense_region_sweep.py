"""Measure every joint ablation of five matched regions and the final readout."""

import math
import random
import sys
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
from statistics import fmean

import dense_pair_sweep as source
from binding_portable import checksum
from skills_probe import digest
from width_study import read

plan = source.plan
ROOT = source.instrument.ROOT / "regions"
FIT, CHECKS, GUARD = source.FIT, source.CHECKS, source.GUARD
STAGES = (FIT, *CHECKS, GUARD)
BUDGETS = (23, 16)
EVEN, JOINT, REVERSE, ALONE, WIDE, RANDOM = RULES = (
    "uniform",
    "joint",
    "reverse",
    "isolated",
    "wide-last",
    "random",
)
SCRIPT = "dense_region_sweep.py"
SEED = 743197
N = 5


def regions():
    adapted, other = plan.a.PARTS
    groups = tuple(
        tuple(sorted((*adapted[3 * i : 3 * i + 3], *other[2 * i : 2 * i + 2])))
        for i in range(N)
    )
    if sorted(j for g in groups for j in g) != list(range(25)) or any(
        len(g) != 5 or len(set(g).intersection(adapted)) != 3 for g in groups
    ):
        raise ValueError("Unmatched regional costs")
    return groups


def marginal(loss):
    if len(loss) != 32 or not all(math.isfinite(v) for v in loss):
        raise ValueError("Incomplete joint interventions")
    out = []
    for i in range(N):
        flag = 1 << i
        # Each predecessor count is equally likely, then each subset of that size.
        out.append(
            math.fsum(
                (loss[j | flag] - loss[j]) / (N * math.comb(N - 1, j.bit_count()))
                for j in range(32)
                if not j & flag
            )
        )
    if not math.isclose(sum(out), loss[-1] - loss[0], rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError("Incomplete attribution")
    return out


def choice(costs):
    if len(costs) != 3 or any(
        len(r) != N or not all(map(math.isfinite, r)) for r in costs
    ):
        raise ValueError("Need three comparable outcomes")
    # Average ranks for equal costs. Larger ranks benefit more from protection.
    ranks = [[sum((a > b) + 0.5 * (a == b) for b in row) for a in row] for row in costs]

    def key(option):
        deltas = [sum(x * y for x, y in zip(option, r, strict=True)) for r in ranks]
        return min(deltas), sum(deltas), option

    return list(max(set(permutations((1, 1, 0, -1, -1))), key=key))


def allocation(losses):
    if len(losses) != 64 or any(len(v) != 3 for v in losses):
        raise ValueError("Missing intervention")
    views = list(zip(*losses, strict=True))
    costs = {
        JOINT: [marginal(y[32:]) for y in views],
        WIDE: [marginal(y[:32]) for y in views],
        ALONE: [[y[1 << i] - y[0] for i in range(N)] for y in views],
    }
    rules = {key: choice(values) for key, values in costs.items()}
    rules.update(
        {
            EVEN: [0] * N,
            REVERSE: [-v for v in rules[JOINT]],
            RANDOM: random.Random(SEED).sample([-1, -1, 0, 1, 1], N),
        }
    )
    return {"costs": costs, "rules": rules}


def widths(budget, signs):
    if budget not in BUDGETS or sorted(signs) not in ([0] * N, [-1, -1, 0, 1, 1]):
        raise ValueError("Bad assignment")
    delta = 10 if budget == 23 else 6
    result = [budget] * 26
    for sign, layers in zip(signs, regions(), strict=True):
        for i in layers:
            result[i] += sign * delta
    if result[-1] != budget or any(
        sum(result[i] - budget for i in part) for part in plan.a.PARTS
    ):
        raise ValueError("Changed base or adapter budget")
    return result


def encode(profile, sizes):
    mask = []
    for p, width in zip(profile, sizes, strict=True):
        value = 0 if width == 33 else source.off(p[width][2])
        if value < 0 or value.bit_count() != 33 - width:
            raise ValueError("Wrong surviving group count")
        mask.append(value)
    return mask


def masks(profile, rules=None):
    if rules is None:
        cuts = []
        for pattern in range(64):
            sizes = [33] * 26
            for j, layers in enumerate((*regions(), (25,))):
                if pattern & (1 << j):
                    for i in layers:
                        sizes[i] = 23
            cuts.append(encode(profile, sizes))
        if len(set(map(tuple, cuts))) != 64:
            raise ValueError("Repeated region pattern")
        return [*cuts, cuts[31], cuts[32], cuts[63], cuts[0]]
    cuts = [source.UNMASKED]
    for budget, key in product(BUDGETS, RULES):
        cuts.append(encode(profile, widths(budget, rules[key])))
    return [*cuts, cuts[1], cuts[2], cuts[-1], cuts[0]]


def gap(row):
    if not row or len(row) % 8:
        raise ValueError("Incomplete matched histories")
    z = [v[2] for v in row]
    return [
        (z[j + 4] - z[j]) * (-1 if j % 2 else 1) for j in range(len(z)) if j % 8 < 4
    ]


def costs(rows):
    ref = gap(rows[0][:64])
    return [
        [
            fmean(abs(x - y) for x, y in zip(gap(r[:64]), ref, strict=True)),
            fmean(v[1] for v in r[64:88]),
            fmean(v[1] for v in r[88:112]),
        ]
        for r in rows
    ]


def analyze(stage, bits, n, rows):
    expected = 112 if stage == FIT else 96
    if n != expected or stage not in STAGES:
        raise ValueError("Different prompt panel")
    if stage != FIT:
        return source.analyze(stage, bits, n, rows)
    # Validate lengths, scores, repeated masks and the original-model replay
    # before separating the three fitting panels. Discard the generic metrics.
    source.analyze(CHECKS[0], bits, n, rows)
    loss = costs(rows[:64])
    return {"loss": loss, **allocation(loss)}


def marker(stage):
    if stage not in STAGES:
        raise ValueError("Unrecognized stage")
    return ROOT / (stage + ".json")


def setup(stage):
    prompts = source.inputs(stage)
    if stage == FIT:
        prompts = [*prompts, *plan.prompts(False)]
        if len({tuple(p) for p in prompts}) != 112:
            raise ValueError("Overlapping fits")
        rules = None
    else:
        rules = checked(FIT)["rules"]
        if set(map(tuple, prompts)) & set(
            map(tuple, [*source.inputs(FIT), *plan.prompts(False)])
        ):
            raise ValueError("Fitting overlap")
    bits = masks(plan.profiles(), rules)
    info, paths = source.files()
    cfg = {
        "code": checksum(Path(__file__)),
        "runner": checksum(Path(source.__file__)),
        "native": source.native.built(),
        "parent": [info[k] for k in ("model", "adapter")],
        "inputs": digest(prompts),
        "gates": digest(bits),
        "stage": stage,
        "fit": read(marker(FIT))["digest"] if stage != FIT else None,
    }
    return cfg, prompts, bits, paths


@lru_cache(maxsize=1)
def controller():
    study = source.cap.parent.isolated(source)
    study.marker, study.setup, study.analyze = marker, setup, analyze
    return study


def checked(stage):
    return controller().checked(stage)


def jobs():
    from campaign import Work

    for stage, ready in zip(
        STAGES,
        (
            source.cap.cases.READY,
            source.parcels.prior.READY,
            source.parcels.READY,
            plan.turns.READY,
        ),
        strict=True,
    ):
        needs = [
            source.native.BUILD,
            ready,
            plan.turns.READY,
            plan.a.g.DONE,
            source.cap.stage(source.cap.WIDE).marker(source.cap.WIDE),
        ]
        if stage != FIT:
            needs.append(marker(FIT))
        yield Work(
            "region-cost-" + stage,
            marker(stage),
            (*source.study.base.t.d.CMD[:-1], SCRIPT, stage),
            tuple(dict.fromkeys(needs)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        controller().run(sys.argv[1])
