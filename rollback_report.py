"""Paired outcomes after removing one query and value update at inference time."""

import math
from statistics import mean

from condition_report import interval
from followups import row
from relay_depth import STUDY
from relay_report import depth_scores
from relay_study import check, path
from route_rollback import DONE, LOCK, REP, STAGES, TEST, meta, name, select
from skills_probe import digest
from width_study import read

TITLES = {
    "base": "Starting student",
    "mapped": "Fitted student",
    "selected": "Selected",
    "weak": "Near zero",
    "random": "Random",
}


def compare(candidate, reference):
    n = STUDY[TEST][1]
    if not (candidate | reference) <= {(i, j) for i in range(n) for j in range(3)}:
        raise ValueError("Unpaired starting letters")
    differences = [
        100 * sum(((i, j) in candidate) - ((i, j) in reference) for j in range(3)) / 3
        for i in range(n)
    ]
    return (
        len(candidate - reference),
        len(reference - candidate),
        f"{mean(differences):+.2f}",
        interval(differences),
    )


def validate(frozen, final):
    spec = meta()
    if frozen["spec"] != spec or frozen["arms"] != select(
        spec["layers"], frozen["map"]
    ):
        raise ValueError("Changed discovery or controls")
    identities = final["models"]
    if (
        final["selection"] != digest(frozen)
        or set(identities) != set(TITLES)
        or len(set(identities.values())) != len(TITLES)
        or any(identities[arm] != fp for arm, fp in spec["sources"].items())
        or set(final["rep"]) != {str(i) for i in frozen["arms"].values()}
    ):
        raise ValueError("Unmatched rollback")
    for block in final["rep"].values():
        if len(block) != STUDY[REP][1] or any(
            len(r) != len(STAGES) or not all(map(math.isfinite, r)) for r in block
        ):
            raise ValueError("Incomplete replication")
    return identities


def report():
    out = [
        "### Can a single weight change recover the fifth step?",
        "",
        "We reverse one pair of query and value updates in the 2.45B fit. The [protocol](ACTIVATIONS.md#does-restoring-one-projection-pair-rescue-the-unseen-stopping-point) ranks six layers by how much the original projection outputs help step five, penalizing harm at the other three depths. Selection uses 12 new table sets, replication 16 and generation another 32. The new tables have no teacher measurement.",
        "",
    ]
    if not DONE.is_file():
        return out + [
            "Results are pending verification of the weight changes and rollback.",
            "",
        ]
    frozen = read(LOCK)
    final = read(DONE)
    identities = validate(frozen, final)
    intervention = []
    picked = {str(i): TITLES[arm] for arm, i in frozen["arms"].items()}
    for tag, values in [
        ("Discovery", frozen["map"]),
        ("Replication", final["rep"]),
    ]:
        for i, block in values.items():
            columns = list(zip(*block, strict=True))
            a, b, c, d = map(mean, columns)
            objective = c + sum(min(0, x) for x in (a, b, d))
            intervention.append(
                row(
                    picked.get(i, "Unselected"),
                    i,
                    tag,
                    *(f"{v:+.2f}" for v in (a, b, c, d, objective)),
                    interval(columns[2]),
                )
            )
    scores = {}
    generated = []
    for arm, title in TITLES.items():
        f = path(name(arm), TEST, "direct")
        rows = check(read(f), identities[arm], TEST, "direct")
        data = depth_scores(rows, TEST)
        scores[arm] = data
        correct = [data[k][0] for k in STAGES]
        generated.append(
            row(
                title,
                *(len(s) for s in correct),
                sum(map(len, correct)),
                len(set.intersection(*correct)),
                *(len(data[k][1]) for k in STAGES),
            )
        )
    changes = []
    for a, b in [
        ("mapped", "base"),
        ("selected", "mapped"),
        ("weak", "mapped"),
        ("random", "mapped"),
        ("selected", "weak"),
        ("selected", "random"),
    ]:
        for step in STAGES:
            x, y = scores[a][step], scores[b][step]
            changes.append(
                row(
                    TITLES[a],
                    TITLES[b],
                    step,
                    *compare(x[0], y[0]),
                    len(x[1] - y[1]),
                    len(y[1] - x[1]),
                )
            )
    return out + [
        "A positive change raises the correct letter relative to its strongest competitor in the whole vocabulary. Entries are mean logit changes relative to the fitted student. On all replication prompts the two restored weight matrices reproduced the activation intervention exactly. We checked the unmodified outputs and both original model fingerprints after rollback.",
        "",
        "Score adds the mean change at step five to all negative mean changes at the other depths. Only discovery determined the ranking. The three selected layers are also shown on replication.",
        "",
        "| Selection | Layer | Panel | Two | Four | Five | Six | Score | Five, 95% interval |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
        *intervention,
        "",
        "Each model answers freely using one pass. Each depth has 96 questions. Total is out of 384. All four requires four correct stops for the same start. Each Sets column requires every start correct for that depth, out of 32. The weight swaps run in memory at the original model size.",
        "",
        "| Student | Two | Four | Five | Six | Total | All four | Sets at two | Sets at four | Sets at five | Sets at six |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *generated,
        "",
        "Gained and lost compare individual decisions in X with Y. Set counts compare all three starts. Intervals use 2,000 paired resamples of whole sets. These comparisons are exploratory.",
        "",
        "| X | Y | Steps | Gained | Lost | Change (pp) | 95% interval | Sets gained | Sets lost |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
        *changes,
        "",
    ]
