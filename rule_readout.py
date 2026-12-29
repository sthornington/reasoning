"""Cross-panel probes for membership, clue roles and answer selection."""

import math

import rule_boundary_report as trace
from inquiry import write
from skills_probe import digest
from width_study import read

r = trace.r
ROOT = r.ROOT / "readout"
DONE = ROOT / "check.json"
FOLDS = {
    "Development": ["Replication"],
    "Replication": ["Development"],
    "Fifth": ["Development", "Replication"],
}
STAGES = ("empty", "after")
HEADS = ("products", "roles", "direct")
POOLS = ("two", "four", "twelve", "predicted")
RIDGE = r.b.a.RIDGE


def job():
    from campaign import Work

    return Work(
        "rule-readout",
        DONE,
        ("./torch-run", "rule_readout.py"),
        tuple(r.marker(k) for k in FOLDS),
    )


def config():
    import rule_family_stats as groups

    sources = {}
    seen = set()
    with r.trial.mix.source_snapshot():
        for panel, train in FOLDS.items():
            if panel in train or "Fifth" in train:
                raise ValueError("Test group leaked")
            bench = r.PANELS[panel]
            names = {
                frozenset(r.b.m.edit.f.names.roles(q.prompt)) for q in bench.questions()
            }
            if seen & names or len(groups.families(bench)) != len(names):
                raise ValueError("Overlapping groups")
            seen |= names
            data = r.checked(panel)
            meta = read(r.marker(panel))["config"]
            sources[panel] = [digest(data), meta["teacher"], meta["prompts"]]
    return {
        "version": 1,
        "folds": FOLDS,
        "ridge": RIDGE,
        "scores": sources,
        "heads": list(HEADS),
        "pools": list(POOLS),
    }


def labels(choices):
    import numpy as np

    if (
        not choices
        or len(choices) % 2
        or any(
            len(set(v)) != 4
            or min(v) < 0
            or max(v) >= 12
            or v[:2] != choices[i ^ 1][:2][::-1]
            or set(v) != set(choices[i ^ 1])
            for i, v in enumerate(choices)
        )
    ):
        raise ValueError("Broken reversal")
    one = np.eye(12)[np.asarray(choices)]
    roles = (one[:, 0] - one[:, 1]) * np.tile([1, -1], len(choices) // 2)[:, None]
    return np.column_stack([one.sum(1), roles, one[:, 0]])


def regress(train, targets, test):
    import numpy as np

    if (
        train.ndim != 2
        or test.ndim != 2
        or train.shape[1] != test.shape[1]
        or targets.shape != (len(train), 36)
    ):
        raise ValueError("Malformed readout")
    mean = train.mean(0)
    mu = targets.mean(0)
    x = train - mean
    gram = x @ x.T
    penalty = RIDGE * gram.diagonal().mean()
    if not 0 < penalty < math.inf:
        raise ValueError("No variance")
    gram += penalty * np.eye(len(gram))
    scores = ((test - mean) @ x.T) @ np.linalg.solve(gram, targets - mu) + mu
    if not np.isfinite(scores).all():
        raise ValueError("Invalid readout")
    return np.split(scores, 3, axis=1)


def choose(scores, people, choices):

    if scores.shape != people.shape or scores.shape != (len(choices), 12):
        raise ValueError("Different candidate sets")
    out = {k: [] for k in POOLS}
    for i, (target, other, c, d) in enumerate(choices):
        for name, pool in zip(
            POOLS,
            (
                [target, other],
                [target, other, c, d],
                range(12),
                people[i].argsort()[-4:],
            ),
            strict=True,
        ):
            out[name].append(
                bool(
                    target in pool
                    and scores[i, target]
                    > max(scores[i, j] for j in pool if j != target)
                )
            )
    return out


def evaluate(x, train, clues, panel, stage, teacher, generated):
    import numpy as np

    features, gate, up = x[panel, stage]
    design = np.vstack([x[p, stage][0] for p in train])
    truth = np.vstack([labels(clues[p]) for p in train])
    people, roles, answers = regress(design, truth, features)
    predicted = people.argsort(axis=1)[:, -4:]
    mentions = [
        len(set(v) & set(w)) for v, w in zip(clues[panel], predicted, strict=True)
    ]
    z = (gate[:, :12] - gate[:, 12:]).sum(1)
    product = gate * up / (1 + np.exp(-gate))
    scores = (product[:, :12] - product[:, 12:], roles * np.sign(z)[:, None], answers)
    out = {"mentions": [sum(mentions), mentions.count(4)], "outcomes": {}}
    for key, values in zip(HEADS, scores, strict=True):
        out["outcomes"][key] = {}
        for pool, ok in choose(values, people, clues[panel]).items():
            solved = {i // 2 for i in range(0, len(ok), 2) if ok[i] and ok[i + 1]}
            out["outcomes"][key][pool] = [
                sum(ok),
                len(solved),
                len(solved & teacher),
                len(solved & generated),
            ]
    return out


def validate(data, cfg):
    if set(data) != set(FOLDS):
        raise ValueError("Incomplete probes")
    for panel, stages in data.items():
        if set(stages) != set(STAGES):
            raise ValueError("Missing stage")
        for row in stages.values():
            n, full = row["mentions"]
            if (
                not 0 <= full <= 144
                or not 4 * full <= n <= full + 3 * 144
                or set(row["outcomes"]) != set(HEADS)
            ):
                raise ValueError("Invalid membership scores")
            for results in row["outcomes"].values():
                if set(results) != set(POOLS):
                    raise ValueError("Missing comparison")
                for replies, pairs, kept, shared in results.values():
                    if (
                        not 0 <= pairs <= 72
                        or not 2 * pairs <= replies <= 72 + pairs
                        or not 0 <= kept <= min(pairs, len(cfg["scores"][panel][1]))
                        or not 0 <= shared <= pairs
                    ):
                        raise ValueError("Inconsistent readout")
                for i in range(4):
                    if (
                        not results["two"][i]
                        >= results["four"][i]
                        >= results["twelve"][i]
                    ):
                        raise ValueError("Invalid candidate restriction")


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed probes")
    validate(doc["data"], cfg)
    return doc["data"]


def run():
    import numpy as np

    cfg = config()
    x = {}
    clues = {}
    for panel in FOLDS:
        clues[panel] = r.b.m.identities(r.PANELS[panel].questions())
        labels(clues[panel])
        for stage, items in trace.activations(panel).items():
            x[panel, stage] = tuple(np.stack(v).astype(np.float64) for v in items)
    data = {}
    for panel, train in FOLDS.items():
        doc = read(r.marker(panel))
        teacher = set(cfg["scores"][panel][1])
        data[panel] = {}
        for stage in STAGES:
            real = trace.PAIRS(doc["data"]["results"][stage]["scores"])
            v = evaluate(x, train, clues, panel, stage, teacher, real)
            data[panel][stage] = v
            print(
                panel,
                stage,
                v["mentions"],
                {k: [v["outcomes"][k][p][1] for p in POOLS] for k in HEADS},
                flush=True,
            )
    validate(data, cfg)
    if cfg != config():
        raise ValueError("Probes changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


if __name__ == "__main__":
    run()
