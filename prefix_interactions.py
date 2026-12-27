"""Separate nonadditivity of the score from interactions in the model's logits."""

import math
from statistics import mean

import prefix_effect as p
from condition_report import interval
from followups import row
from host_snapshot import fingerprint
from inquiry import write
from rolling_tasks import KINDS, panel
from skills_probe import digest
from width_study import read

DONE = p.ROOT / "joint.json"
SEED = 976247


def fresh():
    cases = panel(SEED, "eval", dict.fromkeys(KINDS, 4))
    rows = [q for k in KINDS for q in [c for c in cases if c.domain == k][:8]]
    old = {q.prompt for split in p.SPLITS for q in p.questions(split)}
    if len(rows) != 32 or any(q.prompt in old for q in rows):
        raise ValueError("Repeated input")
    return rows


def spec():
    prior = p.validate(read(p.DONE))
    return {
        "mapping": prior["digest"],
        "layers": prior["sites"],
        "checkpoints": prior["spec"],
        "fresh": digest(fresh()),
        "version": 1,
    }


def combine(base, logits):
    if not logits:
        raise ValueError("No interventions")
    # Addition on logits preserves an irrelevant identity offset after softmax.
    return base + sum(x - base for x in logits)


def discrepancy(actual, predicted, valid):
    d = (actual.softmax(-1) - predicted.softmax(-1)).abs().sum(-1).mean(2) * 0.5
    return ((d * valid).sum(-1) / valid.sum(-1)).mean(-1).tolist()


def experiment(small, parent, batch, sets):
    import torch

    original = p.logits(small, batch)
    full = p.logits(parent, batch)
    reference = full.softmax(-1)
    masks = p.focus(reference, batch[1])

    def error(logits):
        return [v[0] for v in p.scores(logits.softmax(-1), reference, masks)]

    baseline = error(original)
    results = {}
    for name, sites in sets.items():
        outputs = []
        for i in sites:
            with p.intervention(small, parent, [i]):
                outputs.append(p.logits(small, batch))
        single = [error(x) for x in outputs]
        predicted = combine(original, outputs)
        with p.intervention(small, parent, sites):
            actual = p.logits(small, batch)
        with p.intervention(parent, small, sites):
            reverse = p.logits(parent, batch)
        results[name] = [
            [base, [scores[k] for scores in single], expected, observed, gap, damage]
            for k, (base, expected, observed, gap, damage) in enumerate(
                zip(
                    baseline,
                    error(predicted),
                    error(actual),
                    discrepancy(actual, predicted, masks[1]),
                    error(reverse),
                    strict=True,
                )
            )
        ]
    if not torch.equal(p.logits(small, batch), original) or not torch.equal(
        p.logits(parent, batch), full
    ):
        raise ValueError("Rollback failed")
    return results


def validate(record):
    data = record["data"]
    if (
        record["spec"] != spec()
        or digest(data) != record["digest"]
        or set(data) != set(p.SETS)
    ):
        raise ValueError("Changed experiment")
    for rows in data.values():
        if len(rows) != len(fresh()) // 2:
            raise ValueError("Missing pairs")
        for k, (base, single, predicted, actual, gap, reverse) in enumerate(rows):
            if (
                base != data["selected"][k][0]
                or len(single) != p.COUNT
                or not all(
                    math.isfinite(x) and 0 <= x <= 1.0001
                    for x in [base, *single, predicted, actual, gap, reverse]
                )
            ):
                raise ValueError("Invalid joint comparison")
    return data


def run():
    import torch

    cfg = spec()
    results = {k: [] for k in p.SETS}
    with torch.inference_mode():
        small, parent = p.load()
        for qs, ps in p.w.generate(parent, "joint", items=fresh(), limit=p.LIMIT):
            for j in range(0, len(qs), p.BATCH * 2):
                stop = j + p.BATCH * 2
                batch = p.encode(
                    qs[j:stop], ps[j:stop], parent.tok.pad_token_id, "cuda"
                )
                new = experiment(small, parent, batch, cfg["layers"])
                for k in p.SETS:
                    results[k].extend(new[k])
                print("Joint effects", len(results["selected"]), flush=True)
        if (
            fingerprint(small.model) != cfg["checkpoints"]["source"]
            or fingerprint(parent.model) != cfg["checkpoints"]["reference"]
        ):
            raise ValueError("Changed model")
    record = {"spec": cfg, "data": results, "digest": digest(results)}
    validate(record)
    write(DONE, record)


def gains(entry):
    base, single, predicted, actual, gap, reverse = entry
    return [
        sum(base - x for x in single),
        base - predicted,
        base - actual,
        predicted - actual,
        gap,
        reverse,
    ]


def report():
    if not DONE.is_file():
        return []
    results = validate(read(DONE))
    rows = []
    for name, entries in results.items():
        columns = list(zip(*(gains(r) for r in entries), strict=True))
        rows.append(
            row(
                name,
                *[f"{100 * mean(v):+.3f}" for v in columns[:4]],
                interval([100 * x for x in columns[3]]),
                *[f"{100 * mean(v):.3f}" for v in columns[4:]],
            )
        )
    return [
        "### Do the four restorations combine as expected?",
        "",
        "Repeat the frozen groups on 16 new pairs. Sum adds the four separate improvements. Logits adds changes to the full vocabulary scores before computing the improvement. Joint measures all four restorations at once. Extra is joint minus logits, with an exploratory interval resampling whole pairs. This comparison allows nonlinearities in the scoring rule itself.",
        "",
        "Gap measures total variation between the joint and predicted distributions over all sampled positions. Reverse measures the error caused by narrowing only those four blocks in the 3.22B reference. Every number in the table is multiplied by 100. The temporary substitutions do not measure independent deployment.",
        "",
        "| Layers | Sum | Logits | Joint | Extra | 95% interval | Gap | Reverse |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def job():
    from campaign import Work

    return Work(
        "prefix-joint", DONE, ("./torch-run", "prefix_interactions.py"), (p.DONE,)
    )


if __name__ == "__main__":
    run()
