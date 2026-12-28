"""Transfer the teacher's change in prediction under a controlled question swap."""

import argparse
import gc
import json
import math
from functools import partial

import writer_distill as w
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

t = w.t
SEED = 639011
EXTRA = "6dc4355ca69cc5f6f4b11fcc111bc403dcabe60f661175207a2ef1c8ca79625d"
COEF = 0.1
SIGNS = {"response": 1, "flat": 0, "opposite": -1}


def keys(n):
    return [f"track-{n}-{key}" for key in SIGNS]


def marker(n):
    return t.marker(n).with_name(f"writer-response-{n}.json")


def job(n):
    from campaign import Work

    return Work(
        f"writer-response-{n}",
        marker(n),
        ("./torch-run", "writer_delta.py", str(n)),
        (w.marker(n),),
    )


def fresh():
    qs = [q.prompt for i, q in enumerate(w.bal.fresh(SEED)) if i % 16 < 4]
    if len(qs) != w.HOLD or len(set(qs) - set(w.questions())) != w.HOLD:
        raise ValueError("Repeated validation questions")
    return qs


def prompts(tok):
    live = w.p.s.live
    ids = live.pr.tokenize(tok, [(live.DIRECT, q) for q in fresh()])["deliberating"]
    if digest(ids) != EXTRA:
        raise ValueError("Changed validation prompts")
    return w.prompts(tok) + ids


def config(n):
    guide = w.checked(w.keys(n)[0])
    return {
        **w.config(n),
        "reference": guide["sha256"],
        "response_protocol": 1,
        "coefficient": COEF,
        "signs": SIGNS,
        "extra": EXTRA,
        "held_seed": SEED,
        "additional": digest(fresh()),
    }


def power(true, swapped):
    """Training rows only. Average squared change per prediction position."""
    import torch

    if true.shape != swapped.shape or len(true) != w.FIT:
        raise ValueError("Expected paired training samples")
    values = []
    for a, b in zip(true.split(w.BATCH), swapped.split(w.BATCH), strict=True):
        values.append((a.sqrt() - b.sqrt()).square().sum(-1))
    value = float(torch.cat(values).mean())
    if not 0 < value <= 2.00001:
        raise ValueError("Missing conditional signal")
    return value


def loss(scores, target, other, sign, normalizer):
    import torch

    if (
        sign not in (-1, 0, 1)
        or not 0 < normalizer <= 2.00001
        or scores.shape[0] != 2 * len(target)
        or target.shape != other.shape
    ):
        raise ValueError("Invalid response control")
    ordinary, swapped = scores.log_softmax(-1).chunk(2)
    kl = torch.nn.functional.kl_div(ordinary, target, reduction="none").sum(-1).mean()
    # Avoid differentiating sqrt at an underflowed probability.
    change = (ordinary * 0.5).exp() - (swapped * 0.5).exp()
    desired = sign * (target.sqrt() - other.sqrt())
    correction = (change - desired).square().sum(-1).mean()
    return kl + COEF * correction / normalizer


def objective(engine, qs, work, target, start, *, other, sign, normalizer):
    swap = [qs[i ^ 1] for i in range(len(qs))]
    batch = w.prepare(qs + swap, work + work, False, target.device)
    scores = w.logits(engine, batch)
    return loss(
        scores,
        target,
        other[start : start + len(qs)].to(target.device),
        sign,
        normalizer,
    )


def section(values, panel):
    n = w.HOLD // 2
    return [v[n * panel : n * (panel + 1)] for v in values]


def sensitivity(ref, positive):
    """Recompute pooled error dropping each whole pair in turn."""
    if ref[2] != positive[2] or len(ref[2]) < 2 or min(ref[2]) <= 0:
        raise ValueError("Different or incomplete panels")
    _, a, signal = ref
    _, b, _ = positive
    error = []
    for i in range(len(signal)):

        def omit(v, i=i):
            return sum(v[:i]) + sum(v[i + 1 :])

        error.append(
            (math.sqrt(omit(a)) - math.sqrt(omit(b))) / math.sqrt(omit(signal))
        )
    wins = sum(x > y for x, y in zip(a, b, strict=True))
    losses = sum(x < y for x, y in zip(a, b, strict=True))
    return wins, losses, max(signal) / sum(signal), min(error), max(error)


def replay(n, cfg, data):
    before = w.verify(n, read(w.marker(n)), w.config(n))
    if (
        data["lengths"][: w.FIT + w.HOLD] != before["lengths"]
        or section(data["baseline"], 0) != before["baseline"]
        or section(data["original"], 0) != before["edits"][w.keys(n)[0]]["saved"]
        or len(data["original"]) != 3
        or data["original"][2] != data["baseline"][2]
        or any(
            len(v) != w.HOLD or not all(0 <= x < math.inf for x in v)
            for v in data["original"]
        )
        or not 0 < data["power"] <= 2.00001
        or cfg["reference"] in {e["sha256"] for e in data["edits"].values()}
    ):
        raise ValueError("Could not reproduce ordinary distillation")
    return data


def checked(key):
    n, kind = t.role(key)
    if kind not in SIGNS:
        raise ValueError("Wrong response file")
    cfg = config(n)
    data = w.verify(n, read(marker(n)), cfg, files_expected=keys(n), hold=2 * w.HOLD)
    return {**cfg, **replay(n, cfg, data)["edits"][key]}


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(n)
    drops = t.checked(w.pg.base(n))["drop"]
    original = t.path(w.keys(n)[0])
    if w.checksum(original) != cfg["reference"]:
        raise ValueError("Changed original fit")
    with torch.no_grad():
        qs, work = w.contexts(n, cfg, drops, encode=prompts)
        gc.collect()
        torch.cuda.empty_cache()
        targets = w.targets(qs, work, encode=prompts, control=False)
    other = targets["partner"][: w.FIT]
    value = power(targets["guide"][: w.FIT], other)
    funcs = {
        key: partial(objective, other=other, sign=sign, normalizer=value)
        for key, sign in zip(keys(n), SIGNS.values(), strict=True)
    }
    with card_focus.deployed(t.b.SOURCE) as (engine, g):
        with torch.no_grad(), w.decoded(engine, g, t.path(w.pg.base(n)), drops, True):
            baseline = w.evaluate(engine, qs, work, targets)
            with w.decoded(engine, g, original, drops, False):
                control = w.evaluate(engine, qs, work, targets)
        info = {"original": control, "power": value, "lengths": list(map(len, work))}
        replay(n, cfg, {**info, "edits": {}, "baseline": baseline})
        print("Reproduced both baselines", flush=True)
        data = w.experiment(
            engine, g, n, cfg, qs, work, targets, drops, objectives=funcs
        )
    if (
        data["baseline"] != baseline
        or w.checksum(original) != cfg["reference"]
        or w.checksum(t.path(w.pg.base(n))) != cfg["cut"]
    ):
        raise ValueError("Original changed")
    data.update(info)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verified = w.verify(
        n,
        json.loads(json.dumps(doc)),
        config(n),
        files_expected=keys(n),
        hold=2 * w.HOLD,
    )
    replay(n, cfg, verified)
    write(marker(n), doc)
    checked(keys(n)[0])


def report():
    import gate_trial as gate
    import layer_reserve as z

    rows, comparisons, deployed, influence = [], [], [], []
    for n in t.WIDTHS:
        if not marker(n).exists():
            continue
        checked(keys(n)[0])
        data = read(marker(n))["data"]
        variants = {
            w.pg.base(n): data["baseline"],
            w.keys(n)[0]: data["original"],
            **{k: v["saved"] for k, v in data["edits"].items()},
        }
        for i, label in enumerate(("First", "New")):
            guide = section(variants[keys(n)[0]], i)
            for k, values in variants.items():
                sample = section(values, i)
                kl, err = w.average(sample)
                rows.append(row(label, t.FILES[k], f"{kl:.4f}", f"{err:.4f}"))
                if k != keys(n)[0]:
                    comparisons.append(
                        row(label, t.FILES[k], *w.compare(sample, guide))
                    )
                    wins, losses, share, lo, hi = sensitivity(sample, guide)
                    influence.append(
                        row(
                            label,
                            t.FILES[k],
                            wins,
                            losses,
                            f"{share:.1%}",
                            f"{lo:+.4f} to {hi:+.4f}",
                        )
                    )
        for k in variants:
            run = z.checked(k) if z.marker(k).exists() else None
            tool = (
                gate.checked(k, "direct")[0]
                if gate.marker(k, "direct").exists()
                else None
            )
            if run or tool:
                deployed.append(
                    row(
                        t.FILES[k],
                        *(
                            [
                                len(run[0]),
                                len(run[0] & z.checked("teacher")[0]),
                                len(run[1]),
                                f"{run[4]:,.1f}",
                                f"{run[3]:.1f}",
                            ]
                            if run
                            else ["–"] * 5
                        ),
                        *(
                            [len(tool["minimal"]), len(tool["reading"])]
                            if tool
                            else ["–"] * 2
                        ),
                    )
                )
    lines = [
        "### Does fitting the response to a changed premise help the writer?",
        "",
        "The [response experiment](ACTIVATIONS.md#does-fitting-the-response-to-a-changed-premise-help-the-writer) keeps ordinary 14B supervision on the original question. Three fits also see the other question with identical student work. Their targets for the change in token probabilities are the observed teacher change, zero and the opposite change. Each panel contains 16 pairs held out of fitting.",
        "",
    ]
    if not rows:
        return lines + ["The first response fits are pending.", ""]
    lines += [
        "The first panel repeats the ordinary distillation test. The new one uses different questions. Lower values are better for both measures. Both use decoded weights from each exported file.",
        "",
        "| Panel | File | Mean KL in nats | Relative response error |",
        "|---|---|---:|---:|",
        *rows,
        "",
        "Positive reductions favor the response fit over each reference. The paired intervals resample questions within skill and difficulty.",
        "",
        "| Panel | Reference | KL reduction | 95% interval | Response error reduction | 95% interval |",
        "|---|---|---:|---:|---:|---:|",
        *comparisons,
        "",
        "Exploratory check after the 2.69B results. Wins and losses count pairs on which positive training has lower and higher response error. Largest share is the fraction of the teacher's squared change from the biggest pair. The range drops one pair at a time and recomputes the pooled error reduction. It measures sensitivity to individual questions.",
        "",
        "| Panel | Compared with | Wins /16 | Losses /16 | Largest share | Leave-one-out range |",
        "|---|---|---:|---:|---:|---:|",
        *influence,
        "",
    ]
    if deployed:
        lines += [
            "The main deployment panel tests complete answers and games. Independent searches and reading allow 24 tokens per turn. Dashes mark tests still pending.",
            "",
            "| File | Pairs /112 | Teacher kept /95 | Games /24 | GPU MiB | Seconds | Tools /120 | Read /24 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *deployed,
            "",
        ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=t.WIDTHS)
    run(parser.parse_args().n)
