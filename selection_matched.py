"""Hold the number of pairs fixed when selecting with and without a target skill."""

import argparse
import math
from functools import lru_cache
from statistics import mean

import selection_audit as audit
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

x, t = audit.x, audit.t
PANELS = {
    "A": (
        736291,
        4,
        "6375ae5807ba20f1e473b55dd86bf6e75419bcb09806932f45fcce524924e36e",
    ),
    "B": (
        736391,
        4,
        "e752e183141a82e5c428edb9ebd3828f086e42da0fd1db8d6f63b48fe4ef4ac4",
    ),
}
ARMS = ("selected", "quiet", "plain")


def marker(n):
    return x.marker(n).with_name(f"skill-matched-{n}.json")


@lru_cache
def groups(key):
    seed, count, _ = PANELS[key]
    qs = t.answers.s.fresh(seed)
    labels = [
        qs[i + j].domain for i in range(0, 128, 16) for j in range(0, count * 2, 2)
    ]
    if len(labels) != 32 or labels != audit.domains("repeat"):
        raise ValueError("Unexpected skill order")
    return {
        s: [i for i, k in enumerate(labels) if k == s] for s in dict.fromkeys(labels)
    }


def plans(first):
    result = {}
    for skill, choices in audit.folds(first, 26, audit.domains()):
        result[skill] = {arm: [i for i, g, s in choices[arm]] for arm in ARMS}
    return result


def config(n):
    x.checked(x.keys(n)[0])
    doc = read(x.marker(n))
    return {
        "source": doc["digest"],
        "files": doc["config"],
        "protocol": 1,
        "panels": [v[2] for v in PANELS.values()],
        "plans": plans(doc["results"]["discover"]),
    }


def sites(plan):
    joint = sorted({tuple(seq) for group in plan.values() for seq in group.values()})
    singles = sorted({(i,) for seq in joint for i in seq})
    return singles + joint


def code(indices):
    return ",".join(map(str, indices))


def measure(body, payload, reference, weights, selections):
    import torch

    old = x.forward(body, payload)
    records = {
        "cut": x.losses(old, reference),
        "energy": reference.square().sum(1).tolist(),
        "losses": {},
    }
    for seq in sites(selections):
        if len(seq) == 1:
            i = seq[0]
            module = body.layers[i].mlp.down_proj
            with module.register_forward_hook(x.condition(weights[i], False)):
                expected = x.forward(body, payload)
        with t.install(body.layers, weights, seq):
            edited = x.forward(body, payload)
            if len(seq) == 1 and not torch.equal(expected, edited):
                raise ValueError("Single intervention and weight change disagree")
            records["losses"][code(seq)] = x.losses(edited, reference)
        if not torch.equal(old, x.forward(body, payload)):
            raise ValueError("Cut changed after rollback")
    return records


def verify(cfg, data):
    if set(data) != set(PANELS):
        raise ValueError("Missing panel")
    for name, values in data.items():
        if (
            set(groups(name)) != set(cfg["plans"])
            or set(values["losses"]) != {code(seq) for seq in sites(cfg["plans"])}
            or len(values["energy"]) != 32
            or any(not 0 < u < math.inf for u in values["energy"])
        ):
            raise ValueError("Incomplete interventions")
        for losses in (values["cut"], *values["losses"].values()):
            x.error(values, losses)


def checked(n):
    doc = read(marker(n))
    cfg = config(n)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Unmatched training selection or changed measurements")
    verify(cfg, doc["data"])
    return cfg["plans"], doc["data"]


def run(n):
    import torch

    import bit_tensors
    import card_focus
    import writer_distill

    torch.set_num_threads(2)
    cfg = config(n)
    base, fit, _ = x.sources(n)
    layout = cfg["files"]
    inputs = {x.t.path(k): layout["inputs"][k] for k in (base, fit)}
    inputs[x.t.b.o.path(x.t.b.SOURCE)] = layout["parent"]
    if any(x.checksum(p) != h for p, h in inputs.items()):
        raise ValueError("Changed input files")
    drops = x.t.checked(base)["drop"]
    with torch.no_grad(), card_focus.deployed(x.t.b.SOURCE) as (engine, gg):
        payloads = x.panels(engine.tok, "cuda", {**x.PANELS, **PANELS})
        body = x.t.core.backbone_of(engine)
        intact = {k: x.forward(body, payloads[k]) for k in PANELS}
        weights = [bit_tensors.decode(v, "cuda") for v in x.packed(gg, fit)[1]]
        with writer_distill.decoded(engine, gg, x.t.path(base), drops, True):
            data = {}
            for k in PANELS:
                data[k] = measure(
                    body, payloads[k], x.differences(intact[k]), weights, cfg["plans"]
                )
                print(n, k, len(data[k]["losses"]), flush=True)
        if any(
            not torch.equal(intact[k], x.forward(body, payloads[k])) for k in PANELS
        ):
            raise ValueError("Intact checkpoint restoration failed")
    if config(n) != cfg or any(x.checksum(p) != h for p, h in inputs.items()):
        raise ValueError("Inputs changed during test")
    verify(cfg, data)
    write(marker(n), {"config": cfg, "data": data, "digest": digest(data)})
    checked(n)


def job(n):
    from campaign import Work

    return Work(
        f"skill-matched-{n}",
        marker(n),
        ("./torch-run", "selection_matched.py", str(n)),
        (x.marker(n),),
    )


def compare(plan, values, target, idx, arm, joint):
    panel = {"energy": [values["energy"][i] for i in idx]}

    def error(v):
        return x.error(panel, [v[i] for i in idx])

    cut = error(values["cut"])

    def gain(seq):
        keys = [seq] if joint else [(i,) for i in seq]
        return cut - mean(error(values["losses"][code(k)]) for k in keys)

    out = gain(plan[target][arm])
    included = mean(gain(v[arm]) for k, v in plan.items() if k != target)
    return out, included, included - out


def sensitivity(plan, values, key, joint):
    """Omit one test pair at a time, retaining equal weights for all four skills."""

    def effect(skill, idx):
        return compare(plan, values, skill, idx, "selected", joint)[-1]

    sets = groups(key)
    full = {skill: effect(skill, idx) for skill, idx in sets.items()}
    estimates = []
    for skill, idx in sets.items():
        for j in idx:
            reduced = effect(skill, [k for k in idx if k != j])
            estimates.append(
                mean(reduced if k == skill else value for k, value in full.items())
            )
    return min(estimates), max(estimates), sum(v > 0 for v in estimates)


def report():
    sums, details, checks = [], [], []
    for n, label in ((24, "2.69B"), (14, "2.08B")):
        if not marker(n).exists():
            continue
        plan, data = checked(n)
        for key in PANELS:
            for arm in ARMS:
                for joint, mode in ((False, "Individual"), (True, "Together")):
                    results = []
                    for skill, idx in groups(key).items():
                        stats = compare(plan, data[key], skill, idx, arm, joint)
                        results.append(stats)
                        if arm == "selected":
                            details.append(
                                row(
                                    label,
                                    key,
                                    mode,
                                    skill,
                                    *(f"{v:+.5f}" for v in stats),
                                )
                            )
                    if arm == "selected":
                        low, high, positive = sensitivity(plan, data[key], key, joint)
                        checks.append(
                            row(
                                label,
                                key,
                                mode,
                                f"{low:+.5f}",
                                f"{high:+.5f}",
                                positive,
                            )
                        )
                    sums.append(
                        row(
                            label,
                            key,
                            t.ARMS[arm],
                            mode,
                            *(f"{mean(v):+.5f}" for v in zip(*results, strict=True)),
                            sum(z > 0 for _, _, z in results),
                        )
                    )
    if not sums:
        return []
    return [
        "### Does layer selection depend on seeing the target skill?",
        "",
        "The [matched comparison](ACTIVATIONS.md#does-layer-selection-depend-on-seeing-the-target-skill) selects layers using three skills and 12 discovery pairs every time. A and B each test 32 new pairs. For each skill, compare the selection that omitted it with the average of the three that included it. Positive gains mean less internal error than the cut. Advantage is included minus omitted. Individual averages the four separate weight replacements. Together applies all four at once. Every single replacement reproduced the activation intervention exactly. These measurements cover internal responses only.",
        "",
        "| Width | Set | Choice | Edit | Omitted | Included | Advantage | Positive /4 |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *sums,
        "",
        "The breakdown below uses the exchange selection.",
        "",
        "| Width | Set | Edit | Skill | Omitted | Included | Advantage |",
        "|---|---|---|---|---:|---:|---:|",
        *details,
        "",
        "As an exploratory sensitivity check we drop one test pair at a time and recompute the exchange advantage. All four skills still receive equal weight. The range shows the smallest and largest estimates across the 32 omissions. It is not a confidence interval.",
        "",
        "| Width | Set | Edit | Lowest | Highest | Positive /32 |",
        "|---|---|---|---:|---:|---:|",
        *checks,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("width", type=int, choices=x.t.WIDTHS)
    run(cli.parse_args().width)
