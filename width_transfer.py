"""Use two other checkpoints to choose where to spend a fixed channel budget."""

import argparse
import json
import math
from contextlib import ExitStack, contextmanager

import stream_pairing as sp
import stream_transfer as tr
import trajectory_cut as tc
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

PANELS = {
    621142: "938185222d2716041768b990d92eab7f75ad9a9f5714e370222c384abdfdc984",
    621442: "727e82edad4ba325e216c7d5d44b27982c21144e7d1a5bf87c9081d4f3b197e4",
}
ARMS = ("uniform", "others", "reverse", "later", "earlier", "own")


def marker(role):
    return tr.marker(role).with_name("width-transfer.json")


def job(role):
    from campaign import Work

    return Work(
        "width-transfer-" + role,
        marker(role),
        ("./torch-run", "width_transfer.py", role),
        tuple(tr.marker(k) for k in tr.LABELS),
    )


def profile(layers):
    return [math.log(g[1][1] / g[0][0]) for g in layers]


def resample(values, n):
    # Map centers of layers between depths. Hold the two endpoints constant.
    def value(i):
        x = max(0, min(len(values) - 1, (i + 0.5) * len(values) / n - 0.5))
        j = int(x)
        return values[j] + (x - j) * (values[math.ceil(x)] - values[j])

    return [value(i) for i in range(n)]


def allocations(role, profiles, width):
    n = len(profiles[role])
    if n % 2 or width % 8 or len(profiles) != 3:
        raise ValueError("Expected pairs of layers and two donors")

    def choose(values):
        return [
            k * width // 8
            for a, b in zip(values[::2], values[1::2], strict=True)
            for k in ((5, 7) if b > a else (7, 5))
        ]

    donors = [resample(v, n) for k, v in profiles.items() if k != role]
    other = choose([a + b for a, b in zip(*donors, strict=True)])
    return {
        "uniform": [width * 3 // 4] * n,
        "others": other,
        "reverse": [other[i ^ 1] for i in range(n)],
        "later": choose(list(range(n))),
        "earlier": choose(list(reversed(range(n)))),
        "own": choose(profiles[role]),
    }


def config(role):
    refs = {k: tr.checked(k) for k in tr.LABELS}
    profiles = {k: profile(v["geometry"]) for k, v in refs.items()}
    base = tr.config(role)
    schedules = allocations(role, profiles, base["width"])
    seen = {q.prompt for qs in [tr.bal.fresh(), tr.bal.fresh(sp.SEED)] for q in qs}
    for seed in PANELS:
        prompts = {q.prompt for q in tr.bal.fresh(seed)}
        if len(prompts) != 128 or prompts & seen:
            raise ValueError("Repeated prompts")
        seen.update(prompts)
    return {
        "version": 1,
        "role": role,
        "base": base,
        "schedules": schedules,
        "donors": {k: digest(v) for k, v in refs.items()},
        "tokens": list(PANELS.values()),
        "parameters": refs[role]["narrowed"],
    }


def rankings(engine, fit):
    order = []

    def capture(module, args):
        order.append(tr.ranked(args[0][fit[1]], module.weight))

    with ExitStack() as stack:
        for layer in tr.core.layers_of(engine):
            stack.callback(
                layer.mlp.down_proj.register_forward_pre_hook(capture).remove
            )
        tr.p.run_layers(engine, fit)
    return order


@contextmanager
def narrow(layers, order, sizes, cfg):
    if (
        len(sizes) != cfg["layers"]
        or len(order) != len(sizes)
        or sum(sizes) != len(sizes) * cfg["keep"]
    ):
        raise ValueError("Different budget")
    with ExitStack() as stack:
        for layer, indices, n in zip(layers, order, sizes, strict=True):
            keep = indices[:n].sort().values
            stack.enter_context(tr.sliced([layer], [keep], {**cfg, "keep": n}))
        yield


def measure(result, target):
    # The first 128 rows precede any shared answer tokens.
    def response(sample):
        states = sample[0][-1][:128].float()
        return states[1::2] - states[::2]

    change = response(target)
    diff = response(result) - change
    scores = result[1]
    return {
        "error": diff.square().sum(1).tolist(),
        "target": change.square().sum(1).tolist(),
        "hits": scores[:, 1].bool().nonzero().flatten().tolist(),
        "metrics": tr.p.metrics(scores),
    }


def trial(engine, cfg, panels):
    role = cfg["role"]
    source = tr.checked(role)
    base = tr.batches(engine)
    order = rankings(engine, base["fit"])

    def probe():
        return {k: tr.p.run_layers(engine, v)[:2] for k, v in panels.items()}

    target = probe()
    control = tr.probe(engine, base)
    results = {"intact": [measure(v, v) for v in target.values()]}
    for arm, sizes in cfg["schedules"].items():
        with narrow(tr.core.layers_of(engine), order, sizes, cfg["base"]):
            if tr.count(engine) != cfg["parameters"]:
                raise ValueError("Different parameter count")
            if arm == "uniform":
                old = tr.probe(engine, base)
                if tr.p.compare(old, control, old) != source["scores"]["cut"]:
                    raise ValueError("Failed to reconstruct uniform cut")
                del old
            current = probe()
            results[arm] = [measure(v, target[k]) for k, v in current.items()]
            del current
            print(role, arm, [item["metrics"][1:] for item in results[arm]], flush=True)
        tr.same(target, probe())
        if tr.count(engine) != source["original"]:
            raise ValueError("Incomplete restoration")
    return results


def verify(doc, cfg):
    data = doc["data"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(data) != {"intact", *ARMS}
    ):
        raise ValueError("Changed transfer trial")
    for arm, samples in data.items():
        if len(samples) != len(PANELS):
            raise ValueError("Missing replication")
        for i, v in enumerate(samples):
            err, den = v["error"], v["target"]
            hits = v["hits"]
            margin, correct, pairs = v["metrics"]
            if (
                len(err) != 64
                or len(den) != 64
                or min(err) < 0
                or min(den) <= 0
                or not all(map(math.isfinite, [margin, *err, *den]))
                or den != data["intact"][i]["target"]
                or (arm == "intact" and any(err))
                or hits != sorted(set(hits))
                or not set(hits) <= set(range(128))
                or correct != len(hits)
                or pairs != sum(j in hits and j + 1 in hits for j in range(0, 128, 2))
            ):
                raise ValueError("Invalid paired outcome")
    return data


def checked(role):
    return verify(read(marker(role)), config(role))


def run(role):
    import torch

    torch.set_num_threads(2)
    cfg = config(role)
    engine = tr.Student(role=role, direct=True)
    panels = {}
    for seed, signature in PANELS.items():
        ids, pts, labels = tr.bal.direct(engine.tok, "cuda", seed=seed)
        if digest([a.tolist() for a in (ids, *pts, labels)]) != signature:
            raise ValueError("Unexpected prompt tokens")
        panels[seed] = (ids, pts, labels)
    with torch.no_grad():
        data = trial(engine, cfg, panels)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(json.loads(json.dumps(doc)), config(role))
    write(marker(role), doc)
    checked(role)


def report():
    profiles, results, comparisons = [], [], []
    if not all(tr.marker(k).exists() for k in tr.LABELS):
        return []
    for role, name in tr.LABELS.items():
        g = tr.checked(role)["geometry"]
        tail = round(len(g) / 5)
        ratios = [
            sum(x[i][i] for x in g[-tail:]) / sum(x[i][i] for x in g) for i in (0, 1)
        ]
        cfg = config(role)
        sizes = cfg["schedules"]
        transferred = sizes["others"][::2]
        own = sizes["own"][::2]
        predicted, depth = [
            {
                i
                for i, (x, y) in enumerate(zip(own, sizes[k][::2], strict=True))
                if x == y
            }
            for k in ("others", "later")
        ]
        profiles.append(
            row(
                name,
                f"{tail} / {len(g)}",
                *(f"{100 * x:.1f}%" for x in ratios),
                *(f"{len(v)} / {len(transferred)}" for v in (predicted, depth)),
                len(predicted - depth),
                len(depth - predicted),
                f"{cfg['parameters']:,}",
            )
        )
        if not marker(role).exists():
            continue
        data = checked(role)
        for i in range(len(PANELS)):
            other = data["others"][i]
            for arm, values in data.items():
                v = values[i]
                rel = math.sqrt(sum(v["error"]) / sum(v["target"]))
                _, correct, pairs = v["metrics"]
                both = {
                    j for j in range(0, 128, 2) if j in v["hits"] and j + 1 in v["hits"]
                }
                target = data["intact"][i]["hits"]
                kept = sum(j in target and j + 1 in target for j in both)
                results.append(
                    row(name, i + 1, arm, f"{rel:.4f}", correct, pairs, kept)
                )
                if arm in ("others", "intact"):
                    continue
                count, effect, lo, hi = tc.contrast(
                    [v["error"], v["target"]], [other["error"], other["target"]]
                )
                comparisons.append(
                    row(
                        name,
                        i + 1,
                        arm,
                        count,
                        f"{effect:+.4f}",
                        f"{lo:+.4f} to {hi:+.4f}",
                    )
                )
    lines = [
        "### Can two students choose where a third should keep more channels?",
        "",
        "The percentages give the share of each rank-eight fit's squared matrix norm in the last fifth of the layers, rounded to the nearest layer. For each neighboring pair, count how often two other models or a rule favoring the later layer agree with the target's own profile. Gains and losses compare the two donors with that rule. Parameters count the narrowed language backbone and output head.",
        "",
        "| Model | Last layers | Average fit | Change fit | Two donors | Later layer | Gained | Lost | Parameters |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *profiles,
        "",
        "The [transfer test](ACTIVATIONS.md#can-two-students-choose-where-a-third-should-keep-more-channels) holds the total width fixed. Uniform keeps three quarters at each layer. All other cuts divide each pair into five eighths and seven eighths. Each model still selects individual channels with its own activations. The transfer concerns only how many channels to keep.",
        "",
    ]
    if results:
        lines += [
            "Error compares the change at the last layer when one premise changes with that in the intact model, divided by the intact response norm. Lower is better. The token test supplies the common answer prefix. Kept counts complete pairs that the intact checkpoint also solved. Neither measurement tests generated solutions.",
            "",
            "| Model | Panel | Allocation | Error | Tokens /128 | Pairs /64 | Kept |",
            "|---|---:|---|---:|---:|---:|---:|",
            *results,
            "",
            "Positive reductions favor allocation by the two other students over the listed control. Intervals resample pairs within skill and difficulty 2,000 times.",
            "",
            "| Model | Panel | Control | Improved /64 | Reduction | Descriptive 95% interval |",
            "|---|---:|---|---:|---:|---:|",
            *comparisons,
            "",
        ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tr.LABELS)
    run(parser.parse_args().role)
