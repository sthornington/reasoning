"""Restore base activations at fixed tensor shapes and measure the second action."""

import math
import random
from contextlib import contextmanager
from statistics import mean

import gate_trial as gate
import work_mask as m
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

f, l = m.f, m.l
KEY = "mask-intact-full"
DONE = m.DONE.with_name("switch.json")
SEED = 309371
N = l.cut.f.N
PANELS = ("Training", "First", "Independent")


def prompts(tag):
    out = []
    if tag == "Training":
        cat = read(f.e.SNAPSHOT)
        for item in f.lessons():
            rows = f.rows(item, cat)
            out.extend((rows[i]["system"], rows[i]["user"]) for i in (3, 6))
    else:
        first = tag == "First"
        study = f.t if first else gate
        conditions = ("present", "other") if first else ("measurement", "wrong")
        cat = read(gate.h.x.h.SNAPSHOT)
        book = {(q["name"], q["above"], q["condition"]): q for q in study.panel()}
        for name in study.book.TOPICS:
            for above in (True, False):
                for c in conditions:
                    q = book[name, above, c]
                    if (q["observation"] == q["month"]) != (c == conditions[0]):
                        raise ValueError("Unpaired observations")
                    out.append(study.render(q, [("facts", name)], cat))
    if tag not in PANELS or len(set(out)) != 48 or len(out) != 48:
        raise ValueError("Missing questions")
    return out


def config():
    cfg = l.config()
    return {
        "version": 1,
        "base": cfg["model"],
        "adapter": m.checked()[KEY]["sha256"],
        "deletions": cfg["lineage"],
        "seed": SEED,
        "panels": digest([prompts(k) for k in PANELS]),
        "web": list(f.h.WEB),
    }


@contextmanager
def silence(layers, dropped, keep):
    if len(set(keep)) != len(keep) or not set(keep) <= set(range(len(layers))):
        raise ValueError("Wrong layer")
    hooks = []

    def hook(ids):
        def change(module, args):
            return (args[0].index_fill(-1, ids, 0), *args[1:])

        return change

    try:
        for i, (layer, ids) in enumerate(zip(layers, dropped, strict=True)):
            if i not in keep:
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(hook(ids)))
        yield
    finally:
        for handle in hooks:
            handle.remove()


def selection(single):
    if len(single) != N:
        raise ValueError("Missing layer")

    def pick(scores):
        return sorted(sorted(range(N), key=scores.__getitem__, reverse=True)[:4])

    return {
        "None": [],
        "All": list(range(N)),
        "Preference": pick([mean(v) for v in single]),
        "Discrimination": pick([mean(v[1::2]) - mean(v[::2]) for v in single]),
        "Random": sorted(random.Random(SEED).sample(range(N), 4)),
    }


def run():
    import torch

    cfg = config()
    with torch.no_grad(), f.s.card_focus.deployed(l.RECIPIENT) as (engine, g):
        params = l.bridge.load_adapter(g, f.path(KEY), cfg["adapter"], l.WIDTH)
        layers = f.s.n.base.core.layers_of(engine)
        dropped = []
        for i, (a, b) in enumerate(params):
            mask = torch.ones(l.WIDTH, dtype=torch.bool)
            mask[l.indices(i)] = False
            ids = torch.where(mask)[0].to(a.device)
            if len(ids) != l.WIDTH - l.cut.WIDTH or a[:, ids].count_nonzero():
                raise ValueError("Adapter still sees deleted columns")
            dropped.append(ids)
        answers = sorted(
            {
                engine.tok.encode(v, add_special_tokens=False)[0]
                for v in (" YES", " NO", "YES", "NO")
            }
        )
        if set(answers) & set(f.h.WEB):
            raise ValueError("Ambiguous first token")

        def logits(batch):
            return f.s.n.base.s.last(engine, batch)

        def probe(keep, batches):
            with silence(layers, dropped, keep):
                x = torch.cat([logits(batch) for batch in batches]).float()
                gap = x[:, list(f.h.WEB)].logsumexp(1) - x[:, answers].logsumexp(1)
                choice = [
                    1 if k in f.h.WEB else -1 if k in answers else 0
                    for k in x.argmax(1).tolist()
                ]
                return {"gap": gap.tolist(), "choice": choice}

        data = {"panels": {}}
        for tag in PANELS:
            cases = prompts(tag)
            batches = [
                f.h.c.batch(engine.tok, cases[i : i + 24]) for i in range(0, 48, 24)
            ]
            before = logits(batches[0])
            with f.s.d.install(engine, params):
                wide = probe(list(range(N)), batches)
                if tag == "Training":
                    data["single"] = [probe([i], batches)["gap"] for i in range(N)]
                    data["sites"] = selection(data["single"])
                    print("Layers", data["sites"], flush=True)
                arm = {
                    key: probe(indices, batches)
                    for key, indices in data["sites"].items()
                }
                if arm["All"] != wide or probe(list(range(N)), batches) != wide:
                    raise ValueError("Activation rollback failed")
                data["panels"][tag] = arm
                print(tag, {k: summary(v) for k, v in arm.items()}, flush=True)
            if not torch.equal(before, logits(batches[0])):
                raise ValueError("Adapter rollback failed")
    if cfg != config():
        raise ValueError("Stale capture")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def summary(v):
    a, b = v["gap"][::2], v["gap"][1::2]
    y, z = v["choice"][::2], v["choice"][1::2]
    return [
        f"{mean(a):+.2f}",
        f"{mean(b):+.2f}",
        f"{mean(b) - mean(a):+.2f}",
        y.count(-1),
        z.count(1),
        sum(x == -1 and w == 1 for x, w in zip(y, z, strict=True)),
    ]


def validate(data):
    if (
        data["sites"] != selection(data["single"])
        or set(data["panels"]) != set(PANELS)
        or any(len(v) != 48 or not all(map(math.isfinite, v)) for v in data["single"])
    ):
        raise ValueError("Invalid map")
    for panel in data["panels"].values():
        if set(panel) != set(data["sites"]) or any(
            len(v["gap"]) != 48
            or not all(map(math.isfinite, v["gap"]))
            or len(v["choice"]) != 48
            or set(v["choice"]) - {-1, 0, 1}
            for v in panel.values()
        ):
            raise ValueError("Unbalanced replay")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale replay")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "work-switch",
        DONE,
        ("./torch-run", "work_switch.py"),
        (m.DONE, gate.marker(KEY, "direct")),
    )


def threshold(train, scores):
    if len(train) != 48 or len(scores) != 48:
        raise ValueError("Missing scores")
    center = mean(train)
    pairs = list(zip(scores[::2], scores[1::2], strict=True))
    return [
        f"{center:+.2f}",
        sum(a < b for a, b in pairs),
        sum(a < center for a, b in pairs),
        sum(b > center for a, b in pairs),
        sum(a < center < b for a, b in pairs),
    ]


def by_exhibit(wide, selected):
    """Resample one exhibit with both questions and both observations intact."""
    if len(wide) != 48 or len(selected) != 48:
        raise ValueError("Unpaired exhibit")
    delta = [x - y for x, y in zip(selected, wide, strict=True)]
    effects = [
        (delta[i + 1] - delta[i] + delta[i + 3] - delta[i + 2]) / 2
        for i in range(0, 48, 4)
    ]
    rng = random.Random(SEED)
    draws = sorted(sum(rng.choices(effects, k=12)) / 12 for _ in range(5000))
    return [
        f"{mean(effects):+.2f}",
        sum(x > 0 for x in effects),
        f"{draws[124]:+.2f} to {draws[4874]:+.2f}",
    ]


def report():
    if not DONE.exists():
        return []
    data = checked()
    lines = [
        "### Can we reproduce the lookup switch without changing file width?",
        "",
        "We [suppressed the deleted channels](ACTIVATIONS.md#can-suppressing-base-activations-reproduce-the-change-in-lookup-behavior) before each down projection in the same decoded model. The adapter ignores those channels throughout. We supplied the correct first card lookup for all 24 questions per condition, including those missed in free generation. Each exhibit has both comparison directions. These are paired next-token choices, with no requirement to produce a valid argument.",
        "",
        "The first two scores give mean log odds of starting a web request versus answering. A useful response has negative log odds on relevant observations and positive log odds on misleading ones. Gap is the latter minus the former. Both requires the right top token type in both conditions for the same question. The layer selections use individual restorations on training examples, then restore four layers together.",
        "",
        "| Catalog | Restored | Layers | Relevant | Misleading | Gap | Answer /24 | Web /24 | Both /24 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in PANELS:
        for k, indices in data["sites"].items():
            layers = (
                ", ".join(map(str, indices)) if len(indices) == 4 else str(len(indices))
            )
            lines.append(row(tag, k, layers, *summary(data["panels"][tag][k])))
    lines += [
        "",
        "### Can a training threshold separate the two evidence conditions?",
        "",
        "For each restoration, [the threshold](ACTIVATIONS.md#is-evidence-sensitivity-hidden-by-a-general-preference-to-answer) is halfway between the training means. Higher counts questions with an increased web score under a misleading observation. Answer and Web compare the score with this one threshold. Both requires the relevant score strictly below and the misleading score strictly above. This diagnostic assumes only two actions are possible and supplies the first lookup. It measures a score readout without deploying a new policy.",
        "",
        "| Catalog | Restored | Threshold | Higher /24 | Answer /24 | Web /24 | Both /24 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tag in PANELS:
        for key in data["sites"]:
            train = data["panels"]["Training"][key]["gap"]
            scores = data["panels"][tag][key]["gap"]
            lines.append(row(tag, key, *threshold(train, scores)))
    lines += [
        "",
        "### How consistent is the change in the score gap across exhibits?",
        "",
        "For each test catalog, subtract the gap with all channels restored from the gap at the indicated restoration. Average both comparison directions within each exhibit. The descriptive 95% intervals resample twelve exhibits with replacement 5,000 times. Catalogs reuse observations and are reported separately. The intervals describe scores, not complete actions.",
        "",
        "| Catalog | Restored | Gap change | Increased /12 | Interval |",
        "|---|---|---:|---:|---:|",
    ]
    for tag in PANELS[1:]:
        panel = data["panels"][tag]
        for k, v in panel.items():
            if k != "All":
                lines.append(row(tag, k, *by_exhibit(panel["All"]["gap"], v["gap"])))
    return [*lines, ""]


if __name__ == "__main__":
    run()
