"""Replicate the absolute card order effect and move layer choices between widths."""

import argparse
import math
import random
from statistics import mean

import card_order_fit as f
import gate_trial as gate
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

SEED = 801235
ROOT = f.ROOT / "order-repeat"
PANELS = ("changed", "reverse")
RANDOM = tuple(f"draw-{i}" for i in range(8))
LABELS = {
    "strong": "Local sites",
    "random": "Random sites",
    "quiet": "Quiet sites",
    "other": "Other width",
    "mapped": "Local refit",
    "control": "Random refit",
}


def marker(kind):
    f.marker(kind)
    return ROOT / (kind + ".json")


def prompts():
    catalog = read(gate.h.x.h.SNAPSHOT)
    gate.inputs(catalog)
    qs = {(q["name"], q["above"]): q for q in gate.panel() if q["need"] == "read"}
    results = {}
    for label in PANELS:
        panel = []
        for i, name in enumerate(gate.book.TOPICS):
            q = qs[name, (i % 2 == 0) ^ (label == "reverse")]
            (other,) = set(q["others"]) - {name}
            if q["observation"] != q["month"]:
                raise ValueError("Wrong measurement")
            for order in ([name, other], [other, name]):
                panel.append(gate.render({**q, "others": order}, [], catalog))
        results[label] = panel
    if len(set(results["changed"] + results["reverse"])) != 48:
        raise ValueError("Repeated order prompt")
    return results


def config(kind):
    (other,) = set(f.MODELS) - {kind}
    cfg = f.config(kind)
    data = f.checked(kind)
    mapped, _, control = f.arms(kind)
    rng = random.Random(SEED)
    sites = {
        **data["sites"],
        "other": f.checked(other)["sites"]["strong"],
        **{k: sorted(rng.sample(range(f.h.m.N), f.h.COUNT)) for k in RANDOM},
    }
    if len({tuple(sites[k]) for k in RANDOM}) != len(RANDOM):
        raise ValueError("Repeated random sites")
    return {
        "version": 1,
        "base": cfg["base"],
        "parent": cfg["parent"],
        "width": cfg["width"],
        "sites": sites,
        "prompts": digest(prompts()),
        "seed": SEED,
        "files": {
            name: [k, data["edits"][k]["sha256"]]
            for name, k in [("mapped", mapped), ("control", control)]
        },
    }


def validate(gaps):
    if set(gaps) != set(PANELS):
        raise ValueError("Missing comparison direction")
    for panel in gaps.values():
        if set(panel) != {"base", *LABELS, *RANDOM} or any(
            len(vals) != 12 or not all(map(math.isfinite, vals))
            for vals in panel.values()
        ):
            raise ValueError("Missing exhibit, layer group or file")


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale exchange")
    validate(doc["data"])
    return doc["data"]


def run(kind):
    import torch

    cfg = config(kind)
    source = f.l.path(f.r.LIFT) if kind == "intact" else f.p.path(f.r.CUT)
    data = {}
    with f.s.card_focus.deployed(f.MODELS[kind]) as (engine, g), torch.no_grad():
        if f.checksum(f.model(f.arms(kind)[0])) != cfg["base"]:
            raise ValueError("Changed base")

        def load(path, sha):
            return f.r.b.load_adapter(g, path, sha, cfg["width"])

        parent = load(source, cfg["parent"])
        files = {name: load(f.path(k), sha) for name, (k, sha) in cfg["files"].items()}
        answers = sorted(
            {
                engine.tok.encode(v, add_special_tokens=False)[0]
                for v in (" YES", " NO", "YES", "NO")
            }
        )
        for panel, rows in prompts().items():
            batch = f.h.c.batch(engine.tok, rows)

            def logits(batch=batch):
                return f.s.n.base.s.last(engine, batch)

            base = logits()
            with f.s.d.install(engine, parent):
                before = logits()
                vals = {"base": f.gaps(before, answers)}
                for key, sites in cfg["sites"].items():
                    with f.h.exchange(engine, sites, batch[1]):
                        vals[key] = f.gaps(logits(), answers)
                if not torch.equal(before, logits()):
                    raise ValueError("Failed exchange rollback")
            for name, params in files.items():
                with f.s.d.install(engine, params):
                    after = logits()
                    vals[name] = f.gaps(after, answers)
                if not torch.equal(base, logits()):
                    raise ValueError("Base changed")
                with f.s.d.install(engine, params):
                    if not torch.equal(after, logits()):
                        raise ValueError("Refit did not replay")
            with f.s.d.install(engine, parent):
                if not torch.equal(before, logits()):
                    raise ValueError("Parent changed")
            if not torch.equal(base, logits()):
                raise ValueError("Failed rollback")
            data[panel] = vals
            print(kind, panel, len(vals), flush=True)
    validate(data)
    if cfg != config(kind):
        raise ValueError("Changed conditions")
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def jobs():
    from campaign import Work

    for kind in f.MODELS:
        yield Work(
            "order-repeat-" + kind,
            marker(kind),
            ("./torch-run", "order_repeat.py", kind),
            tuple(f.marker(k) for k in f.MODELS),
        )


def absolute(gaps, arm):
    a, b = (gaps[k][arm] for k in PANELS)
    return [(abs(x) + abs(y)) / 2 for x, y in zip(a, b, strict=True)]


def first(data, kind):
    mapped, _, control = f.arms(kind)
    return {
        p: {
            **data["gaps"][p],
            "mapped": data["edits"][mapped]["gaps"][p],
            "control": data["edits"][control]["gaps"][p],
        }
        for p in PANELS
    }


def report(records):
    if not records:
        return []
    lines = [
        "### Does the same site selection reduce the size of the order effect at both widths?",
        "",
        "The first catalog prompted this [follow-up](ACTIVATIONS.md#do-the-same-layer-selection-rules-reduce-sensitivity-to-card-order-at-both-widths) when the signed gap changed direction. We took absolute values before averaging the two inequalities within each exhibit. The first comparison is exploratory. The independent catalog uses frozen sites. Lower means less sensitivity to order. Both actions can still be wrong.",
        "",
        "Site rows exchange activations in the original adapter. Refit rows load the trained adapter without exchanging activations. Each row compares with the original adapter at that width. The other width supplies layer numbers alone.",
        "",
        "| Catalog | Width | Change | Original gap | New gap | Reduced /12 | Beats extra random sets /8 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for kind, data in records.items():
        panels = {"First": first(data, kind)}
        if marker(kind).exists():
            panels["Independent"] = checked(kind)
        for label, gaps in panels.items():
            base = absolute(gaps, "base")
            for key, title in LABELS.items():
                if key not in gaps["changed"]:
                    continue
                vals = absolute(gaps, key)
                wins = sum(u > v for u, v in zip(base, vals, strict=True))
                count = (
                    sum(mean(absolute(gaps, j)) > mean(vals) for j in RANDOM)
                    if label == "Independent" and key == "strong"
                    else "–"
                )
                lines.append(
                    row(
                        label,
                        "3.22B" if kind == "intact" else "2.69B",
                        title,
                        f"{mean(base):.3f}",
                        f"{mean(vals):.3f}",
                        wins,
                        count,
                    )
                )
    return [*lines, ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=f.MODELS)
    run(parser.parse_args().kind)
