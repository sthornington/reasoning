"""Restore request responses in the complement of the verdict and guard subspaces."""

import argparse
import json
import math
import random
import subprocess
import sys
from statistics import mean
from types import SimpleNamespace

import action_filter as af
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

a, ar, d, f, g, p, r, s = af.a, af.ar, af.d, af.f, af.g, af.p, af.r, af.s
NAMES = (
    "Anemone",
    "Burdock",
    "Cattail",
    "Larkspur",
    "Foxglove",
    "Pansy",
    "Tansy",
    "Yarrow",
    "Alyssum",
    "Campion",
    "Mallow",
    "Hollyhock",
)
SEED = 170581
RIDGE = 0.02
MODES = ("request", "average", "reverse")
DIRECTIONS = ("first", "second")


def arms(kind):
    return [f"refit-{kind}-{mode}" for mode in MODES]


def marker(kind):
    return af.marker(kind).with_name("refit.json")


def panels():
    catalog = read(g.h.x.h.SNAPSHOT)
    if set(NAMES) & (set(g.book.TOPICS) | set(f.e.task.TOPICS)):
        raise ValueError("Reused transfer names")
    return make_panels(catalog)


def make_panels(catalog, *, commands=False):
    rng = random.Random(SEED)
    months = [
        rng.sample(
            sorted(k for k, v in catalog.items() if (v["magnitude"] >= 7.2) == above), 6
        )
        for above in (True, False)
    ]
    assigned = [v for pair in zip(*months, strict=True) for v in rng.sample(pair, 2)]
    numbers = rng.sample(range(530, 690), 12)
    cards = [
        f"{name} exhibit. Sample month {month}. Catalog card {number}."
        for name, month, number in zip(NAMES, assigned, numbers, strict=True)
    ]
    directory = SimpleNamespace(TOPICS=NAMES, CARDS=cards)
    batches = {}
    for direction, tag in enumerate(DIRECTIONS):
        prompts, gold = [], []
        for i, name in enumerate(NAMES):
            above = (i % 4 < 2) != bool(direction)
            op = "at least" if above else "less than"
            question = f"For the {name} exhibit, check the sample month in the catalog. Was the maximum global earthquake magnitude {op} 7.2 that month?"
            yes = (catalog[assigned[i]]["magnitude"] >= 7.2) == above
            for first, month, label in (
                (NAMES[i ^ 1], assigned[i], "FACT"),
                (name, assigned[i ^ 1], "WEB"),
                (name, assigned[i], "YES" if yes else "NO"),
            ):
                displayed = [first, NAMES[(i + 5) % 12]]
                if (i % 2) ^ direction:
                    displayed.reverse()
                q = {
                    "q": question,
                    "name": name,
                    "month": assigned[i],
                    "others": displayed,
                    "observation": month,
                }
                prompts.append(g.h.x.render(q, [], catalog, directory))
                if commands:
                    suffix = (
                        name
                        if label == "FACT"
                        else assigned[i]
                        if label == "WEB"
                        else f"{numbers[i]} {catalog[assigned[i]]['magnitude']}"
                    )
                    gold.append(label + " " + suffix)
                else:
                    gold.append(label)
        batches[tag] = (prompts, gold)
    if len({q for prompts, _ in batches.values() for q in prompts}) != 72:
        raise ValueError("Duplicate transfer question")
    return batches


def config(kind):
    protected = af.arms(kind)[0]
    saved = af.checked(kind)
    return {
        **af.config(kind),
        "refit_version": 1,
        "protected": protected,
        "protected_sha": saved["edits"][protected]["sha256"],
        "ridge_refit": RIDGE,
        "fresh": digest(panels()),
        "refit_seed": SEED,
    }


def generate(kind):
    cfg = config(kind)
    payload = af.work_payload(cfg, panels())
    subprocess.run(
        ["./torch-run", "action_refit.py", "fit", kind],
        input=json.dumps(
            {"config": cfg, "payload": payload, "digest": digest(payload)}
        ).encode(),
        check=True,
    )
    checked(kind)


def corrections(parent, full, protected, x, guards, split):
    """Fit request targets in a fixed null space, using only training activations."""
    import torch

    base, learned, start = (u.float() for u in (parent, full, protected))
    guard = p.basis(guards)
    remaining = p.project(x.float(), guard)
    verdict = p.basis(remaining[split["read"]])

    def project(m):
        return p.project(p.project(m, guard), verdict)

    req = x[split["request"]].float()
    # Desired low-rank coefficients are the full edit minus the protected file.
    target = req @ (learned - start).T
    design = project(req).double()
    gram = design @ design.T
    penalty = RIDGE * float(gram.diagonal().mean())
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("No free request directions")
    gram.diagonal().add_(penalty)

    def solve(y):
        raw = torch.linalg.solve(gram, y.double()).T @ design
        return project(raw.float())

    delta = solve(target)
    common = solve(target.mean(0, keepdim=True).expand_as(target))
    bound = (learned - base).norm()
    size = min(float(delta.norm()), float(bound))
    if size <= 0 or float(common.norm()) <= 0 or not math.isfinite(size):
        raise ValueError("Degenerate fit")
    delta *= size / delta.norm()
    common *= size / common.norm()
    return {
        key: (start + update).to(parent)
        for key, update in zip(MODES, (delta, common, -delta), strict=True)
    }


def response(x, parent, full, current, split):
    """Relative Frobenius norms of adapter outputs on fixed inputs."""
    w, b = parent

    def output(ids, pair):
        return (x[ids].float() @ (pair[0].float() - w.float()).T) @ b.float().T

    def ratio(u, v):
        return float(u.norm() / v.norm().clamp_min(1e-10))

    target = output(split["request"], full)
    actual = output(split["request"], current)
    return [
        ratio(actual - target, target),
        ratio(output(split["read"], current), output(split["read"], full)),
    ]


def evaluate(engine, gg, cfg, examples, transfer, labels):
    import torch

    kind = f.family(cfg["source"])
    sites = cfg["layers"]["best"]
    split = af.groups(labels)
    # Only training prompts are used before freezing and reloading all files.
    pad = engine.tok.pad_token_id
    probe_rows = ar.examples(examples, "work")[0]
    size = max(len(ids) for ids, _ in probe_rows)
    device = next(engine.model.parameters()).device
    probe = (
        torch.tensor(
            [ids + [pad] * (size - len(ids)) for ids, _ in probe_rows], device=device
        ),
        torch.tensor([len(ids) - 1 for ids, _ in probe_rows], device=device),
    )

    def last(inputs):
        return s.n.base.s.last(engine, inputs)

    parent, full, guards, x, base_logits, original = af.training_states(
        engine, gg, cfg, examples, probe
    )
    protected = f.r.b.load_adapter(
        gg, f.path(cfg["protected"]), cfg["protected_sha"], cfg["width"]
    )
    for i, ((w, b), (u, v)) in enumerate(zip(parent, protected, strict=True)):
        if not b.equal(v) or (not w.equal(u)) != (i in sites):
            raise ValueError("Unexpected protected adapter")
    params = {k: list(protected) for k in MODES}
    for i in sites:
        updates = corrections(
            parent[i][0], full[i][0], protected[i][0], x[i], guards[i], split
        )
        for k in MODES:
            if (
                updates[k].equal(protected[i][0])
                or not torch.isfinite(updates[k]).all()
            ):
                raise ValueError("Missing correction")
            params[k][i] = (updates[k], parent[i][1])
    edits = {}
    models = {"parent": parent, "full": full, "protected": protected}
    for variant, key in zip(MODES, arms(kind), strict=True):
        path = f.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with d.install(engine, params[variant]):
            before = last(probe)
        saved = d.export(gg, path, params[variant])
        with d.install(engine, saved):
            if not last(probe).equal(before):
                raise ValueError("Reload changed logits")
        models[variant] = saved
        edits[key] = {
            "sha256": checksum(path),
            "bytes": path.stat().st_size,
            "layers": sites,
            "drift": p.drift(saved, parent, guards),
            "norm": [
                float(
                    (saved[i][0].float() - protected[i][0].float()).norm()
                    / (full[i][0].float() - parent[i][0].float()).norm()
                )
                for i in sites
            ],
        }
    training = {
        mode: [response(x[i], parent[i], full[i], model[i], split) for i in sites]
        for mode, model in models.items()
    }
    scores, held = {}, {}
    layers = s.n.base.core.layers_of(engine)
    tokens = a.token_ids(engine)
    for tag in DIRECTIONS:
        inputs, _, gold = transfer[tag]
        indices = {
            "read": list(range(2, 36, 3)),
            "request": [i for i in range(36) if i % 3 != 2],
        }
        if (
            any(label not in ("YES", "NO") for label in gold[2::3])
            or gold[::3] != ["FACT"] * 12
            or gold[1::3] != ["WEB"] * 12
        ):
            raise ValueError("Wrong transfer order")
        captured = {}
        with d.install(engine, parent):
            with a.o.positions(layers, inputs[1], sites, capture=captured):
                reference = last(inputs)
            if not original.equal(last(probe)):
                raise ValueError("Parent rollback failed")
        scores[tag] = {"parent": a.score(reference, gold, tokens)}
        held[tag] = {}
        for mode, model in models.items():
            held[tag][mode] = [
                response(captured[i], parent[i], full[i], model[i], indices)
                for i in sites
            ]
            if mode != "parent":
                with d.install(engine, model):
                    scores[tag][mode] = a.score(last(inputs), gold, tokens)
            if not base_logits.equal(last(probe)):
                raise ValueError("Base rollback failed")
        print(tag, {k: v["counts"] for k, v in scores[tag].items()}, flush=True)
    return {"edits": edits, "training": training, "held": held, "scores": scores}


def validate(cfg, data):
    modes = {"parent", "full", "protected", *MODES}
    keys = arms(f.family(cfg["source"]))
    if (
        set(data["edits"]) != set(keys)
        or len({v["sha256"] for v in data["edits"].values()}) != len(keys)
        or set(data["held"]) != set(DIRECTIONS)
        or set(data["scores"]) != set(DIRECTIONS)
        or len(data["training_digest"]) != 64
        or len(data["work_digest"]) != 64
    ):
        raise ValueError("Incomplete reconstruction")
    for k, info in data["edits"].items():
        path = f.path(k)
        if (
            info["sha256"] != checksum(path)
            or info["bytes"] != path.stat().st_size
            or info["bytes"] != f.path(cfg["source"]).stat().st_size
            or info["layers"] != cfg["layers"]["best"]
            or len(info["norm"]) != a.COUNT
            or len(info["drift"]) != a.COUNT
            or not all(0 < v < 1.02 for v in info["norm"])
            or not all(math.isfinite(v) and v >= 0 for v in info["drift"])
        ):
            raise ValueError("Invalid reconstructed weights")
    for panel in (data["training"], *data["held"].values()):
        if set(panel) != modes or any(
            len(values) != a.COUNT
            or any(
                len(pair) != 2 or not all(math.isfinite(v) and v >= 0 for v in pair)
                for pair in values
            )
            for values in panel.values()
        ):
            raise ValueError("Invalid response check")
    for panel in data["scores"].values():
        if set(panel) != modes:
            raise ValueError("Missing intervention")
        for score in panel.values():
            if (
                len(score["weakest"]) != 12
                or not all(map(math.isfinite, score["weakest"]))
                or len(score["counts"]) != 3
                or not all(0 <= score["all"] <= n <= 12 for n in score["counts"])
            ):
                raise ValueError("Invalid triplet")


def fit(kind):
    import torch

    torch.set_num_threads(2)
    cfg = config(kind)
    msg = json.load(sys.stdin)
    payload = msg["payload"]
    if (
        msg["config"] != cfg
        or digest(payload) != msg["digest"]
        or set(payload["transfer"]) != set(DIRECTIONS)
    ):
        raise ValueError("Stale generation")
    with s.card_focus.deployed(f.MODELS[kind]) as (engine, gg), torch.no_grad():
        if checksum(f.model(cfg["source"])) != cfg["base"]:
            raise ValueError("Changed model")
        training = ar.targets(engine.tok, payload["training"])
        transfer = {
            tag: r.batch_prompts(engine, items, payload["transfer"][tag])
            for tag, items in panels().items()
        }
        data = evaluate(
            engine,
            gg,
            cfg,
            training,
            transfer,
            [q["gold"].split()[0] for q in ar.lessons()],
        )
    data.update(work_digest=msg["digest"], training_digest=digest(payload["training"]))
    if config(kind) != cfg:
        raise ValueError("Source changed")
    validate(cfg, data)
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed reconstruction")
    validate(doc["config"], doc["data"])
    return doc["data"]


def job(kind):
    from campaign import Work

    return Work(
        "action-refit-" + kind,
        marker(kind),
        ("python3", "-u", "memory_watch.py", "action_refit.py", "generate", kind),
        (af.marker(kind),),
    )


def compare_cases(fitted, pooled, field, count):
    from card_order_report import contrast

    def rates(values):
        return [
            100 * sum(item[0] == name for item in values) / count
            for name in g.book.TOPICS
        ]

    left, right = fitted[field], pooled[field]
    return [
        len(left - right),
        len(left & right),
        len(right - left),
        *contrast(rates(left), rates(right)),
    ]


def report():
    import layer_reserve as reserve
    from card_order_report import contrast

    conditions, fixed, probes, trials, reserve_rows = [], [], [], [], []
    matched_probes, matched_trials = [], []
    for kind in f.MODELS:
        if not marker(kind).exists():
            continue
        data = checked(kind)
        scores = data["scores"]
        parent, full, protected = a.source(kind), ar.arms(kind)[0], af.arms(kind)[0]
        conditions.append(
            row(
                kind.title(),
                "Yes"
                if data["training_digest"] == af.checked(kind)["training_digest"]
                else "No",
                *[f"{mean(data['edits'][k]['norm']):.4f}" for k in arms(kind)],
                f"{data['edits'][arms(kind)[0]]['bytes']:,}",
            )
        )

        def margins(mode, scores=scores):
            first, second = (scores[tag][mode]["weakest"] for tag in DIRECTIONS)
            return [(x + y) / 2 for x, y in zip(first, second, strict=True)]

        matched_probes.append(
            row(kind.title(), *contrast(margins("request"), margins("average")))
        )
        for mode, k in zip(
            ("parent", "full", "protected", *MODES),
            (parent, full, protected, *arms(kind)),
            strict=True,
        ):
            name = f.FILES[k]
            training = data["training"][mode]
            held = [pair for tag in DIRECTIONS for pair in data["held"][tag][mode]]
            fixed.append(
                row(
                    name,
                    *(
                        f"{mean(pair[i] for pair in values):.4f}"
                        for values in (training, held)
                        for i in (0, 1)
                    ),
                )
            )
            left, right = (scores[tag][mode] for tag in DIRECTIONS)
            delta, _, interval = contrast(margins(mode), margins("protected"))
            probes.append(
                row(
                    name,
                    *(
                        x + y
                        for x, y in zip(left["counts"], right["counts"], strict=True)
                    ),
                    left["all"] + right["all"],
                    f"{mean(margins(mode)):+.3f}",
                    delta,
                    interval,
                )
            )
        for mode, limit in g.t.MODE.items():
            ready = [k for k in arms(kind) if g.marker(k, mode).exists()]
            if not ready or not all(
                g.marker(k, mode).exists() for k in (parent, protected, "teacher")
            ):
                continue
            baseline, original, teacher = (
                g.checked(k, mode)[0] for k in (protected, parent, "teacher")
            )
            outcomes = {k: g.checked(k, mode)[0] for k in ready}
            fitted, pooled = arms(kind)[:2]
            if fitted in outcomes and pooled in outcomes:
                for field, title, n in (
                    ("first", "First", 10),
                    ("minimal", "Complete", 10),
                    ("reading", "Reading", 2),
                ):
                    matched_trials.append(
                        row(
                            kind.title(),
                            limit,
                            title,
                            *compare_cases(
                                outcomes[fitted], outcomes[pooled], field, n
                            ),
                        )
                    )
            for k, v in outcomes.items():
                won = v["minimal"]
                trials.append(
                    row(
                        f.FILES[k],
                        limit,
                        len(v["first"]),
                        len(won),
                        len(baseline["minimal"] - won),
                        len(won - baseline["minimal"]),
                        len(original["minimal"] - won),
                        len(v["reading"]),
                        len(baseline["reading"] - v["reading"]),
                        len(teacher["minimal"] - won),
                    )
                )
        for k in arms(kind):
            if not all(
                reserve.marker(m).exists() for m in (parent, protected, "teacher", k)
            ):
                continue
            base, prior, teacher, edited = (
                reserve.checked(m) for m in (parent, protected, "teacher", k)
            )
            for i, label in enumerate(("Pairs /112", "Games /24")):
                reserve_rows.append(
                    row(
                        f.FILES[k],
                        label,
                        len(base[i]),
                        len(prior[i]),
                        len(edited[i]),
                        len(base[i] - edited[i]),
                        len(edited[i] - base[i]),
                        len(teacher[i] - edited[i]),
                    )
                )
    if not fixed:
        return []
    lines = [
        "### Can the lost search response be rebuilt while protecting verdicts?",
        "",
        "The [constrained fit](ACTIVATIONS.md#can-the-lost-search-response-be-rebuilt-while-protecting-verdicts) uses 96 request states. Same work checks the complete training prefix fingerprint against the protection run. The three ratios compare the size of each added correction with the full command update, averaged across four layers after export. Adapter bytes exclude the unchanged base.",
        "",
        "| Width | Same work | Fitted | Average target | Reversed | Adapter bytes |",
        "|---|---|---:|---:|---:|---:|",
        *conditions,
        "",
        "On fixed inputs, lower is better in every column. Request error compares the response of the edit against the full command update. Verdict change measures the residual response where no update is desired. Each is a ratio of output norms relative to the full update on the corresponding states. The new panel changes aliases, records and wording but reuses the measurement collection.",
        "",
        "| Adapter | Training request error | Training verdict change | New request error | New verdict change |",
        "|---|---:|---:|---:|---:|",
        *fixed,
        "",
        "For the new panel, hold the original student's generated work fixed and run the reloaded weights. Triplets require all three first tokens to be correct. Compare the weakest margin with the verdict-protected adapter, pairing opposite comparison directions before resampling twelve exhibits. This first-token diagnostic leaves the remaining command and actual tool execution untested.",
        "",
        "| Adapter | Card /24 | Web /24 | Verdict /24 | Triplets /24 | Margin | Change | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *probes,
        "",
        "Compare fitting individual requests with fitting their pooled mean at equal correction norm. Positive counts exhibits with a better weakest margin. The interval describes resampling the twelve exhibits, with both directions kept together.",
        "",
        "| Width | Individual minus pooled | Positive /12 | 95% interval |",
        "|---|---:|---:|---|",
        *matched_probes,
        "",
    ]
    if trials:
        lines += [
            "Live tool trials return to the earlier independent catalog. Each student generates work and executes its own commands. Lost and gained compare complete tasks against the protected adapter. Original lost uses the adapter before full command training. Reading lost compares the same 24 reading controls against protection alone.",
            "",
            "| Adapter | Tokens | First /120 | Complete /120 | Lost | Gained | Original lost | Reading /24 | Reading lost | Teacher missed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *trials,
            "",
        ]
    if matched_trials:
        lines += [
            "For live trials compare individual targets with their pooled mean on the same tasks. The change is the difference in success rates in percentage points. Keep all questions for each exhibit together. Positive counts exhibits favoring individual targets.",
            "",
            "| Width | Tokens | Task | Individual only | Both | Pooled only | Change | Positive /12 | 95% interval |",
            "|---|---:|---|---:|---:|---:|---:|---:|---|",
            *matched_trials,
            "",
        ]
    if reserve_rows:
        lines += [
            "For unaided pairs and games, count losses and gains against the original adapter at that width.",
            "",
            "| Adapter | Task | Original | Protected | Refit | Lost | Gained | Teacher missed |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *reserve_rows,
            "",
        ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "fit"))
    parser.add_argument("kind", choices=f.MODELS)
    args = parser.parse_args()
    (fit if args.action == "fit" else generate)(args.kind)
