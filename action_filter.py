"""Remove the part of a teacher-command update active on complete evidence."""

import argparse
import json
import math
import random
import subprocess
import sys
from statistics import mean

import action_recovery as ar
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

a, f, r, p, d, s, g = ar.a, ar.f, ar.r, ar.p, ar.d, ar.s, ar.g
SEED = 836417
MODES = ("read", "request", "mixed", "scale")


def arms(kind):
    return [f"filter-{kind}-{mode}" for mode in MODES]


def marker(kind):
    return ar.marker(kind).with_name("filtered.json")


def groups(labels):
    indices = {
        name: [i for i, v in enumerate(labels) if v == name] for name in a.LABELS
    }
    if len(labels) != 192 or any(len(v) != 48 for v in indices.values()):
        raise ValueError("Unbalanced command lessons")
    rng = random.Random(SEED)
    return {
        "read": sorted(indices["YES"] + indices["NO"]),
        "request": sorted(indices["FACT"] + indices["WEB"]),
        "mixed": sorted(i for v in indices.values() for i in rng.sample(v, 24)),
    }


def config(kind):
    parent = ar.config(kind)
    full = ar.arms(kind)[0]
    info = ar.checked(kind)["edits"][full]
    return {
        **parent,
        "version_filter": 1,
        "full": full,
        "full_sha": info["sha256"],
        "filter_seed": SEED,
    }


def work_payload(cfg, transfer=None):
    with r.generator(cfg) as engine:
        prompts = [(q["system"], q["user"]) for q in ar.lessons()]
        work = r.generate_work(engine, r.encode_prompts(engine.client, prompts))
        r.check_work(work["output"], ar.EXAMPLES)
        if transfer is None:
            panels = {key: r.capture(engine, key) for key in a.SETS[1:]}
        else:
            panels = {
                key: r.generate_work(engine, r.encode_prompts(engine.client, prompts))
                for key, (prompts, _) in transfer.items()
            }
    return {"training": work, "transfer": panels}


def generate(kind):
    cfg = config(kind)
    payload = work_payload(cfg)
    subprocess.run(
        ["./torch-run", "action_filter.py", "fit", kind],
        input=json.dumps(
            {"config": cfg, "payload": payload, "digest": digest(payload)}
        ).encode(),
        check=True,
    )
    checked(kind)


def filter_layer(parent, learned, states, guards, subsets):
    """Project the change alone. Keep the old guard subspace protected."""
    import torch

    w, b = parent
    if not b.equal(learned[1]) or w.equal(learned[0]):
        raise ValueError("Expected input-only update")
    shift = learned[0].float() - w.float()
    basis = p.basis(guards)
    clean = p.project(shift, basis)
    remaining = p.project(states.float(), basis)
    changes, ranks = {}, {}
    for key in MODES[:-1]:
        q = p.basis(remaining[subsets[key]])
        changes[key] = p.project(clean, q)
        ranks[key] = q.shape[1]
    changes["scale"] = shift * (changes["read"].norm() / shift.norm())
    ranks["scale"] = 0
    params, stats = {}, {}

    def energy(x, delta):
        return ((x.float() @ delta.T) @ b.float().T).norm()

    for key, delta in changes.items():
        x = (w.float() + delta).to(w)
        actual = x.float() - w.float()
        if not torch.isfinite(x).all() or w.equal(x):
            raise ValueError("Empty or nonfinite projection")
        params[key] = (x, b)
        stats[key] = {
            "rank": ranks[key],
            "norm": float(actual.norm() / shift.norm()),
            **{
                label: float(
                    energy(states[subsets[label]], actual)
                    / energy(states[subsets[label]], shift).clamp_min(1e-10)
                )
                for label in ("read", "request")
            },
        }
    return params, stats


def training_states(engine, gg, cfg, examples, probe):
    sites = cfg["layers"]["best"]
    parent = f.r.b.load_adapter(gg, f.path(cfg["source"]), cfg["adapter"], cfg["width"])
    full = f.r.b.load_adapter(gg, f.path(cfg["full"]), cfg["full_sha"], cfg["width"])
    for i, ((x, y), (u, v)) in enumerate(zip(parent, full, strict=True)):
        if not y.equal(v) or (not x.equal(u)) != (i in sites):
            raise ValueError("Unexpected source edit")
    opening = [prompt for batch in ar.examples(examples, "work") for prompt, _ in batch]
    if len(opening) != ar.EXAMPLES:
        raise ValueError("Unmatched capture")

    def last(batch):
        return s.n.base.s.last(engine, batch)

    base_logits = last(probe)
    with d.install(engine, parent):
        original = last(probe)
        guards = p.capture(engine, p.encode(engine.tok, p.guards()), sites)
        states = p.capture(engine, opening, sites)
        if not original.equal(last(probe)):
            raise ValueError("Capture changed the parent")
    return parent, full, guards, states, base_logits, original


def evaluate(engine, gg, cfg, examples, panels, labels):
    import torch

    kind = f.family(cfg["source"])
    sites = cfg["layers"]["best"]
    indices = groups(labels)
    probe = panels[a.SETS[1]][0]

    def last(batch):
        return s.n.base.s.last(engine, batch)

    parent, full, guards, states, base_logits, original = training_states(
        engine, gg, cfg, examples, probe
    )
    variants = {mode: list(parent) for mode in MODES}
    details = {mode: [] for mode in MODES}
    for i in sites:
        params, stats = filter_layer(parent[i], full[i], states[i], guards[i], indices)
        for mode in MODES:
            variants[mode][i] = params[mode]
            details[mode].append(stats[mode])
    restored = {"parent": parent, "full": full}
    edits = {}
    for mode, k in zip(MODES, arms(kind), strict=True):
        path = f.path(k)
        path.parent.mkdir(parents=True, exist_ok=True)
        with d.install(engine, variants[mode]):
            before = last(probe)
        saved = d.export(gg, path, variants[mode])
        with d.install(engine, saved):
            if not torch.equal(last(probe), before):
                raise ValueError("Changed predictions after export")
        restored[mode] = saved
        edits[k] = {
            "bytes": path.stat().st_size,
            "sha256": checksum(path),
            "layers": sites,
            "details": details[mode],
            "drift": p.drift(saved, parent, guards),
        }
    scores = {}
    layers = s.n.base.core.layers_of(engine)
    tokens = a.token_ids(engine)
    for name, (inputs, _, gold) in panels.items():
        results = {}
        for label, params in restored.items():
            with d.install(engine, params):
                results[label] = a.score(last(inputs), gold, tokens)
            if label == "parent":
                continue
            delta = {
                i: (params[i][0].float() - parent[i][0].float(), parent[i][1])
                for i in sites
            }
            with d.install(engine, parent):
                with a.o.positions(layers, inputs[1], sites, extra=delta):
                    results[label + "-last"] = a.score(last(inputs), gold, tokens)
                if not original.equal(last(probe)):
                    raise ValueError("Boundary intervention failed to roll back")
            if not base_logits.equal(last(probe)):
                raise ValueError("Adapter failed to roll back")
        scores[name] = results
        print(name, {k: x["all"] for k, x in results.items()}, flush=True)
    return {"edits": edits, "scores": scores}


def validate(cfg, data):
    keys = arms(f.family(cfg["source"]))
    if (
        set(data["edits"]) != set(keys)
        or len({v["sha256"] for v in data["edits"].values()}) != len(MODES)
        or set(data["scores"]) != set(a.SETS[1:])
        or len(data["training_digest"]) != 64
        or len(data["work_digest"]) != 64
    ):
        raise ValueError("Incomplete intervention")
    for key in keys:
        meta = data["edits"][key]
        path = f.path(key)
        if (
            meta["layers"] != cfg["layers"]["best"]
            or meta["bytes"] != f.path(cfg["source"]).stat().st_size
            or meta["bytes"] != path.stat().st_size
            or meta["sha256"] != checksum(path)
            or len(meta["details"]) != a.COUNT
            or len(meta["drift"]) != a.COUNT
            or not all(math.isfinite(v) and v >= 0 for v in meta["drift"])
        ):
            raise ValueError("Bad adapter")
        for rec in meta["details"]:
            if not (
                rec["rank"] == 0 if key.endswith("-scale") else 0 < rec["rank"] <= 96
            ) or not all(
                math.isfinite(rec[k]) and rec[k] >= 0
                for k in ("norm", "read", "request")
            ):
                raise ValueError("Bad fixed-state test")
    expected = {"parent", "full", *MODES} | {x + "-last" for x in ("full", *MODES)}
    for scores in data["scores"].values():
        if set(scores) != expected:
            raise ValueError("Missing intervention scores")
        for item in scores.values():
            if (
                len(item["counts"]) != 3
                or not all(0 <= item["all"] <= v <= 12 for v in item["counts"])
                or len(item["weakest"]) != 12
                or not all(map(math.isfinite, item["weakest"]))
            ):
                raise ValueError("Invalid triplet scores")


def fit(kind):
    import torch

    torch.set_num_threads(2)
    msg = json.load(sys.stdin)
    cfg = config(kind)
    payload = msg["payload"]
    if (
        msg["config"] != cfg
        or digest(payload) != msg["digest"]
        or set(payload["transfer"]) != set(a.SETS[1:])
    ):
        raise ValueError("Work inputs changed")
    with s.card_focus.deployed(f.MODELS[kind]) as (engine, gg), torch.no_grad():
        if checksum(f.model(cfg["source"])) != cfg["base"]:
            raise ValueError("Deployment changed")
        inputs = ar.targets(engine.tok, payload["training"])
        panels = {k: r.batch(engine, k, v) for k, v in payload["transfer"].items()}
        data = evaluate(
            engine,
            gg,
            cfg,
            inputs,
            panels,
            [q["gold"].split()[0] for q in ar.lessons()],
        )
    data.update(work_digest=msg["digest"], training_digest=digest(payload["training"]))
    if config(kind) != cfg:
        raise ValueError("Changed source")
    validate(cfg, data)
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed intervention")
    validate(doc["config"], doc["data"])
    return doc["data"]


def job(kind):
    from campaign import Work

    return Work(
        "action-filter-" + kind,
        marker(kind),
        ("python3", "-u", "memory_watch.py", "action_filter.py", "generate", kind),
        (ar.marker(kind),),
    )


def restored_cases(parent, full, edited):
    """Count exact cases recovered or lost when filtering a learned update."""
    lost = parent - full
    added = full - parent
    return [
        len(lost),
        len(lost & edited),
        len(added),
        len(added & edited),
        len((parent & full) - edited),
        len(edited - (parent | full)),
    ]


def report():
    import layer_reserve as reserve
    from card_order_report import contrast

    projected, tests, live, unaided, recovery = [], [], [], [], []
    for kind in f.MODELS:
        if not marker(kind).is_file():
            continue
        record = checked(kind)
        full = ar.arms(kind)[0]
        original = a.source(kind)
        same = record["training_digest"] == ar.checked(kind)["work_digest"]
        names = {"parent": kind.title() + ", original", "full": f.RECOVERY[full]}
        for mode, k in zip(MODES, arms(kind), strict=True):
            names[mode] = f.FILTERED[k]
            meta = record["edits"][k]
            details = meta["details"]
            projected.append(
                row(
                    names[mode],
                    "Yes" if same else "No",
                    min(v["rank"] for v in details),
                    *(
                        f"{mean(v[n] for v in details):.4f}"
                        for n in ("norm", "read", "request")
                    ),
                    f"{max(meta['drift']):.2e}",
                    f"{meta['bytes']:,}",
                )
            )
        scores = record["scores"]
        for key, label in names.items():
            left, right = (scores[group][key] for group in a.SETS[1:])
            fixed = a.paired(scores, key if key == "parent" else key + "-last")
            both = a.paired(scores, key)
            change, _, interval = contrast(both, a.paired(scores, "full"))
            tests.append(
                row(
                    label,
                    *(
                        x + y
                        for x, y in zip(left["counts"], right["counts"], strict=True)
                    ),
                    left["all"] + right["all"],
                    f"{mean(fixed):+.3f}",
                    f"{mean(both):+.3f}",
                    change,
                    interval,
                )
            )
        for mode, limit in g.t.MODE.items():
            ready = [k for k in arms(kind) if g.marker(k, mode).is_file()]
            if not ready or not all(
                g.marker(k, mode).is_file() for k in ("teacher", original, full)
            ):
                continue
            teacher, base, source = (
                g.checked(k, mode)[0] for k in ("teacher", original, full)
            )
            for k in ready:
                run = g.checked(k, mode)[0]
                first = ar.first_actions(read(g.marker(k, mode))["data"]["rows"])
                won = run["minimal"]
                for field, label in (("reading", "Reading"), ("minimal", "Complete")):
                    recovery.append(
                        row(
                            f.FILTERED[k],
                            limit,
                            label,
                            *restored_cases(base[field], source[field], run[field]),
                        )
                    )
                live.append(
                    row(
                        f.FILTERED[k],
                        limit,
                        len(run["first"]),
                        len(won),
                        len(base["minimal"] - won),
                        len(won - base["minimal"]),
                        len(source["minimal"] - won),
                        len(won - source["minimal"]),
                        first[3],
                        len(run["reading"]),
                        len(teacher["minimal"] - won),
                    )
                )
        for k in arms(kind):
            if not all(
                reserve.marker(x).is_file() for x in (original, full, k, "teacher")
            ):
                continue
            base, source, edit, teacher = (
                reserve.checked(x) for x in (original, full, k, "teacher")
            )
            for i, task in enumerate(("Pairs /112", "Games /24")):
                unaided.append(
                    row(
                        f.FILTERED[k],
                        task,
                        len(base[i]),
                        len(source[i]),
                        len(edit[i]),
                        len(base[i] - edit[i]),
                        len(edit[i] - base[i]),
                        len(teacher[i] - edit[i]),
                    )
                )
    if not projected:
        return []
    lines = [
        "### Can we keep the search update away from complete evidence?",
        "",
        "The [projection test](ACTIVATIONS.md#can-we-keep-the-search-update-away-from-complete-evidence) starts with the full command edit. Same work checks whether regenerating the 192 training prefixes reproduced their earlier fingerprint. Rank gives the minimum number of protected directions added per layer. Norm, verdict and request show the fractions of the original change remaining in the input weights and in adapter outputs on the two sets of fixed training states. Each averages four layer ratios after rounding. Drift is the largest relative change on the earlier guard inputs.",
        "",
        "| Fit | Same work | Rank | Norm | Verdict | Request | Drift | Adapter bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *projected,
        "",
        "Hold generated work fixed on the transfer triplets. Counts use the first token with the saved edit. Last applies the change at the closing position alone. All positions uses the reloaded weights throughout. Both report the average margin on the weakest decision. The change compares the saved edit with training the full command after work. Pair both directions for each of twelve exhibits before bootstrap resampling.",
        "",
        "| Fit | Card /24 | Web /24 | Verdict /24 | Triplets /24 | Last | All positions | Change | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        *tests,
        "",
    ]
    if live:
        lines += [
            "Independent tool trials regenerate all work. Lost and gained count complete tasks against either the original adapter or the full command edit. Unneeded counts first calls on reading controls. Teacher missed counts the teacher's complete tasks lost by the student at the same allowance.",
            "",
            "| Fit | Tokens | First /120 | Complete /120 | Original lost | Original gained | Full lost | Full gained | Unneeded /24 | Reading /24 | Teacher missed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *live,
            "",
            "Track individual tasks from the original adapter through the full command edit to the filtered edit. Restored counts earlier losses recovered. Kept counts gains retained. Broken counts tasks both earlier models passed and the filter lost. New counts tasks both earlier models failed and the filter solved.",
            "",
            "| Fit | Tokens | Test | Full lost | Restored | Full gained | Kept | Broken | New |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
            *recovery,
            "",
        ]
    if unaided:
        lines += [
            "On unaided pairs and games, losses and gains compare the filtered update with the original adapter before full command training.",
            "",
            "| Fit | Task | Original | Full | Filtered | Lost | Gained | Teacher missed |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *unaided,
            "",
        ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "fit"))
    parser.add_argument("kind", choices=f.MODELS)
    args = parser.parse_args()
    (fit if args.action == "fit" else generate)(args.kind)
