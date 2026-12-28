"""Find and fit missing-evidence signals at the end of the work field."""

import argparse
import math
import random
from contextlib import contextmanager
from statistics import mean

import gate_trial as g
import order_reflect as o
from binding_portable import checksum
from followups import row as table_row
from inquiry import write
from skills_probe import digest
from width_study import read

f, s, d = o.f, o.s, o.d
SEED = 402659
RIDGE = 0.02
LABELS = ("FACT", "WEB", "YES", "NO")
COUNT = 4
SETS = ("training", "transfer", "reverse")


def marker(kind):
    return f.marker(kind).with_name("action-bridge.json")


def source(kind):
    return next(k for k in f.PRIMARY if f.family(k) == kind)


def arms(kind):
    return [k for k in f.ACTION if f.family(k) == kind]


def examples(group):
    if group not in SETS:
        raise ValueError("Unknown action panel")
    train = group == "training"
    book = f.e.task if train else g.book
    cat = read(f.e.SNAPSHOT if train else g.h.x.h.SNAPSHOT)
    if train:
        questions = {(q["name"], q["above"]): q for q, *_ in f.lessons()}
    else:
        questions = {
            (q["name"], q["above"]): q for q in g.panel() if q["need"] == "read"
        }
    names = list(book.TOPICS)
    out, gold = [], []
    for i, name in enumerate(names):
        q = questions[name, (i < 6 if train else (i % 2 == 0) ^ (group == "reverse"))]
        month = q["month"]
        wrong = next(
            book.MONTHS[n]
            for n in names[i + 1 :] + names[:i]
            if f.e.target({**q, "month": book.MONTHS[n]}, cat) != f.e.target(q, cat)
        )
        other, spare = names[(i + 1) % 12], names[(i + 5) % 12]
        for primary, seen, label in (
            (other, month, "FACT"),
            (name, wrong, "WEB"),
            (name, month, f.e.target(q, cat)),
        ):
            cards = [primary, spare]
            if ((i // 2) % 2 == 1) ^ (group == "reverse"):
                cards.reverse()
            out.append(
                g.h.x.render({**q, "others": cards, "observation": seen}, [], cat, book)
            )
            gold.append(label)
    if len(set(out)) != 36 or set(gold) != set(LABELS):
        raise ValueError("Incomplete triplets")
    return out, gold


def config(kind):
    k = source(kind)
    base = f.config(kind)
    return {
        "version": 1,
        "source": k,
        "adapter": f.info(k)["sha256"],
        "base": base["base"],
        "width": base["width"],
        "seed": SEED,
        "ridge": RIDGE,
        "count": COUNT,
        "guidance": digest(g.e.guidance()),
        "panels": digest([examples(v) for v in SETS]),
    }


def select(gains):
    if len(gains) != f.h.m.N or not all(map(math.isfinite, gains)):
        raise ValueError("Incomplete site search")
    best = sorted(
        sorted(range(len(gains)), key=gains.__getitem__, reverse=True)[:COUNT]
    )
    other = sorted(
        random.Random(SEED).sample(
            [i for i in range(len(gains)) if i not in best], COUNT
        )
    )
    return {"best": best, "random": other}


def center(values):
    if values.ndim != 2 or len(values) % 3:
        raise ValueError("Expected three evidence states per prompt")
    rows = values.reshape(-1, 3, values.shape[1])
    return (rows - rows.mean(1, keepdim=True)).reshape_as(values)


def correction(recipient, donor, matrix):
    # Only the input factor A changes. B and all base parameters remain fixed.
    import torch

    if donor.shape != recipient.shape or recipient.shape[1] != matrix.shape[1]:
        raise ValueError("Mismatched input activations")
    x, y, a = recipient.double(), donor.double(), matrix.double()
    diff = center((y - x) @ a.T)
    design = torch.cat((x, y))
    target = torch.cat((diff, torch.zeros_like(diff)))
    gram = design @ design.T
    gram.diagonal().add_(RIDGE * float(gram.diagonal().mean()))
    update = torch.linalg.solve(gram, target).T @ design
    if not torch.isfinite(update).all():
        raise ValueError("Unstable fit")
    return update.float()


def score(logits, labels, tokens):
    import torch

    if len(logits) != 36 or len(labels) != 36:
        raise ValueError("Wrong action panel")
    # Each triple contains exactly one card request, web request and verdict.
    scores = torch.stack([logits[:, sorted(tokens[k])].logsumexp(1) for k in LABELS], 1)
    choices = logits.argmax(1).tolist()
    expected = torch.tensor([LABELS.index(k) for k in labels], device=scores.device)
    right = scores.gather(1, expected[:, None]).squeeze(1)
    competitors = scores.scatter(1, expected[:, None], -torch.inf).amax(1)
    hits = [c in tokens[y] for c, y in zip(choices, labels, strict=True)]
    return {
        "weakest": (right - competitors).view(12, 3).amin(1).tolist(),
        "counts": [sum(hits[i::3]) for i in range(3)],
        "all": sum(all(hits[i : i + 3]) for i in range(0, 36, 3)),
    }


@contextmanager
def inject(layers, ends, baseline, donor, params, sites):
    # Replay one conditional difference in LoRA coordinates at the last position only.
    import torch

    idx = torch.arange(len(ends), device=ends.device)
    hooks = []

    def output(i):
        a, b = params[i]
        code = center((donor[i].float() - baseline[i].float()) @ a.float().T)
        offset = (d.ALPHA / d.RANK) * (code @ b.float().T)

        def add(module, args, out):
            after = out.clone()
            after[idx, ends] += offset.to(out)
            return after

        return add

    try:
        for i in sites:
            hooks.append(layers[i].mlp.down_proj.register_forward_hook(output(i)))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def batch(engine, group):
    import torch

    prompts, gold = examples(group)
    ids = g.e.pr.tokenize(engine.tok, prompts)["deliberating"]
    if any(seq[-1] != 34 for seq in ids):
        raise ValueError("Wrong work marker")

    def make(suffix):
        length = max(map(len, ids)) + len(suffix)
        return (
            torch.tensor(
                [
                    seq
                    + suffix
                    + [engine.tok.pad_token_id] * (length - len(seq) - len(suffix))
                    for seq in ids
                ],
                device="cuda",
            ),
            torch.tensor([len(seq) + len(suffix) - 1 for seq in ids], device="cuda"),
        )

    return make([35]), make([35, 6566, 1058]), gold


def token_ids(engine):
    tokens = {
        label: {
            engine.tok.encode(p + label, add_special_tokens=False)[0] for p in ("", " ")
        }
        for label in LABELS
    }
    if (
        tokens["WEB"] != set(f.h.WEB)
        or tokens["FACT"] != set(f.h.FACT)
        or len(set.union(*tokens.values())) != sum(map(len, tokens.values()))
    ):
        raise ValueError("Ambiguous action IDs")
    return tokens


def experiment(engine, gg, cfg, *, panels=None, files=None):
    import torch

    k = cfg["source"]
    source_params = f.r.b.load_adapter(gg, f.path(k), cfg["adapter"], cfg["width"])
    layers = s.n.base.core.layers_of(engine)
    tokens = token_ids(engine)

    def last(batch):
        return s.n.base.s.last(engine, batch)

    if panels is None:
        panels = {group: batch(engine, group) for group in SETS}
    if list(panels) != list(SETS):
        raise ValueError("Training must precede transfer")
    if files is None:
        files = arms(f.family(k))
    training = panels["training"][0]
    original = last(training)
    records = {}
    edits = {}
    for group, (bare, labelled, gold) in panels.items():
        x, y = {}, {}

        def measure(sites, bare=bare, x=x, y=y, gold=gold):
            with inject(layers, bare[1], x, y, source_params, sites):
                return score(last(bare), gold, tokens)

        with d.install(engine, source_params):
            with o.positions(layers, bare[1], range(len(layers)), capture=x):
                start = last(bare)
            with o.positions(layers, labelled[1], range(len(layers)), capture=y):
                donor = last(labelled)
            row = {
                "bare": score(start, gold, tokens),
                "labelled": score(donor, gold, tokens),
            }
            if group == "training":
                initial = mean(row["bare"]["weakest"])
                gains = []
                for i in range(len(layers)):
                    gains.append(mean(measure([i])["weakest"]) - initial)
                    if i % 5 == 0:
                        print("Measured", i, flush=True)
                chosen = select(gains)
                print("Frozen", chosen, flush=True)
                changes = {
                    i: correction(x[i], y[i], source_params[i][0])
                    for sites in chosen.values()
                    for i in sites
                }
            for name, sites in chosen.items():
                row[name] = measure(sites)
            if not torch.equal(last(bare), start) or not torch.equal(
                last(labelled), donor
            ):
                raise ValueError("Conditional activation rollback failed")
        if group == "training":
            for key in files:
                arm = key.split("-")[-1]
                group_sites = chosen["random" if arm == "random" else "best"]
                sign = -1 if arm == "reverse" else 1
                params = list(source_params)
                for i in group_sites:
                    a, b = params[i]
                    params[i] = ((a.float() + sign * changes[i]).to(a), b)
                path = f.path(key)
                path.parent.mkdir(parents=True, exist_ok=True)
                restored = d.export(gg, path, params)
                changed_sites = []
                for index, ((a0, b0), (a1, b1)) in enumerate(
                    zip(source_params, restored, strict=True)
                ):
                    if not b0.equal(b1):
                        raise ValueError("Output factor changed")
                    if not a0.equal(a1):
                        changed_sites.append(index)
                if changed_sites != group_sites:
                    raise ValueError(
                        "Changed inputs outside target layers or inactive edit"
                    )
                edits[key] = {
                    "sha256": checksum(path),
                    "bytes": path.stat().st_size,
                    "layers": group_sites,
                    "changed": sum(
                        int((params[i][0] != source_params[i][0]).sum())
                        for i in group_sites
                    ),
                }
                with d.install(engine, params):
                    altered = last(bare)
                with d.install(engine, restored):
                    if not torch.equal(last(bare), altered):
                        raise ValueError("Reloaded edit changed logits")
        for key, entry in edits.items():
            params = f.r.b.load_adapter(gg, f.path(key), entry["sha256"], cfg["width"])
            with d.install(engine, params):
                row[key] = score(last(bare), gold, tokens)
            if not torch.equal(last(training), original):
                raise ValueError("Failed weight restoration")
        records[group] = row
        print(group, {k: v["counts"] for k, v in row.items()}, flush=True)
    return {
        "single": gains,
        "selected": chosen,
        "edits": edits,
        "measurements": records,
    }


def validate(cfg, record, *, files=None):
    keys = arms(f.family(cfg["source"])) if files is None else files
    chosen = select(record["single"])
    if (
        chosen != record["selected"]
        or set(record["edits"]) != set(keys)
        or set(record["measurements"]) != set(SETS)
    ):
        raise ValueError("Unmatched fit")
    for key, value in record["edits"].items():
        path = f.path(key)
        if (
            value["bytes"] != path.stat().st_size
            or value["bytes"] != f.path(cfg["source"]).stat().st_size
            or checksum(path) != value["sha256"]
            or value["layers"]
            != chosen["random" if key.endswith("-random") else "best"]
            or not 0 < value["changed"] <= COUNT * d.RANK * cfg["width"]
        ):
            raise ValueError("Changed adapter size, content or support")
    for rows in record["measurements"].values():
        if set(rows) != {"bare", "labelled", "best", "random", *keys}:
            raise ValueError("Missing test")
        for r in rows.values():
            if (
                len(r["weakest"]) != 12
                or not all(map(math.isfinite, r["weakest"]))
                or len(r["counts"]) != 3
                or not all(0 <= r["all"] <= x <= 12 for x in r["counts"])
            ):
                raise ValueError("Invalid action statistics")


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale action edit")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run(kind):
    import torch

    torch.set_num_threads(2)
    cfg = config(kind)
    with s.card_focus.deployed(f.MODELS[kind]) as (engine, gg), torch.no_grad():
        if checksum(f.model(cfg["source"])) != cfg["base"]:
            raise ValueError("Unmatched base")
        data = experiment(engine, gg, cfg)
    if config(kind) != cfg:
        raise ValueError("Changed inputs")
    validate(cfg, data)
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def job(kind):
    from campaign import Work

    return Work(
        "action-bridge-" + kind,
        marker(kind),
        ("./torch-run", "action_bridge.py", kind),
        (f.marker(kind), g.h.x.h.SNAPSHOT),
    )


def paired(rows, arm):
    # Reverse switches the comparison direction and card order for the same names.
    x, y = (rows[group][arm]["weakest"] for group in SETS[1:])
    return [(a + b) / 2 for a, b in zip(x, y, strict=True)]


def intervals(kind, data, files):
    from card_order_report import contrast

    main, random_fit, reverse = files
    scores = data["measurements"]
    return [
        table_row(
            kind.title(), label, *contrast(paired(scores, arm), paired(scores, control))
        )
        for label, arm, control in (
            ("Activation vs original", "best", "bare"),
            ("Activation vs random", "best", "random"),
            ("Fit vs original", main, "bare"),
            ("Fit vs random", main, random_fit),
            ("Fit vs reversed", main, reverse),
        )
    ]


def interval_table(lines):
    return [
        "Positive changes favor the selected sites on the weakest decision in each triplet. Pair the same exhibit across both transfer panels, then resample twelve exhibits 2,000 times. The 95% intervals describe exhibit variation. They do not include variation in training, models or random layer sets.",
        "",
        "| Width | Comparison | Margin change | Improved /12 | 95% interval |",
        "|---|---|---:|---:|---|",
        *lines,
        "",
    ]


def report():
    lines, sites, comparisons = [], [], []
    for kind in f.MODELS:
        if not marker(kind).is_file():
            continue
        data = checked(kind)
        comparisons.extend(intervals(kind, data, arms(kind)))
        names = {
            "bare": "Original",
            "labelled": "Label supplied",
            "best": "Selected activation",
            "random": "Random activation",
            **{k: f.ACTION[k].split(", ")[1].capitalize() for k in arms(kind)},
        }
        for name, ids in data["selected"].items():
            record = data["measurements"]["training"]
            observed = mean(record[name]["weakest"]) - mean(record["bare"]["weakest"])
            sites.append(
                table_row(
                    kind.title(),
                    name,
                    ", ".join(map(str, ids)),
                    f"{sum(data['single'][i] for i in ids):+.3f}",
                    f"{observed:+.3f}",
                )
            )
        for key, title in names.items():
            first, second = (data["measurements"][group][key] for group in SETS[1:])
            changes = data["edits"].get(key)
            lines.append(
                table_row(
                    kind.title(),
                    title,
                    *(
                        x + y
                        for x, y in zip(first["counts"], second["counts"], strict=True)
                    ),
                    first["all"] + second["all"],
                    f"{mean(first['weakest'] + second['weakest']):+.3f}",
                    f"{changes['changed']:,}" if changes else "–",
                    f"{changes['bytes']:,}" if changes else "–",
                )
            )
    if not lines:
        return []
    return [
        "### Can a fixed-size weight edit recover the decision to search?",
        "",
        "On [three versions of each request](ACTIVATIONS.md#can-we-transfer-the-conditional-effect-of-the-response-label), the correct first action changes between asking for the card, looking up the measurement and giving a verdict. Each training score uses the smallest correct-action margin in the triplet. Sum adds the effects measured separately. Joint applies the four shifts together.",
        "",
        "| Width | Sites | Layers | Sum | Joint |",
        "|---|---|---|---:|---:|",
        *sites,
        "",
        "The independent catalog uses twelve other exhibits in both question directions. Counts require the top token across the vocabulary. All requires every first action in a triplet. The margin uses only the four action classes. We close the work field immediately. Activation interventions use matched records, while each exported file sees a single request. Only the label control gets the response label. Changed counts modified FP16 input coefficients. File size covers the adapter alone.",
        "",
        "| Width | Condition | Card /24 | Web /24 | Verdict /24 | All /24 | Margin | Changed | Bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        *interval_table(comparisons),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=f.MODELS)
    run(parser.parse_args().kind)
