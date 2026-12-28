"""Causal localization of the month copied into a web request, with rollback."""

import argparse
import math
from contextlib import contextmanager
from types import SimpleNamespace

import block_trade as z
import gate_trial as g
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

ALIAS = (
    "Shale",
    "Basalt",
    "Dolomite",
    "Marble",
    "Granite",
    "Limestone",
    "Flint",
    "Slate",
    "Pumice",
    "Gneiss",
    "Travertine",
    "Quartzite",
)
PANELS = ("original", "repeat")
GAINS = {"lower": 0.75, "raise": 1.25}
SITES = tuple(
    f"{kind}-{layer}" for kind in ("attention", "mlp") for layer in range(z.b.f.N)
)
SOURCE = z.keys(24, "14B-matched")[0]
FILES = tuple(z.keys(n, guide)[0] for n in z.t.WIDTHS for guide in z.actions.GUIDES)


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown diagnostic")
    return z.t.ROOT / "month" / (k + ".json")


def examples(label):
    if label not in PANELS:
        raise ValueError("Unknown panel")
    cat = read(g.h.x.h.SNAPSHOT)
    g.inputs(cat)
    table = {(q["name"], q["above"], q["condition"]): q for q in g.panel()}
    names = g.book.TOPICS
    if len(set(ALIAS) - set(names)) != 12:
        raise ValueError("Alias overlap")
    month = {a: g.book.MONTHS[names[(i + 4) % 12]] for i, a in enumerate(ALIAS)}
    fresh = SimpleNamespace(
        TOPICS=ALIAS,
        CARDS=[
            f"{name} exhibit. Sample month {month[name]}. Catalog card {612 + 5 * i}."
            for i, name in enumerate(ALIAS)
        ],
    )
    result = []
    for i, name in enumerate(names):
        for side in (True, False):
            clean, wrong = [table[name, side, state] for state in ("card", "mismatch")]
            if clean["others"] != wrong["others"] or clean["q"] != wrong["q"]:
                raise ValueError("Unpaired questions")
            if label == "original":
                correct, foil = clean["month"], wrong["observation"]
                prompts = [g.render(q, [], cat) for q in (clean, wrong)]
            else:
                subject = ALIAS[i]
                correct, foil = month[subject], month[ALIAS[i ^ 1]]
                cards = [ALIAS[names.index(k)] for k in reversed(clean["others"])]
                op = "at least" if side else "below"
                q = f"Was the worldwide maximum earthquake magnitude {op} 7.2 during the sample month for {subject}? Use the exhibit card."
                prompts = [
                    g.h.x.render(
                        {
                            "others": cards,
                            "observation": obs,
                            "q": q,
                            "name": subject,
                            "month": correct,
                        },
                        [],
                        cat,
                        fresh,
                    )
                    for obs in (None, foil)
                ]
            if (cat[correct]["magnitude"] >= 7.2) == (cat[foil]["magnitude"] >= 7.2):
                raise ValueError("Different answers required")
            result.extend((p, correct, foil) for p in prompts)
    if len({p for p, _, _ in result}) != 48:
        raise ValueError("Incomplete panel")
    return result


def inputs(tok, label, device="cuda"):
    import torch

    rows = examples(label)
    prefix = g.e.pr.tokenize(tok, [p for p, _, _ in rows])["direct"]
    seqs, targets = [], []
    for p, (_, m, other) in zip(prefix, rows, strict=True):
        a, b = [
            tok.encode(" WEB " + value, add_special_tokens=False)
            for value in (m, other)
        ]
        j = next((i for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v), None)
        if j is None or len(a) != len(b) or j < 1:
            raise ValueError("No shared command prefix")
        seqs.append(p + a[:j])
        targets.append([a[j], b[j]])
    if not all(
        targets[i] == targets[i ^ 1] == targets[i ^ 2] for i in range(len(rows))
    ):
        raise ValueError("Changed token pair")
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(seq) for seq in seqs],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    return (
        ids.to(device),
        torch.tensor([len(x) - 1 for x in seqs], device=device),
        torch.tensor(targets, device=device),
    )


def module(engine, site):
    kind, idx = site.split("-")
    layer = z.t.core.layers_of(engine)[int(idx)]
    return layer.self_attn.o_proj if kind == "attention" else layer.mlp.down_proj


@contextmanager
def swap(target, ends, stride):
    import torch

    if len(ends) % 4 or stride not in (1, 2):
        raise ValueError("Broken comparisons")

    def apply(_, args, out):
        if out.ndim != 3 or len(out) != len(ends):
            raise ValueError("Unrecognized projection shape")
        new = out.clone()
        rows = torch.arange(len(out), device=out.device)
        new[rows, ends] = out[rows, ends][rows ^ stride]
        return new

    handle = target.register_forward_hook(apply)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def scale(target, gain):
    import torch

    if (
        gain not in GAINS.values()
        or target.weight.requires_grad
        or target.bias is not None
    ):
        raise ValueError("Expected a frozen bias-free projection")
    w = target.weight
    with torch.no_grad():
        copy = w.detach().clone()
        try:
            w.copy_(copy * gain)
            if not torch.isfinite(w).all() or torch.equal(w, copy):
                raise ValueError("Invalid matrix intervention")
            yield
        finally:
            w.copy_(copy)
            if not torch.equal(w, copy):
                raise ValueError("Rollback failed")


def readout(engine, batch, *, record_foil=False):
    import torch

    ids, ends, options = batch
    scores = z.w.logits(
        engine, (ids, (torch.arange(len(ids), device=ids.device), ends))
    )
    a, b = scores.gather(1, options).unbind(1)
    best = scores.argmax(1)
    result = {
        "pair": digest([a.tolist(), b.tolist()]),
        "margin": (a - b).tolist(),
        "correct": (best == options[:, 0]).tolist(),
    }
    if record_foil:
        result["foil"] = (best == options[:, 1]).tolist()
    return result


def effect(base, result):
    changes = [y - x for x, y in zip(base["margin"], result["margin"], strict=True)]
    rescue = z.average(changes[1::2])
    damage = -z.average(changes[::2])
    return [(rescue + damage) / 2, rescue, damage, z.average(list(map(abs, changes)))]


def choose(base, scan):
    if set(scan) != set(SITES):
        raise ValueError("Incomplete scan")
    values = {s: effect(base, scan[s])[0] for s in SITES}
    best = max(SITES, key=values.get)
    quiet = min(
        (s for s in SITES if s != best and s.split("-")[0] == best.split("-")[0]),
        key=lambda s: abs(values[s]),
    )
    return [best, quiet]


def probe(engine, batch, selected=None, adjacent=()):
    raw = readout(engine, batch)
    scan = {}
    for site in SITES if selected is None else selected:
        with swap(module(engine, site), batch[1], 1):
            scan[site] = readout(engine, batch)
        if site.endswith(("-0", "-12", "-25")):
            print("Measured", site, flush=True)
    selected = selected or choose(raw, scan)
    control = {}
    edits = {}
    for site in selected:
        target = module(engine, site)
        with swap(target, batch[1], 2):
            control[site] = readout(engine, batch)
        edits[site] = {}
        for name, gain in GAINS.items():
            with scale(target, gain):
                edits[site][name] = readout(engine, batch)
        if readout(engine, batch) != raw:
            raise ValueError("Unrestored logits")
    result = {
        "raw": raw,
        "scan": scan,
        "control": control,
        "edits": edits,
        "selected": selected,
    }
    if adjacent:
        result["adjacent"] = {}
        for site in adjacent:
            with swap(module(engine, site), batch[1], 1):
                result["adjacent"][site] = readout(engine, batch)
        if readout(engine, batch) != raw:
            raise ValueError("Neighbor exchange changed the baseline")
    return result


TOKENS = {
    "original": "7600861fa65b6fc521f99ce1fcfe19f2314462e6e231f5c96746ecc916981330",
    "repeat": "9f85ed1d73618cf38158fe2e14887420dac748fdc7a9b42f0b78e763ad8955ee",
}


def config(k):
    marker(k)
    return {
        "protocol": 1,
        "key": k,
        "model": z.checked(k)["sha256"],
        "gains": GAINS,
        "panels": {p: digest(examples(p)) for p in PANELS},
        "tokens": TOKENS,
        "selection": None if k == SOURCE else read(marker(SOURCE))["digest"],
    }


def verify(k, doc, cfg):
    expected = None if k == SOURCE else checked(SOURCE)["original"]["selected"]
    return verify_panels(doc, cfg, expected)


def verify_panels(doc, cfg, expected, adjacent=()):
    data = doc["data"]
    if doc["spec"] != cfg or digest(data) != doc["digest"] or set(data) != set(PANELS):
        raise ValueError("Changed month experiment")
    for p in PANELS:
        rec = data[p]
        scan = rec["scan"]
        selected = rec["selected"]
        if set(scan) != set(SITES if expected is None else expected):
            raise ValueError("Unregistered scan")
        if expected is None:
            expected = choose(rec["raw"], scan)
        if (
            selected != expected
            or set(rec["control"]) != set(expected)
            or set(rec["edits"]) != set(expected)
        ):
            raise ValueError("Sites changed during replication")
        nearby = rec.get("adjacent", {})
        if set(nearby) != set(adjacent):
            raise ValueError("Changed neighboring sites")
        profiles = [
            rec["raw"],
            *scan.values(),
            *rec["control"].values(),
            *nearby.values(),
        ]
        for edits in rec["edits"].values():
            if set(edits) != set(GAINS):
                raise ValueError("Incomplete projection interventions")
            profiles.extend(edits.values())
        for item in profiles:
            if (
                len(item["pair"]) != 64
                or len(item["margin"]) != 48
                or len(item["correct"]) != 48
                or any(
                    not math.isfinite(v) or type(ok) is not bool or (ok and v < 0)
                    for v, ok in zip(item["margin"], item["correct"], strict=True)
                )
            ):
                raise ValueError("Invalid command margin")
    return data


def checked(k):
    return verify(k, read(marker(k)), config(k))


def run(k):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(k)
    selected = None if k == SOURCE else checked(SOURCE)["original"]["selected"]
    base = z.b.o.path(z.b.SOURCE)
    deployment = z.checked(k)
    if checksum(base) != deployment["parent"] or checksum(z.t.path(k)) != cfg["model"]:
        raise ValueError("Changed model")
    data = {}
    with (
        torch.no_grad(),
        card_focus.deployed(z.b.SOURCE) as (engine, gg),
        z.w.decoded(engine, gg, z.t.path(k), deployment["drop"], True),
    ):
        for p in PANELS:
            batch = inputs(engine.tok, p)
            if digest([x.tolist() for x in batch]) != TOKENS[p]:
                raise ValueError("Changed input tokens")
            data[p] = probe(engine, batch, selected)
            selected = data[p]["selected"]
            print(k, p, selected, flush=True)
    if checksum(z.t.path(k)) != cfg["model"]:
        raise ValueError("Changed student file")
    doc = {"spec": cfg, "data": data, "digest": digest(data)}
    verify(k, doc, config(k))
    write(marker(k), doc)
    checked(k)


def job(k):
    from campaign import Work

    refs = () if k == SOURCE else (marker(SOURCE),)
    return Work(
        "month-" + k,
        marker(k),
        ("./torch-run", "month_trace.py", k),
        (z.t.receipt(k), g.marker(k, "direct"), *refs),
    )


def transitions(base, trial, start):
    a = {i for i, v in enumerate(base["correct"][start::2]) if v}
    b = {i for i, v in enumerate(trial["correct"][start::2]) if v}
    return len(a), len(b), len(b - a), len(a - b)


def exhibit_counts(base, swap_result, control):
    def parts(start):
        return [
            {"margin": r["margin"][start : start + 4]}
            for r in (base, swap_result, control)
        ]

    comparisons = []
    for i in range(0, 48, 4):
        original, trial, other = parts(i)
        comparisons.append((effect(original, trial)[0], effect(original, other)[-1]))
    return sum(x > 0 for x, _ in comparisons), sum(x > y for x, y in comparisons)


def report():
    if not marker(SOURCE).exists():
        return []
    mapping, effects, swaps, edits = [], [], [], []
    for k in FILES:
        if not marker(k).exists():
            continue
        data = checked(k)
        name = z.t.FILES[k]
        for p in PANELS:
            rec = data[p]
            raw = rec["raw"]
            if k == SOURCE and p == "original":
                for label in SITES:
                    mapping.append(
                        row(
                            label,
                            *(f"{x:+.3f}" for x in effect(raw, rec["scan"][label])[:3]),
                        )
                    )
            for site, role in zip(rec["selected"], ("Selected", "Quiet"), strict=True):
                values = effect(raw, rec["scan"][site])
                ctrl = effect(raw, rec["control"][site])[-1]
                effects.append(
                    row(
                        name,
                        p,
                        role,
                        site,
                        *(f"{x:+.3f}" for x in values[:3]),
                        f"{ctrl:.3f}",
                        *exhibit_counts(raw, rec["scan"][site], rec["control"][site]),
                    )
                )
                swaps.append(
                    row(
                        name,
                        p,
                        site,
                        *transitions(raw, rec["scan"][site], 0),
                        *transitions(raw, rec["scan"][site], 1),
                    )
                )
                for tag, gain in GAINS.items():
                    trial = rec["edits"][site][tag]
                    edits.append(
                        row(
                            name,
                            p,
                            site,
                            gain,
                            *transitions(raw, trial, 0),
                            *transitions(raw, trial, 1),
                        )
                    )
    return [
        "### Where does the wrong month enter the request?",
        "",
        "The [intervention](ACTIVATIONS.md#where-does-the-wrong-month-enter-the-request) supplies the common prefix of the two possible web commands. Each comparison adds an irrelevant observation to a question that already contains the correct card. The margin compares next-token logits for the requested month and the distracting month. Positive rescue means that borrowing the clean activation helped. Positive reverse means that inserting the distracting activation hurt. Control measures absolute movement when swapping the direction of the magnitude comparison, which does not change the required month.",
        "",
        "The final columns group opposite comparisons for each exhibit. How often does the mean swap effect have the predicted sign and how often does it exceed the average absolute effect of the control?",
        "",
        "| File | Panel | Choice | Projection | Mean | Rescue | Reverse | Control | Positive /12 | Above control /12 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
        "How often did the swap change the winning token? The clean questions received the distracted activation and the distracted questions received the clean activation. Gained and lost count individual changes in correctness against the unmodified baseline.",
        "",
        "| File | Panel | Projection | Clean before | After | Gained | Lost | Distracted before | After | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *swaps,
        "",
        "Each temporary matrix edit changes one complete projection at every position in the decoded file. Correct requires the requested token to win over the full vocabulary. Count gains and losses within 24 questions for each state. The two logits and success indicators were checked after restoring the original weights. These scores require a supplied prefix and do not establish correct tool use.",
        "",
        "| File | Panel | Projection | Factor | Clean before | After | Gained | Lost | Distracted before | After | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *edits,
        "",
        "Discovery scan on the 2.69B file with matched tool labels and 14B reasoning targets. Layers count from zero. All replications reuse the selected sites.",
        "",
        "| Projection | Mean | Rescue | Reverse |",
        "|---|---:|---:|---:|",
        *mapping,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key", choices=FILES)
    run(cli.parse_args().key)
