"""Sort intact feed-forward channels by matched decision changes, then test causality."""

import math
import random
from contextlib import contextmanager

import channel_rank as rank
import lookup_train
import next_lookup as x
from host_snapshot import fingerprint
from inquiry import write
from skills_probe import digest
from width_study import read

base, f = x.base, x.f
N, WIDTH, BLOCK = rank.N, rank.s.WIDTH, rank.b.BLOCK
SOURCE = "lookup-fit-all"
SEED = 736013
DONE = x.ROOT / "function-order.json"
ARMS = {
    "card": "Source block",
    "rule": "Rule block",
    "tail": "Weakest block",
    "random": "Random block",
    "reply": "Answer sensitivity",
}


def maps():
    cases = base.match.make_cases(SEED, 16, "function")
    # Late pair, then the same two edits queried before the changed step.
    groups = []
    for i in range(0, len(cases), 6):
        a, b, _, c, d, _ = cases[i : i + 6]
        if (
            a.gold != b.gold
            or c.gold == d.gold
            or (a.prefix, b.prefix) != (c.prefix, d.prefix)
        ):
            raise ValueError("Unmatched correction")
        groups.append((c, d, a, b))
    panels = [groups[:24], groups[24:]]
    if len(groups) != 48 or len({q.prefix for group in groups for q in group}) != 32:
        raise ValueError("Repeated maps")
    return panels


def spec():
    info = x.checked(SOURCE)
    return {
        "version": 1,
        "model": info["sha256"],
        "width": WIDTH,
        "block": BLOCK,
        "seed": SEED,
        "maps": digest(maps()),
        "cards": f.spec()["panel"],
        "parent": read(x.TRAINED)["digest"],
    }


def organize(card, rule, block=BLOCK):
    """Draft disjoint groups from two rankings. Break ties by original column."""
    n = len(card)
    if (
        n != len(rule)
        or not 0 < 3 * block <= n
        or not all(math.isfinite(z) for seq in (card, rule) for z in seq)
    ):
        raise ValueError("Invalid channel effects")
    seqs = card, rule
    sorted_ids = [iter(sorted(range(n), key=a.__getitem__, reverse=True)) for a in seqs]
    teams = ([], [])
    taken = set()
    for _ in range(block):
        for group, indices in zip(teams, sorted_ids, strict=True):
            i = next(j for j in indices if j not in taken)
            group.append(i)
            taken.add(i)
    scale = [max(sum(map(abs, a)) / n, 1e-15) for a in seqs]

    def effect(i):
        return max(abs(a[i]) / d for a, d in zip(seqs, scale, strict=True))

    rest = sorted((i for i in range(n) if i not in taken), key=effect, reverse=True)
    return teams[0] + teams[1] + rest


def selections(order, block=BLOCK):
    rng = random.Random(SEED)
    out = {k: [] for k in ARMS}
    for ids in order:
        n = len(ids)
        if n < 3 * block or block <= 0 or sorted(ids) != list(range(n)):
            raise ValueError("Not a permutation")
        out["card"].append(ids[:block])
        out["rule"].append(ids[block : 2 * block])
        out["tail"].append(ids[-block:])
        out["random"].append(rng.sample(range(n), block))
        out["reply"].append(list(range(block)))
    return out


def experiments(tok):
    cards = f.inputs(tok)

    def split(batch):
        ids, ends = batch
        return [
            (ids[i : i + 12], ends[i : i + 12], None) for i in range(0, len(ids), 12)
        ]

    def rules(panel):
        return list(base.s.m.batches(tok, [q for group in panel for q in group]))

    a, b = maps()
    return (
        {"card": split(cards["discovery"]), "rule": rules(a)},
        {
            "card": split(cards["replication"]),
            "control": split(cards["unrelated"]),
            "rule": rules(b),
        },
    )


def margins(logits, gold):
    """Two columns for relevant vs control or two crossed card directions."""
    if len(logits) % 4:
        raise ValueError("Incomplete crossing")
    if gold is None:
        v = f.odds(logits).view(-1, 4)
        return ((v[:, 1] - v[:, 0]) + (v[:, 2] - v[:, 3])) / 2
    a, b, c, d = gold.view(-1, 4).unbind(1)
    if (a == b).any() or (c != d).any():
        raise ValueError("Changed rule targets")
    z = logits.view(-1, 4, logits.shape[-1])
    idx = a.new_tensor(range(len(a)))
    v = z[idx, :, a] - z[idx, :, b]
    return (v[:, 0] - v[:, 1]) / 2, (v[:, 2] - v[:, 3]) / 2


def exchange(x, ends, *, gate=None, keep=None):
    import torch

    if len(x) % 4 or ends.shape != (len(x),) or (gate is None) == (keep is None):
        raise ValueError("Invalid paired intervention")
    idx = torch.arange(len(x), device=x.device)
    original = x[idx, ends]
    donor = original[idx ^ 1]
    changed = x.clone()
    if gate is None:
        changed[idx[:, None], ends[:, None], keep] = donor[:, keep]
    else:
        delta = (donor.float() - original.float()).detach()
        changed[idx, ends] = original + (delta * gate).to(original)
    return changed


@contextmanager
def patch(engine, ends, *, gates=None, subset=None):
    handles = []

    def at(i):
        def hook(m, args):
            opts = {"gate": gates[i]} if gates is not None else {"keep": subset[i]}
            return (exchange(args[0], ends, **opts),)

        return hook

    try:
        for i, layer in enumerate(base.core.layers_of(engine)):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(at(i)))
        if len(handles) != N:
            raise ValueError("Wrong layer count")
        yield
    finally:
        for h in handles:
            h.remove()


def discover(engine, batches):
    import torch

    total = torch.zeros((N, WIDTH), device="cuda")
    count = 0
    for ids, ends, gold in batches:
        with torch.no_grad():
            raw = base.s.last(engine, (ids, ends))
        with torch.enable_grad():
            gates = torch.zeros_like(total, requires_grad=True)
            with patch(engine, ends, gates=gates):
                out = base.s.last(engine, (ids, ends))
                if not torch.equal(raw, out):
                    raise ValueError("Zero interpolation changed output")
                measure = margins(out, gold)
                signal = measure if gold is None else measure[0] - measure[1]
                total.sub_(torch.autograd.grad(signal.sum(), gates)[0])
                count += len(signal)
        with torch.no_grad():
            if not torch.equal(raw, base.s.last(engine, (ids, ends))):
                raise ValueError("Discovery rollback")
    return (total / count).tolist()


def replicate(engine, batches, subset=None):
    from contextlib import nullcontext

    values = {}
    for k, family in batches.items():
        for ids, ends, gold in family:
            with (
                patch(engine, ends, subset=subset)
                if subset is not None
                else nullcontext()
            ):
                m = margins(base.s.last(engine, (ids, ends)), gold)
            pairs = (("late", m[0]), ("early", m[1])) if gold is not None else ((k, m),)
            for key, v in pairs:
                values.setdefault(key, []).extend(v.tolist())
    return values


@contextmanager
def deployed():
    """Load the fitted gains on the correct reduced projections and check the baseline."""
    import torch

    info = lookup_train.checked()[SOURCE]
    with (
        f.deployed() as (engine, g),
        torch.no_grad(),
        x.reduced(engine, g, x.config()) as (modules, _),
    ):
        src = base.decode(g, x.path(SOURCE), info["meta"]["sha256"])
        scales = {k: base.tensors.decode(src[k], "cuda").flatten() for k in modules}
        with x.n.apply(modules, scales):
            panels = base.batches(engine.tok)
            raw = base.logits(engine, panels)
            if base.measurements(raw, panels) != info["guards"]:
                raise ValueError("Different refitted model")
            fp = fingerprint(engine.model)
            yield engine, g, panels, raw
            base.check_equal(raw, base.logits(engine, panels))
            if fingerprint(engine.model) != fp:
                raise ValueError("Weight rollback")


def wins(outputs, panels):
    import torch

    result = {"lookup": set(), "rules": set(), "sets": set()}
    for k, (web, rules) in outputs.items():
        top = web.argmax(1).view(-1, 2)
        a = torch.isin(top[:, 0], top.new_tensor(base.s.WEB))
        b = torch.isin(top[:, 1], top.new_tensor(base.s.ANSWER))
        y = torch.cat([gold for _, _, gold in panels[k][1]])
        good = rules.argmax(1) == y
        for name, mask in [
            ("lookup", a & b),
            ("rules", good),
            ("sets", good.view(-1, 6).all(1)),
        ]:
            result[name].update((k, i) for i, hit in enumerate(mask.tolist()) if hit)
    return result


def comparison(before, after):
    return {
        k: [len(v & after[k]), len(v - after[k]), len(after[k] - v)]
        for k, v in before.items()
    }


def delete(engine, panels, raw, original, indices):
    import torch

    keep = []
    for row in indices:
        mask = torch.ones(WIDTH, dtype=torch.bool, device=row.device)
        mask[row] = False
        keep.append(mask.nonzero().flatten())
    shortened = [
        (g[ids], u[ids], d.index_select(1, ids))
        for (g, u, d), ids in zip(original, keep, strict=True)
    ]
    with base.mask(engine, keep, range(N)):
        active = base.logits(engine, panels)
    base.check_equal(raw, base.logits(engine, panels))
    try:
        base.core.restore(engine, shortened)
        actual = base.logits(engine, panels)
        base.check_equal(actual, active)
        return comparison(wins(raw, panels), wins(actual, panels))
    finally:
        base.core.restore(engine, original)
        base.check_equal(raw, base.logits(engine, panels))


def run():
    import torch

    cfg = spec()
    with deployed() as (engine, _, panels, raw):
        train, test = experiments(engine.tok)
        scores = {k: discover(engine, v) for k, v in train.items()}
        order = [
            organize(a, b) for a, b in zip(scores["card"], scores["rule"], strict=True)
        ]
        groups = selections(order)
        print("Order frozen", digest(order), flush=True)
        original = base.core.remember(engine)
        arranged = rank.reorder(original, torch.tensor(order, device="cuda"))
        full = rank.run_at(engine, panels, original, raw, arranged)
        del arranged
        ref = replicate(engine, test)
        trials = {}
        for k, subset in groups.items():
            ids = torch.tensor(subset, device="cuda")
            changed = replicate(engine, test, ids)
            if replicate(engine, test) != ref:
                raise ValueError("Exchange rollback")
            removed = delete(engine, panels, raw, original, ids)
            trials[k] = {"swap": changed, "remove": removed}
            print(k, removed, flush=True)
        data = {
            "order": order,
            "scores": scores,
            "sorted": full,
            "ref": ref,
            "trials": trials,
        }
    write(DONE, {"spec": cfg, "data": data, "digest": digest(data)})


def checked():
    rec = read(DONE)
    data = rec["data"]
    if (
        rec["spec"] != spec()
        or rec["digest"] != digest(data)
        or set(data["trials"]) != set(ARMS)
    ):
        raise ValueError("Changed experiment")
    order = data["order"]
    scores = data["scores"]
    if (
        len(order) != N
        or any(len(a) != WIDTH for a in order)
        or order
        != [organize(a, b) for a, b in zip(scores["card"], scores["rule"], strict=True)]
    ):
        raise ValueError("Different channel selection")
    selections(order)
    limits = {"card": 6, "control": 6, "late": 24, "early": 24}
    for obs in [data["ref"]] + [v["swap"] for v in data["trials"].values()]:
        if obs.keys() != limits.keys() or any(
            len(obs[k]) != n or not all(map(math.isfinite, obs[k]))
            for k, n in limits.items()
        ):
            raise ValueError("Invalid exchanges")
    ref = lookup_train.checked()[SOURCE]["guards"]
    for v in data["trials"].values():
        for name, key, total in [
            ("lookup", "joint", 24),
            ("rules", "exact", 72),
            ("sets", "sets", 12),
        ]:
            kept, lost, new = v["remove"][name]
            if (
                min(kept, lost, new) < 0
                or kept + lost != sum(s[key] for s in ref.values())
                or kept + lost + new > total
            ):
                raise ValueError("Invalid removal")
    return data


def job():
    from campaign import Work

    return Work(
        "function-order", DONE, ("./torch-run", "function_order.py"), (x.TRAINED,)
    )


def shifts(ref, obs):
    from statistics import mean

    v = {k: [a - b for a, b in zip(ref[k], obs[k], strict=True)] for k in ref}
    return [mean(v[k]) for k in ("card", "control", "late", "early")]


def preferences(trials):
    """Which block causes more damage to its own task on each unit?"""
    from statistics import mean

    card, rule = (trials[k]["swap"] for k in ("card", "rule"))

    def diff(k):
        return [a - b for a, b in zip(rule[k], card[k], strict=True)]

    source = diff("card")
    control = diff("control")
    corrected = [a - b for a, b in zip(source, control, strict=True)]
    net = [b - a for a, b in zip(diff("late"), diff("early"), strict=True)]
    if len(net) % 3:
        raise ValueError("Incomplete rule map")
    return source, corrected, [mean(net[i : i + 3]) for i in range(0, len(net), 3)]


def report():
    from followups import row

    if not DONE.exists():
        return []
    data = checked()
    swap, cut = [], []
    for k, name in ARMS.items():
        res = data["trials"][k]
        a, b, c, d = shifts(data["ref"], res["swap"])
        swap.append(row(name, *(f"{v:.3f}" for v in (a, b, c, d, c - d))))
        cut.append(
            row(
                name,
                *(n for t in ("lookup", "rules", "sets") for n in res["remove"][t]),
            )
        )
    cards, corrected, maps_won = (
        sum(x > 0 for x in vals) for vals in preferences(data["trials"])
    )
    flips = data["sorted"]["difference"]["different"]
    return [
        "## Can we separate channels by the decision they affect?",
        "",
        f"On the 2.08B model with refitted scales, [sort all 3,584 channels per layer](ACTIVATIONS.md#can-sorting-put-different-decisions-in-different-blocks) by predicted response to exchanging a card or changing a mapping. Each inverse permutation restored the weights. Changing the order alone changed {flips} of 120 leading tokens in the decoded reconstruction.",
        "",
        "On separate examples exchange a block of 256 channels in each layer between paired prompts. Positive numbers mean a weaker distinction after the exchange, measured in logit units. Cards compares matching and mismatched sources over six groups. Unrelated repeats the swap with neither card relevant. Late asks about a changed rule and Early stops before it, using the same two final letters on 24 starts from eight new maps. Net subtracts Early from Late.",
        "",
        "| Exchanged | Cards | Unrelated | Late | Early | Net |",
        "|---|---:|---:|---:|---:|---:|",
        *swap,
        "",
        f"Compared with the other nominated block on the same task, exchanging the source block reduced the card contrast more in {cards} of 6 groups. Subtracting the corresponding unrelated-card effect gives {corrected} of 6. Exchanging the rule block reduced the net rule contrast more in {maps_won} of 8 whole maps, averaging three starts per map. These small panels are exploratory.",
        "",
        "Delete the same block throughout the model. Count successes kept, lost and added compared with the intact 24 lookup pairs, 59 rule tokens and seven complete sets. An activation mask and physical removal produced identical logits for each block. These are first-token diagnostics on unencoded edits. The source file stays intact.",
        "",
        "| Removed | Lookup kept | Lost | Added | Rule kept | Lost | Added | Set kept | Lost | Added |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *cut,
        "",
    ]


if __name__ == "__main__":
    if not DONE.exists():
        run()
    checked()
