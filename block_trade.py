"""Choose physical block exchanges by terminal loss gradients through binary gates."""

import argparse
import gc
import math
import random
from contextlib import contextmanager

import action_targets as actions
import contrast_proposals as contrast
import writer_distill as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = w.t
b = t.b
TEACHERS = {"14B": ("dense", "trade", "sample"), "8B": ("middle", "etrade", "esample")}
GUIDES = TEACHERS | actions.GUIDES
SEED = 768053
STEPS = 4
SIZES = (1, 4, 8)
BATCH = 8


def keys(n, teacher):
    return [f"track-{n}-{k}" for k in GUIDES[teacher][1:]]


def teacher_for(kind):
    return next(name for name, (_, a, c) in GUIDES.items() if kind in (a, c))


def marker(n, teacher):
    if teacher not in GUIDES:
        raise ValueError("Unknown teacher")
    return t.marker(n).with_name(f"trade-{n}-{teacher}.json")


def config(n, teacher):
    base = t.checked(w.pg.base(n))
    return {
        **t.spec(n),
        "trade": 1,
        "teacher": list(w.MODELS[GUIDES[teacher][0]]),
        **actions.metadata(teacher),
        **contrast.metadata(n, teacher),
        "seed": SEED,
        "rounds": STEPS,
        "sizes": list(SIZES),
        "batch": BATCH,
        "local": base["sha256"],
        "start": digest(base["drop"]),
        "arms": keys(n, teacher),
    }


def split(which):
    if which not in (0, 1):
        raise ValueError("No third fold")
    # Eight strata of four whole reasoning pairs each, then twelve two-sided exhibits.
    reason = [i for i in range(64) if i % 8 // 4 == which]
    tools = list(range(12 * which, 12 * (which + 1)))
    rows = reason + [64 + 24 * j + i for j in range(3) for i in tools]
    points = reason + [64 + i for i in rows]
    return rows, points


def batches(full, which):
    x, (r, p) = full
    rows, points = split(which)
    if x.shape[0] != 136 or len(r) != 200 or len(p) != 200:
        raise ValueError("Different calibration set")
    position_rows = r[points].tolist()
    if position_rows != rows[:32] + rows:
        raise ValueError("Mismatched calibration positions")
    for start in range(0, len(rows), BATCH):
        use = rows[start : start + BATCH]
        loc = [j for j, v in enumerate(position_rows) if v in use]
        idx = [points[j] for j in loc]
        chosen = [position_rows[j] for j in loc]
        positions = p[idx]
        if sorted(set(chosen)) != use:
            raise ValueError("Calibration boundaries changed")
        yield (
            (
                x[use, : int(positions.max()) + 1],
                (r.new_tensor([use.index(v) for v in chosen]), positions),
            ),
            loc,
        )


def mask_tensor(drops, device, grad=False):
    import torch

    if len(drops) != b.f.N:
        raise ValueError("Missing layers")
    mask = torch.ones((b.f.N, b.COUNT), device="cpu")
    for i, ids in enumerate(drops):
        if (
            ids != sorted(set(ids))
            or ids[-1] != b.COUNT - 1
            or ids[0] < 0
            or len(ids) != len(drops[0])
        ):
            raise ValueError("Wrong packed mask")
        mask[i, ids] = 0
    return mask.to(device).requires_grad_(grad)


def multiply(x, gate, block):
    if x.shape[-1] != len(gate) * block:
        raise ValueError("Unmatched channels")
    return (
        (x.float().unflatten(-1, (len(gate), block)) * gate[:, None])
        .flatten(-2)
        .to(x.dtype)
    )


@contextmanager
def apply(engine, mask):
    hooks = []
    try:
        if mask is not None:
            for i, layer in enumerate(t.core.layers_of(engine)):

                def intervene(module, args, i=i):
                    return (multiply(args[0], mask[i], b.BLOCK),)

                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(intervene))
        yield
    finally:
        for h in hooks:
            h.remove()


def targets(engine, full):
    import torch

    out = []
    for fold in (0, 1):
        data = {}
        for batch, ids in batches(full, fold):
            pred = w.logits(engine, batch).softmax(-1)
            data.update(zip(ids, pred.unbind(), strict=True))
        if set(data) != set(range(100)):
            raise ValueError("Missing targets")
        out.append(torch.stack([data[i] for i in range(100)]))
    return out


def measure(engine, tasks, mask=None):
    import torch

    training = mask is not None and mask.requires_grad
    with torch.set_grad_enabled(training), apply(engine, mask):
        values = [None] * 100
        for inputs, ids, truth in tasks:
            logits = w.logits(engine, inputs)
            part = torch.nn.functional.kl_div(
                logits.log_softmax(-1), truth, reduction="none"
            ).sum(-1)
            if training:
                (part.sum() / 100).backward()
            for j, num in zip(ids, part.detach().tolist(), strict=True):
                if values[j] is not None or not -1e-5 <= num < math.inf:
                    raise ValueError("Invalid per-position loss")
                values[j] = num
            del logits, part
        if None in values:
            raise ValueError("Lost positions")
    return values


def propose(drops, gradients, offset, count=8):
    ranked = []
    for i, (row_drops, g) in enumerate(zip(drops, gradients, strict=True)):
        boundary = len(g) - 1
        if (
            row_drops[-1] != boundary
            or min(row_drops) < 0
            or not all(map(math.isfinite, g))
        ):
            raise ValueError("Wrong gate gradients")
        leaving = max(
            (j for j in range(boundary) if j not in row_drops), key=g.__getitem__
        )
        entering = min(row_drops[:-1], key=g.__getitem__)
        ranked.append((g[entering] - g[leaving], i, leaving, entering))
    ranked.sort()
    if not 0 < count <= len(ranked):
        raise ValueError("Not enough layers")
    return [list(ranked[(offset + i) % len(ranked)]) for i in range(count)]


def control(drops, proposed, rng):
    changes = []
    for _, i, _, _ in proposed:
        missing = drops[i]
        active = [j for j in range(missing[-1]) if j not in missing]
        changes.append([None, i, rng.choice(active), rng.choice(missing[:-1])])
    return changes


def exchange(drops, moves):
    out = [x.copy() for x in drops]
    used = set()
    for _, i, leaving, entering in moves:
        if i in used or not 0 <= i < len(out):
            raise ValueError("Duplicated or invalid layer")
        x = out[i]
        if leaving in x or entering not in x[:-1] or not 0 <= leaving < x[-1]:
            raise ValueError("Invalid exchange")
        used.add(i)
        out[i] = sorted((set(x) - {entering}) | {leaving})
    return out


def average(v):
    return math.fsum(v) / len(v)


def search(initial, loss, derivative):
    rng = random.Random(SEED)
    baseline = loss(initial)
    states = [initial, initial]
    scores = [baseline, baseline]
    history = []
    offset = 0
    for step in range(STEPS):
        value, g = derivative(states[0])
        if not math.isclose(value, scores[0], rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError("Gradient pass differs from forward pass")
        suggested = propose(states[0], g, offset, max(SIZES))
        changes = (suggested, control(states[1], suggested, rng))
        trials = []
        for i, moves in enumerate(changes):
            options = [exchange(states[i], moves[:n]) for n in SIZES]
            values = [scores[i], *(loss(x) for x in options)]
            winner = min(range(len(values)), key=values.__getitem__)
            trials.append(
                {"moves": moves, "values": values, "chosen": (0, *SIZES)[winner]}
            )
            if winner:
                states[i] = options[winner - 1]
                scores[i] = values[winner]
        history.append(trials)
        offset = 0 if trials[0]["chosen"] else offset + max(SIZES)
        print("Exchanges", step, [x["chosen"] for x in trials], scores, flush=True)
    return states, history


def run(n, teacher):
    import torch

    import card_focus
    import paired_stream

    torch.set_num_threads(2)
    cfg = config(n, teacher)
    base = w.pg.base(n)
    start = t.checked(base)["drop"]
    if (
        checksum(t.path(base)) != cfg["local"]
        or checksum(b.o.path(b.SOURCE)) != cfg["parent"]
    ):
        raise ValueError("Starting model changed")
    exhibits = [q["name"] for q, *_ in paired_stream.f.lessons()]
    if exhibits[::2] != exhibits[1::2] or len(set(exhibits)) != 12:
        raise ValueError("Split tool demonstration")
    with torch.no_grad():
        big = w.Student(role=GUIDES[teacher][0], direct=True)
        full = t.calibration(big.tok, "cuda")
        labels = None
        if teacher in actions.GUIDES:
            full, labels = actions.prepare(big.tok, full)
        target = targets(big, full)
        if labels is not None:
            for dist, actual in zip(target, labels, strict=True):
                actions.assign(dist, actual, cfg["assignment"] == "pooled")
        del big
        gc.collect()
        torch.cuda.empty_cache()
    with card_focus.deployed(b.SOURCE) as (engine, gg):
        original = t.calibration(engine.tok, "cuda")
        if labels is not None:
            original, other = actions.prepare(engine.tok, original)
            if other != labels:
                raise ValueError("Unmatched action vocabulary")
        if not torch.equal(original[0], full[0]) or any(
            not torch.equal(x, y) for x, y in zip(original[1], full[1], strict=True)
        ):
            raise ValueError("Unmatched training tokens")
        if any(p.requires_grad for p in engine.model.parameters()):
            raise ValueError("Unfrozen model")
        tasks = [
            [(batch, loc, target[i][loc]) for batch, loc in batches(original, i)]
            for i in (0, 1)
        ]
        untouched = measure(engine, tasks[0])
        isolate = bool(contrast.parents(teacher))
        extra = {}
        if isolate:
            with torch.no_grad():
                extra["assignments"] = contrast.prior_scores(
                    n, teacher, engine, gg, tasks[1], labels[1]
                )
            if measure(engine, tasks[0]) != untouched:
                raise ValueError("Failed to restore after checking comparison files")

        def score_actions(key):
            if labels is None:
                return {}
            actual = actions.evaluate(engine, tasks[1], labels[1])
            if isolate:
                extra["assignments"][key] = contrast.evaluate(
                    engine, tasks[1], labels[1], actual
                )
            return {"openings": actual}

        def loss(drops):
            return average(measure(engine, tasks[0], mask_tensor(drops, "cuda")))

        def derivative(drops):
            mask = mask_tensor(drops, "cuda", True)
            value = measure(engine, tasks[0], mask)
            if (
                mask.grad is None
                or not torch.isfinite(mask.grad).all()
                or not mask.grad.abs().sum()
            ):
                raise ValueError("Missing activation derivative")
            direction = mask.grad.tolist()
            if isolate:
                specific = contrast.derivative(engine, tasks[0], labels[0], drops)
                if "initial" not in extra:
                    extra["initial"] = [direction, specific]
                direction = specific
            return average(value), direction

        print("Search", n, teacher, flush=True)
        selections, history = search(start, loss, derivative)
        if measure(engine, tasks[0]) != untouched:
            raise ValueError("Mask restoration failed")
        data = {"history": history, "results": {}, **extra}
        with torch.no_grad():
            for key, drops in zip(
                (base, *keys(n, teacher)), (start, *selections), strict=True
            ):
                binary = mask_tensor(drops, "cuda")
                masked = [measure(engine, v, binary) for v in tasks]
                if key == base:
                    with w.decoded(engine, gg, t.path(key), drops, True):
                        physical = [measure(engine, v) for v in tasks]
                        diagnostics = score_actions(key)
                    sha = cfg["local"]
                else:
                    with t.rollback(engine) as weights:
                        for layer, values, gone in zip(
                            t.core.layers_of(engine), weights, drops, strict=True
                        ):
                            t.core.assign(layer, t.gather(values, gone, b.BLOCK))
                        physical = [measure(engine, v) for v in tasks]
                        sha = t.save_reload(engine, gg, key, drops)
                        if physical != [measure(engine, v) for v in tasks]:
                            raise ValueError("Reloaded physical response changed")
                        diagnostics = score_actions(key)
                if measure(engine, tasks[0]) != untouched:
                    raise ValueError("Slice restoration failed")
                data["results"][key] = {
                    "drop": drops,
                    "sha256": sha,
                    "masked": masked,
                    "physical": physical,
                    **diagnostics,
                }
                print(key, "physical", *[average(v) for v in physical], flush=True)
    if (
        checksum(t.path(base)) != cfg["local"]
        or checksum(b.o.path(b.SOURCE)) != cfg["parent"]
    ):
        raise ValueError("Source changed")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    if isolate:
        print(
            "Full gradient repeat",
            contrast.repeat(n, teacher, start, extra["initial"][0]),
            flush=True,
        )
        print(
            "Contrast replay",
            propose(start, extra["initial"][1], 0) == history[0][0]["moves"],
            flush=True,
        )
    verify(n, teacher, doc, config(n, teacher))
    write(marker(n, teacher), doc)
    checked(keys(n, teacher)[0])


def replay(initial, history):
    if len(history) != STEPS:
        raise ValueError("Missing round")
    states = [initial, initial]
    scores = [history[0][0]["values"][0]] * 2
    rng = random.Random(SEED)
    for trials in history:
        if (
            len(trials) != 2
            or control(states[1], trials[0]["moves"], rng) != trials[1]["moves"]
        ):
            raise ValueError("Different control")
        for i, trial in enumerate(trials):
            moves, values = trial["moves"], trial["values"]
            if (
                len(values) != len(SIZES) + 1
                or not all(-1e-5 <= v < math.inf for v in values)
                or scores[i] != values[0]
                or len(moves) != max(SIZES)
                or (i == 0 and not all(math.isfinite(x[0]) for x in moves))
            ):
                raise ValueError("Different candidate scores")
            exchange(states[i], moves)
            best = min(values)
            n = (0, *SIZES)[values.index(best)]
            if n != trial["chosen"]:
                raise ValueError("Wrong accepted candidate")
            states[i] = exchange(states[i], moves[:n])
            scores[i] = best
    return states, scores


def verify(n, teacher, doc, cfg):
    data = doc["data"]
    base = w.pg.base(n)
    results = data["results"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(results) != {base, *keys(n, teacher)}
        or results[base]["sha256"] != cfg["local"]
        or digest(results[base]["drop"]) != cfg["start"]
    ):
        raise ValueError("Wrong source or width")
    plans, scores = replay(results[base]["drop"], data["history"])
    for k, plan, score in zip(keys(n, teacher), plans, scores, strict=True):
        if results[k]["drop"] != plan or average(results[k]["masked"][0]) != score:
            raise ValueError("Unmatched endpoint")
    if data["history"][0][0]["values"][0] != average(results[base]["masked"][0]):
        raise ValueError("Unmatched initial state")
    for k, v in results.items():
        if teacher in actions.GUIDES:
            actions.summary(v["openings"])
            if cfg["assignment"] != "pooled" and any(
                not math.isclose(ce, value, abs_tol=1e-5)
                for (ce, _), value in zip(
                    v["openings"], v["physical"][1][64:], strict=True
                )
            ):
                raise ValueError("One-hot objective differs from correct token cost")
        for name in ("masked", "physical"):
            if len(v[name]) != 2 or any(
                len(panel) != 100 or not all(-1e-5 <= x < math.inf for x in panel)
                for panel in v[name]
            ):
                raise ValueError("Wrong readout")
        if k == base:
            continue
        manifest = {
            **t.spec(n),
            "format": k,
            "sha256": v["sha256"],
            "plan": digest([{k: {"drop": z}} for z in v["drop"]]),
        }
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or read(t.path(k).with_suffix(".json")) != manifest
            or (v["drop"] == results[base]["drop"]) != (v["sha256"] == cfg["local"])
        ):
            raise ValueError("Different deployment")
    contrast.verify(n, teacher, data)
    return results


def checked(k):
    n, kind = t.role(k)
    teacher = teacher_for(kind)
    cfg = config(n, teacher)
    return {**cfg, **verify(n, teacher, read(marker(n, teacher)), cfg)[k]}


def job(n, teacher):
    from campaign import Work

    return Work(
        f"block-trade-{n}-{teacher}",
        marker(n, teacher),
        ("./torch-run", "block_trade.py", str(n), teacher),
        (t.marker(n), *(marker(n, src) for src in contrast.parents(teacher))),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    cli.add_argument("teacher", choices=GUIDES)
    args = cli.parse_args()
    run(args.n, args.teacher)
