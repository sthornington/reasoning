"""Choose equal-width exchanges by recovering a wider model's paired arithmetic response."""

import math
import random
import re
import sys
from contextlib import ExitStack
from functools import lru_cache

import rule_group_slope as s
from binding_portable import checksum
from digit_stage import tokens
from inquiry import write
from skills_probe import digest
from width_study import read

f, b, q, h, m, mix = s.f, s.b, s.q, s.h, s.m, s.mix
SOURCE = s.SOURCE
PARENT = SOURCE.PARENT
ROOT = SOURCE.ROOT / "calculation"
DONE = ROOT / "exchanges.json"
STAGES = ("product", "sum", "finish")
SPLITS = ("fit", "check")
METHODS = ("matched", "rotated", "random")
ARMS = tuple("calc-" + k for k in METHODS)
CONTROLS = {a: (PARENT, mix.WIDE, *(k for k in ARMS if k != a)) for a in ARMS}
reset = "calc-restored"
SEED = 764092
N = 24
COUNT = 4
PIN = "69d38b36f3143e59c2f9ce22f9f2b4edb79d9a1860e9081238e64ef9c23afd82"


def job():
    from campaign import Work

    return Work(
        "rule-balance-path",
        DONE,
        ("./torch-run", "rule_balance_path.py"),
        (SOURCE.DONE,),
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown arithmetic intervention")
    return ROOT / (name + ".gguf")


def model(name):
    return path(name).with_suffix(".base.gguf")


def config():
    return {
        "version": 1,
        "parent": read(SOURCE.DONE)["digest"],
        "inputs": PIN,
        "steps": list(STAGES),
        "seed": SEED,
        "count": COUNT,
        "arms": list(ARMS),
        "batch": m.BATCH,
    }


def reserved():
    import rule_balance_parts as parts

    used = set()
    for a, c in (*parts.products.q.examples(), *parts.products.pairs()[1]):
        used.update(parts.products.keys(a, c))
    for group in (
        parts.products.d.ex.cases(),
        parts.panel.panel()[0],
        parts.h.panel()[0],
        parts.h.previous.panel()[0],
        parts.h.repeat.panel()[0],
    ):
        for item in group:
            if item.domain == "balance":
                a, c, *_ = parts.values(item)
                used.add(tuple(sorted((a, c))))
    for item in parts.cases()[::8]:
        a, c, *_ = map(int, re.findall(r"\d+", item.prompt))
        used.add(tuple(sorted((a, c))))
    return used


@lru_cache(maxsize=1)
def histories():
    rng = random.Random(SEED)
    used = reserved()
    result = []
    for _ in range(100000):
        a = rng.randint(13, 49)
        c = rng.randint(12, 29)
        keys = {tuple(sorted((a, c + j))) for j in (0, 1)}
        if (
            c % 10 == 9
            or keys & used
            or a * c // 100 != a * (c + 1) // 100
            or a * (c + 1) > 999
        ):
            continue
        earlier = tuple(rng.randint(10, 24) for _ in range(4))
        last = rng.randint(11, 28)
        final = a * c - sum(earlier) - last
        i = len(result)
        if (
            earlier[0] % 10 == 9
            or last % 10 == 9
            or sum(earlier) >= 99
            or final < 111
            or final % 100 == 0
            or (sum(earlier) % 10 == 9) != bool(i % 2)
            or (final % 10 == 0) != bool((i // 2) % 2)
        ):
            continue
        used.update(keys)
        result.append((a, c, earlier, last))
        if len(result) == N * len(SPLITS):
            return tuple(result)
    raise ValueError("Insufficient independent histories")


def problem(history, stage, side):
    a, c, earlier, last = history
    if side not in (0, 1) or stage not in STAGES:
        raise ValueError("Wrong arithmetic contrast")
    c += side * int(stage == "product")
    earlier = (earlier[0] + side * int(stage == "sum"), *earlier[1:])
    last += side * int(stage == "finish")
    prompt = (
        f"A box held {a} trays, each containing {c} screws. Earlier withdrawals were "
        + ", ".join(map(str, earlier))
        + f". After taking out {last} more, how many remain? Give just the integer."
    )
    factor = f"{a}*{c}="
    total = "+".join(map(str, earlier)) + "="
    prior = a * c - sum(earlier)
    if stage == "product":
        return prompt, factor, str(a * c)
    if stage == "sum":
        return prompt, total, str(sum(earlier))
    return prompt, f"{prior}-{last}=", str(prior - last)


def inputs(tok):
    if m.BATCH < 2 or m.BATCH % 2:
        raise ValueError("Cannot split an arithmetic pair across batches")
    live = q.ex.live
    output = {}
    for i, split in enumerate(SPLITS):
        groups = {}
        for stage in STAGES:
            rows = []
            for history in histories()[i * N : (i + 1) * N]:
                group = [problem(history, stage, side) for side in (0, 1)]
                a, z = [v[2] for v in group]
                j = next(k for k, (u, v) in enumerate(zip(a, z, strict=True)) if u != v)
                rows.extend(
                    (question, expression + answer[:j], answer[j])
                    for question, expression, answer in group
                )
            prompts = live.pr.tokenize(tok, [(live.DIRECT, p) for p, _, _ in rows])[
                "deliberating"
            ]
            values = []
            for ids, (_, text, char) in zip(prompts, rows, strict=True):
                if ids[-1] != 34 or tok.decode(tokens(text)) != text:
                    raise ValueError("Changed answer boundary")
                values.append((ids + tokens(text), tokens(char)))
            for (x, u), (y, v) in zip(values[::2], values[1::2], strict=True):
                if (
                    len(u) != 1
                    or len(v) != 1
                    or u == v
                    or [d - c for c, d in zip(x, y, strict=True) if c != d] != [1, 1]
                ):
                    raise ValueError(
                        "Expected one question and one expression digit change"
                    )
            groups[stage] = values
        output[split] = groups
    return output


def signal(logits, labels):
    import torch

    idx = torch.arange(len(labels), device=labels.device)
    if len(labels) % 2 or (labels == labels[idx ^ 1]).any():
        raise ValueError("Unpaired digits")
    return logits[idx, labels] - logits[idx, labels[idx ^ 1]]


def response(logits, labels):
    gaps = signal(logits, labels)
    correct = logits.argmax(-1) == labels
    return [[v, c] for v, c in zip(gaps.tolist(), correct.tolist(), strict=True)]


def influence(module, x, grad, wide, block):
    """First-order effect of admitting one group, including the adapter."""
    import torch.nn.functional as F

    (gate, up, down), adapter = wide
    features = module.act_fn(F.linear(x, gate)) * F.linear(x, up)
    weights = down.float()
    if adapter is not None:
        a, c = adapter
        weights = weights + 2 * (c.float() @ a.float())
    projected = F.linear(grad.float(), weights.T)
    if features.shape != projected.shape or features.shape[-1] % block:
        raise ValueError("Changed group layout")
    # Take the inner product across all causal positions, separately by prompt.
    return (
        (features.float() * projected)
        .reshape(*features.shape[:2], -1, block)
        .sum((1, 3))
    )


def gradient(engine, batch, full, sites):
    import torch

    body = q.core.backbone_of(engine)
    seen = {}

    def hook(module, args, out, i):
        if not out.requires_grad:
            out.requires_grad_(True)
        seen[i] = (args[0].detach(), out)

    with torch.enable_grad(), ExitStack() as stack:
        for i in sites:
            stack.enter_context(
                body.layers[i].mlp.register_forward_hook(
                    lambda mod, args, out, i=i: hook(mod, args, out, i)
                )
            )
        logits = q.forward(engine, batch)
        labels = batch[1][2]
        objective = signal(logits, labels).sum()
        if list(seen) != list(sites):
            raise ValueError("Missed arithmetic layer")
        grads = torch.autograd.grad(objective, tuple(v[1] for v in seen.values()))
    details = {
        str(i): influence(
            body.layers[i].mlp, seen[i][0], g, full[i][0], b.cut.BLOCK
        ).tolist()
        for i, g in zip(sites, grads, strict=True)
    }
    return response(logits.detach(), labels), details


def measure(engine, groups, full=None, sites=()):
    rows = {}
    details = {str(i): [] for i in sites}
    for stage in STAGES:
        rows[stage] = []
        for j in range(0, 2 * N, m.BATCH):
            batch = q.pack(engine, groups[stage][j : j + m.BATCH])
            if full is None:
                values = response(q.forward(engine, batch), batch[1][2])
            else:
                values, signals = gradient(engine, batch, full, sites)
                for k, v in signals.items():
                    details[k].extend(v)
            rows[stage].extend(values)
    if full is None:
        return rows
    return rows, details


def check_rows(rows):
    if set(rows) != set(STAGES) or any(
        len(items) != 2 * N
        or any(
            type(ok) is not bool or not math.isfinite(v) or (ok and v < 0)
            for v, ok in items
        )
        for items in rows.values()
    ):
        raise ValueError("Invalid arithmetic results")


def contrast(rows):
    check_rows(rows)
    return [
        (a[0] + z[0]) / 2
        for key in STAGES
        for a, z in zip(rows[key][::2], rows[key][1::2], strict=True)
    ]


def paired(rows, stage):
    return {j for j in range(N) if rows[stage][2 * j][1] and rows[stage][2 * j + 1][1]}


def targets(wide, base, rotate):
    gaps = [a - b for a, b in zip(contrast(wide), contrast(base), strict=True)]
    return [
        gaps[i * N + (j + int(rotate)) % N]
        for i in range(len(STAGES))
        for j in range(N)
        for _ in (0, 1)
    ]


def exchange(original, moves):
    mask = [items.copy() for items in original]
    seen = set()
    for i, restore, remove in moves:
        if (
            i in seen
            or not 0 <= i < len(original)
            or restore not in mask[i]
            or restore == b.cut.COUNT - 1
            or remove in mask[i]
            or not 0 <= remove < b.cut.COUNT - 1
        ):
            raise ValueError("Not a matched exchange")
        seen.add(i)
        mask[i] = sorted((set(mask[i]) - {restore}) | {remove})
    f.validate_mask(mask, [len(v) for v in original])
    return mask


def greedy(original, signals, target, count):
    """Match the change in signed separation, penalizing a shared token bias."""
    sites = {i for i, v in enumerate(original) if v}
    if set(map(str, sites)) != set(signals) or not 0 < count <= len(sites):
        raise ValueError("Wrong exchange sites")
    if not target or not all(map(math.isfinite, target)):
        raise ValueError("Missing target")
    options = {}
    for i in sorted(sites):
        rows = signals[str(i)]
        if len(rows) != len(target) or any(
            len(r) != b.cut.COUNT or not all(map(math.isfinite, r)) for r in rows
        ):
            raise ValueError("Unmatched group derivatives")
        for restore in original[i]:
            if restore == b.cut.COUNT - 1:
                continue
            for remove in range(b.cut.COUNT - 1):
                if remove not in original[i]:
                    options[(i, restore, remove)] = [
                        row[restore] - row[remove] for row in rows
                    ]
    remaining = target.copy()
    moves = []
    for _ in range(count):
        best = min(
            (sum((a - z) ** 2 for a, z in zip(remaining, v, strict=True)), key)
            for key, v in options.items()
            if key[0] in sites
        )[1]
        sites.remove(best[0])
        moves.append(list(best))
        remaining = [a - z for a, z in zip(remaining, options[best], strict=True)]
    return moves


def choices(original, calibration):
    out = {}
    for key in METHODS[:2]:
        target = targets(calibration["wide"], calibration["base"], key == "rotated")
        out[key] = greedy(original, calibration["signals"], target, COUNT)
    rng = random.Random(SEED + 1)
    out["random"] = [
        [
            i,
            rng.choice([v for v in original[i] if v != b.cut.COUNT - 1]),
            rng.choice([j for j in range(b.cut.COUNT - 1) if j not in original[i]]),
        ]
        for i, _, _ in out["matched"]
    ]
    return out


def patch(choice, swap):
    forward = mix.patch(choice)

    def apply(module, args, out):
        import torch

        updated = forward(module, args, out)
        if not swap:
            return updated
        delta = updated.float() - out.float()
        idx = torch.arange(len(delta), device=delta.device)
        return (out.float() + delta[idx ^ 1]).to(out)

    return apply


def intervention(engine, groups, old, cuts, proposed, i):
    body = q.core.backbone_of(engine)
    results = {}
    with b.change(engine, old, cuts):
        for key in ("matched", "partner"):
            with body.layers[i].mlp.register_forward_hook(
                patch(proposed[i][cuts[i]], key == "partner")
            ):
                results[key] = measure(engine, groups)
    with b.change(engine, mix.flip(old, proposed, [i]), cuts):
        if measure(engine, groups) != results["matched"]:
            raise ValueError("Response patch and selected weights disagree")
    return results


def experiment(gg, src, engine, parent):
    original = parent["original"]
    cuts = [len(v) for v in original]
    f.validate_mask(original, cuts)
    sites = [i for i, v in enumerate(original) if v]
    params = dict(
        zip(b.anchor.SITES, m.narrow.rank.original(gg, "cuda", "during"), strict=True)
    )
    full = [{0: (w, params.get(i))} for i, w in enumerate(q.core.remember(engine))]
    old = f.book_for(full, cuts, original)
    panels = inputs(engine.tok)
    if digest(panels) != PIN:
        raise ValueError("Different arithmetic histories")
    fit = panels["fit"]
    with b.change(engine, full, [0] * h.DEPTH):
        wide = measure(engine, fit)
    with b.change(engine, old, cuts):
        base, signals = measure(engine, fit, full, sites)
        if measure(engine, fit) != base:
            raise ValueError("Changed arithmetic responses during differentiation")
    calibration = {"wide": wide, "base": base, "signals": signals}
    moves = choices(original, calibration)
    masks = {k: exchange(original, v) for k, v in moves.items()}
    print("Frozen arithmetic exchanges", moves, flush=True)
    held = panels["check"]
    with b.change(engine, full, [0] * h.DEPTH):
        full_check = measure(engine, held)
    with b.change(engine, old, cuts):
        prior = measure(engine, held)
    data = {
        "fit": calibration,
        "check": {"base": prior, "wide": full_check},
        "moves": moves,
        "files": {},
    }
    matched = f.book_for(full, cuts, masks["matched"])
    for split, groups in panels.items():
        data[split]["interventions"] = {}
        for i, _, _ in moves["matched"]:
            data[split]["interventions"][str(i)] = intervention(
                engine, groups, old, cuts, matched, i
            )
            print("Verified arithmetic site", split, i, flush=True)

    def evaluate():
        return {k: measure(engine, split) for k, split in panels.items()}

    reader = gg.GGUFReader(str(src))
    source = m.narrow.config()
    for name, key in zip(ARMS, METHODS, strict=True):
        current = matched if key == "matched" else f.book_for(full, cuts, masks[key])
        spec = [{str(n): v} for n, v in zip(cuts, masks[key], strict=True)]
        with b.change(engine, current, cuts):
            scores = evaluate()
        obs = m.files.publish(
            sys.modules[__name__],
            gg,
            reader,
            engine,
            source,
            current,
            spec,
            name,
            cuts,
            evaluate,
        )
        if obs["tests"] != scores:
            raise ValueError("Export changed decisions")
        data["files"][name] = {**obs, "mask": masks[key]}
    for book, widths, baseline in ((old, cuts, "base"), (full, [0] * h.DEPTH, "wide")):
        with b.change(engine, book, widths):
            if evaluate() != {k: data[k][baseline] for k in panels}:
                raise ValueError("Baseline did not return")
    return data


def validate(data, parent):
    original = parent["original"]
    moves = choices(original, data["fit"])
    if data["moves"] != moves or set(data["files"]) != set(ARMS):
        raise ValueError("Changed exchange proposal")
    expected = {str(i) for i, _, _ in moves["matched"]}
    for split in SPLITS:
        record = data[split]
        check_rows(record["base"])
        check_rows(record["wide"])
        if set(record["interventions"]) != expected:
            raise ValueError("Missing layer")
        for observed in record["interventions"].values():
            if set(observed) != {"matched", "partner"}:
                raise ValueError("Missing swap")
            for obs in observed.values():
                check_rows(obs)
    ref = parent["files"][SOURCE.ARMS[0]]
    seen = {}
    for name, key in zip(ARMS, METHODS, strict=True):
        v = data["files"][name]
        if (
            v["mask"] != exchange(original, moves[key])
            or any(v[k] != ref[k] for k in ("widths", "parameters", "adapter", "bytes"))
            or v["bytes"] != model(name).stat().st_size + path(name).stat().st_size
            or v["adapter"] != path(name).stat().st_size
            or set(v["tests"]) != set(SPLITS)
        ):
            raise ValueError("Changed cuts or cost")
        for rows in v["tests"].values():
            check_rows(rows)
        if seen.setdefault(v["model"], v) != v:
            raise ValueError("Conflicting duplicate exports")


def records(file=None):
    doc = read(file or DONE)
    parent = read(SOURCE.DONE)
    if (
        doc["config"] != config()
        or digest(doc["data"]) != doc["digest"]
        or digest(parent["data"]) != parent["digest"]
    ):
        raise ValueError("Changed arithmetic study")
    validate(doc["data"], parent["data"])
    return doc["data"]


def checked(file=None):
    data = records(file)
    for name, v in data["files"].items():
        if checksum(path(name)) != v["sha256"] or checksum(model(name)) != v["model"]:
            raise ValueError("Changed deployed weights")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    source = SOURCE.checked()
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(gg, src, engine, source)
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed parent or failed rollback")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified four arithmetic exchanges per file", flush=True)


if __name__ == "__main__":
    run()
