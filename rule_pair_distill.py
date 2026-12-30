"""Fit an existing packed student's adapter to the direction of paired changes."""

import math
from contextlib import ExitStack

import rule_margin_trade as trade
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, q, mix, audit = trade.s, trade.q, trade.mix, trade.audit
anchor = trade.b.anchor
ROOT = s.ROOT / "paired"
DONE = ROOT / "distill.json"
PARENT = trade.PARENT
METHODS = ("high", "answers", "reverse", "low")
ARMS = tuple("paired-" + k for k in METHODS)
reset = "paired-restored"
CONTROLS = {
    name: (PARENT, s.PARENT, mix.WIDE, *(k for k in ARMS if k != name)) for name in ARMS
}
RATE = 0.0005
AUX = 1.0
SLOTS = ("tools", "puzzles")
BANDS = ("high", "low")


def job():
    from campaign import Work

    return Work(
        "rule-pair-distill",
        DONE,
        ("./torch-run", "rule_pair_distill.py"),
        (trade.t.DONE, anchor.DONE, q.fit.opening.DONE),
    )


def model(name):
    path(name)
    return s.model(PARENT)


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown paired fit")
    return ROOT / (name + ".gguf")


def config():
    return {
        "version": 1,
        "trace": read(trade.t.DONE)["digest"],
        "slope": read(s.DONE)["digest"],
        "wide": read(anchor.DONE)["digest"],
        "lessons": read(q.fit.opening.DONE)["digest"],
        "methods": list(METHODS),
        "sites": anchor.SITES,
        "rate": RATE,
        "aux": AUX,
        "steps": 32,
        "diagnostic": 6,
        "seed": q.m.SEED,
    }


def bands(parent, selection):
    """Rank restorations at each depth, debiting every broken Path success."""
    baseline = audit.flat(parent["selection"]["base"])
    end = audit.flat(selection["deployed"][PARENT])
    result = {k: [] for k in BANDS}
    for n in range(0, len(anchor.SITES), 4):
        ranks = []
        for j in anchor.SITES[n : n + 4]:
            _, gain, _, loss, *_ = audit.site_table(
                baseline,
                end,
                audit.flat(selection["drop"][str(j)]),
                audit.flat(selection["restore"][str(j)]),
            )
            ranks.append((gain - loss, gain, -j))
        result["high"].append(-max(ranks)[2])
        result["low"].append(-min(ranks)[2])
    return result


def pairs(kind):
    if kind == "tools":
        return [(i, i + 6) for i in range(6)]
    if kind == "puzzles":
        return [(0, 1), (2, 3)]
    raise ValueError("Unknown pair type")


def align(group, kind):
    """Use the position predicting the first unequal target, before either answer leaks."""
    alignments = []
    if len(group) != 2 * len(pairs(kind)):
        raise ValueError("Missing pair")
    for i, j in pairs(kind):
        (x, a), (y, b) = group[i], group[j]
        if x == y or any(not v or v[-1] != 2 or 2 in v[:-1] for v in (a, b)):
            raise ValueError("Changed prompt or unfinished answer")
        delta = next((k for k, (p, r) in enumerate(zip(a, b)) if p != r), None)
        if delta is None and a != b:
            raise ValueError("Unmatched end of response")
        k = delta or 0
        alignments.append((i, len(x) - 1 + k, j, len(y) - 1 + k, k, delta is not None))
    return alignments


def schedule(train):
    tail = train[-6:]
    used = {tuple(x) for step in tail for g in step for x, _ in g}
    fit = [
        step
        for step in train[:-6]
        if not any(tuple(x) in used for g in step for x, _ in g)
    ]
    if len(train) != 44 or len(used) != 96 or len(fit) != 32:
        raise ValueError("Changed overlap between fit and internal diagnostics")
    for step in fit + tail:
        for kind, group in zip(SLOTS, step, strict=True):
            bits = [p[-1] for p in align(group, kind)]
            if bits != (
                [False, False, True, False, True, True]
                if kind == "tools"
                else [True, True]
            ):
                raise ValueError("Unmatched changing and stable examples")
    return fit, tail


def direction(states, index):
    import torch.nn.functional as F

    left, u, right, v = index
    a = F.normalize(states[left, u].float(), dim=-1)
    b = F.normalize(states[right, v].float(), dim=-1)
    return F.normalize(a - b, dim=-1, eps=1e-4)


def run_group(engine, group, kind, sites):
    import torch

    batch = q.pack(engine, group)
    index = tuple(
        torch.tensor(align(group, kind), device=batch[0].device, dtype=torch.long).T[:4]
    )
    found = {}

    def capture(j):
        def hook(module, args, result):
            states = result[0] if isinstance(result, tuple) else result
            if j in found or states.ndim != 3 or states.shape[:2] != batch[0].shape:
                raise ValueError("Wrong residual capture")
            found[j] = direction(states, index)

        return hook

    with ExitStack() as stack:
        layers = q.core.layers_of(engine)
        for j in sites:
            stack.enter_context(layers[j].register_forward_hook(capture(j)))
        logits = q.forward(engine, batch)
    if set(found) != set(sites):
        raise ValueError("Missing residual")
    return found, logits, batch


def agreement(actual, donor, sites):
    import torch

    return torch.stack([(actual[j] * donor[j]).sum(-1) for j in sites])


def teach(engine, lessons, sites):
    refs = []
    for step in lessons:
        sample = []
        for kind, group in zip(SLOTS, step, strict=True):
            states, _, _ = run_group(engine, group, kind, sites)
            if any(
                x.requires_grad
                or not x.isfinite().all()
                or (x.norm(dim=1) < 0.999).any()
                for x in states.values()
            ):
                raise ValueError("Missing or degenerate donor direction")
            sample.append(states)
        refs.append(sample)
    return refs


def auxiliary(method, actual, donor, sites):
    band = "low" if method == "low" else "high"
    similarity = agreement(actual, donor, sites[band]).mean()
    sign = {"high": 1, "low": 1, "answers": 0, "reverse": -1}[method]
    return (1 - sign * similarity) if sign else 0 * similarity


def train(engine, method, prior, lessons, refs, sites):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(q.m.SEED)
    params = [
        tuple(torch.nn.Parameter(v.detach().float().clone()) for v in factors)
        for factors in prior
    ]
    flat = [v for ab in params for v in ab]
    opt = torch.optim.AdamW(
        flat, lr=RATE, betas=(0.9, 0.98), weight_decay=0, fused=True
    )
    history = []
    with torch.enable_grad(), q.fit.attach(engine, anchor.SITES, params):
        for j, (step, targets) in enumerate(zip(lessons, refs, strict=True), 1):
            opt.param_groups[0]["lr"] = (
                RATE
                * min(j / 5, 1)
                * (0.55 + 0.45 * math.cos(math.pi * j / len(lessons)))
            )
            opt.zero_grad(set_to_none=True)
            row = []
            for kind, group, donor in zip(SLOTS, step, targets, strict=True):
                states, logits, batch = run_group(engine, group, kind, donor)
                penalty = auxiliary(method, states, donor, sites)
                weights = logits.new_tensor(
                    [v for _, t in group for v in q.fit.weights(t, kind == "puzzles")]
                )
                fit = (
                    F.cross_entropy(logits, batch[1][2], reduction="none") * weights
                ).sum() / len(group)
                ((fit + AUX * penalty) / 2).backward()
                row.extend([fit.item(), penalty.item()])
            torch.nn.utils.clip_grad_norm_(flat, 1, error_if_nonfinite=True)
            opt.step()
            history.append(row)
            if j in (1, 8, 16, 24, 32):
                print("Paired", method, j, *[round(v, 4) for v in row], flush=True)
    return [(a.detach().half(), b.detach().half()) for a, b in params], history


def diagnostic(engine, lessons, refs, sites):
    data = {k: [] for k in ("same", "change", "logic", "riddle")}
    for step, targets in zip(lessons, refs, strict=True):
        for kind, group, donor in zip(SLOTS, step, targets, strict=True):
            states, logits, batch = run_group(engine, group, kind, donor)
            rows, _, labels = batch[1]
            ok = logits.argmax(1).eq(labels)
            choices = [ok[rows == i].tolist() for i in range(len(group))]
            angles = [
                agreement(states, donor, sites[b]).mean(0).tolist() for b in BANDS
            ]
            for i, (l, _, r, _, k, changed) in enumerate(align(group, kind)):
                key = (
                    ("change" if changed else "same")
                    if kind == "tools"
                    else ("logic", "riddle")[i]
                )
                a, b = choices[l], choices[r]
                data[key].append(
                    [a[k] and b[k], all(a) and all(b), angles[0][i], angles[1][i]]
                )
    return data


def factors(gg, source, base, device="cuda"):
    import torch

    f = gg.GGUFReader(str(source))
    bank = {v.name: v.data for v in f.tensors}
    if float(f.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8 or len(
        bank
    ) != 2 * len(anchor.SITES):
        raise ValueError("Changed rank or scale")
    rows = []
    for j in anchor.SITES:
        prefix = q.m.base.b.f.o.names(j)[2]
        a, b = [
            torch.from_numpy(bank[prefix + ext].copy()).to(device)
            for ext in (".lora_a", ".lora_b")
        ]
        if (
            a.shape != (4, base["widths"][j])
            or b.shape != (q.m.HIDDEN, 4)
            or a.dtype != torch.float16
            or b.dtype != torch.float16
        ):
            raise ValueError("Wrong source adapter")
        rows.append((a, b))
    return rows


def validate_diagnostics(data):
    counts = {"same": 18, "change": 18, "logic": 6, "riddle": 6}
    if set(data) != set(counts):
        raise ValueError("Incomplete diagnosis")
    for k, rows in data.items():
        if len(rows) != counts[k] or not all(
            type(hit) is bool
            and type(both) is bool
            and (hit or not both)
            and -1.00001 <= hi <= 1.00001
            and -1.00001 <= lo <= 1.00001
            for hit, both, hi, lo in rows
        ):
            raise ValueError("Invalid predictions or direction cosines")


def validate(data, base, sites):
    if data["sites"] != sites or set(data["files"]) != set(ARMS):
        raise ValueError("Unexpected observations")
    for key in ("wide", "start"):
        validate_diagnostics(data[key])
    initial = {}
    fingerprints = {base["sha256"]}
    for k in ARMS:
        v = data["files"][k]
        if (
            any(
                v[key] != base[key]
                for key in ("model", "widths", "bytes", "parameters", "adapter")
            )
            or v["sha256"] in fingerprints
            or v["adapter"] != path(k).stat().st_size
            or v["bytes"] != model(k).stat().st_size + v["adapter"]
        ):
            raise ValueError("Changed cost or duplicate adapter")
        fingerprints.add(v["sha256"])
        losses = v["losses"]
        if len(losses) != 32 or not all(
            len(r) == 4
            and all(-1e-5 <= x < math.inf for x in r)
            and all(-1e-5 <= v <= 2.00001 for v in r[1::2])
            for r in losses
        ):
            raise ValueError("Invalid fit")
        if k == ARMS[1] and any(r[1::2] != [0, 0] for r in losses):
            raise ValueError("Auxiliary term reached the answer control")
        initial[k] = losses[0]
        if set(v["tests"]) != set(trade.m.STAGES):
            raise ValueError("Missing split")
        for results in v["tests"].values():
            mix.validate(results)
        validate_diagnostics(v["diagnostic"])
    if len({tuple(row[::2]) for row in initial.values()}) != 1 or any(
        abs(a + b - 2) > 1e-5
        for a, b in zip(initial[ARMS[0]][1::2], initial[ARMS[2]][1::2], strict=True)
    ):
        raise ValueError("Mismatched starting points or reversed sign")


def records(file=None):
    doc = read(file or DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed learning experiment")
    parent = s.records()
    validate(
        doc["data"],
        parent["files"][PARENT],
        bands(parent, trade.t.records()["selection"]),
    )
    return doc["data"]


def checked(file=None):
    data = records(file)
    if checksum(model(ARMS[0])) != data["files"][ARMS[0]]["model"] or any(
        checksum(path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Unexpected deployed files")
    return data


def experiment(gg, engine, parent):
    base = parent["files"][PARENT]
    sites = bands(parent, trade.t.records()["selection"])
    return fit_layout(
        gg, engine, base, sites, s.path(PARENT), s.model(PARENT), path, ARMS, METHODS
    )


def fit_layout(gg, engine, base, sites, adapter, packed, output, arms, methods):
    """Use the same frozen lessons and matched controls for either packed width."""
    train_set, held = schedule(anchor.material(True)[0])
    panels = mix.prepare(engine)
    layers = sorted(sites["high"] + sites["low"])
    wide = trade.m.narrow.rank.original(gg, "cuda", mix.WIDE)
    prior = factors(gg, adapter, base)
    with q.fit.attach(engine, anchor.SITES, wide):
        refs = teach(engine, train_set, layers)
        out = teach(engine, held, layers)
        teacher = diagnostic(engine, held, out, sites)
    if any(
        abs(x - 1) > 1e-5 for rows in teacher.values() for row in rows for x in row[2:]
    ):
        raise ValueError("Wide directions did not replay")

    def evaluate(weights):
        with q.fit.attach(engine, anchor.SITES, weights):
            return {
                "diagnostic": diagnostic(engine, held, out, sites),
                "tests": {k: mix.measure(engine, v) for k, v in panels.items()},
            }

    book = q.m.base.decode(gg, packed, base["model"])
    files = {}
    with trade.b.f.apply(engine, book, [], sites=[]):
        start = evaluate(prior)
        if start["tests"] != base["tests"]:
            raise ValueError("Packed parent did not replay")
        for name, method in zip(arms, methods, strict=True):
            weights, losses = train(engine, method, prior, train_set, refs, sites)
            expected = evaluate(weights)
            loaded = q.fit.down_lora.export(
                gg, output(name), weights, layers=anchor.SITES, alpha=8
            )
            replay = evaluate(loaded)
            if replay != expected or replay == start:
                raise ValueError("Inert or changed fit on reload")
            files[name] = {
                **{
                    k: base[k]
                    for k in ("model", "widths", "bytes", "parameters", "adapter")
                },
                "sha256": checksum(output(name)),
                "losses": losses,
                **replay,
            }
            print("Verified paired adapter", name, flush=True)
        if start != evaluate(prior):
            raise ValueError("Packed rollback failed")
    with q.fit.attach(engine, anchor.SITES, wide):
        if (
            teacher != diagnostic(engine, held, out, sites)
            or mix.measure(engine, panels["check"])
            != read(s.SOURCE.DONE)["data"]["wide"]
        ):
            raise ValueError("Wider model did not return")
    return {
        "sites": sites,
        "files": files,
        "wide": teacher,
        "start": start["diagnostic"],
    }


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    parent = s.checked()
    anchor.checked()
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(gg, engine, parent)
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed input or failed rollback")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified paired distillation and both rollbacks", flush=True)


if __name__ == "__main__":
    run()
