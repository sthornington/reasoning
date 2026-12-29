"""Causal card lookup edits within an already deployed narrow adapter."""

import math
from contextlib import ExitStack
from statistics import mean

import rule_anchor_narrow as narrow
import rule_anchor_route as route
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

anchor, fit, m, rank = narrow.anchor, narrow.fit, narrow.m, narrow.rank
ROOT = narrow.ROOT / "missing"
DONE = ROOT / "fit.json"
PARENT = "shield"
ARMS = ("card-needed", "card-either", "card-present")
KINDS = ("missing", "supplied", "unrelated", "mismatch", "applicable", "reading")
SITES = narrow.LAYERS
RANK = narrow.RANK
RIDGE = 0.002
FACT, WEB = 19267, 1488
GAIN = 2.0
CAP = 0.25
SHORTLIST = 8
KEEP = 4
BATCH = 12


def path(name):
    if name not in ARMS:
        raise ValueError("Unregistered card edit")
    return ROOT / (name + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-narrow-card",
        DONE,
        ("./torch-run", "rule_narrow_card.py"),
        (narrow.DONE, route.DONE),
    )


def remove_measurement(row):
    lines = row["user"].splitlines()
    if (
        len(lines) != 5
        or not lines[-2].startswith("USGS ")
        or not lines[-1].startswith("Lookups remaining")
    ):
        raise ValueError("Unexpected evidence display")
    return {**row, "user": "\n".join(lines[:-2] + lines[-1:])}


def material():
    panels = []
    for block in route.displays():
        out = []
        for j in range(0, len(block), 4):
            batch = block[j : j + 4]
            if tuple(k for k, _ in batch) != route.SKILLS[:4]:
                raise ValueError("Incomplete training group")
            match, other, card, readout = [r for _, r in batch]
            if match["gold"] != other["gold"] or remove_measurement(
                match
            ) != remove_measurement(other):
                raise ValueError("Wrong card requirement")
            if remove_measurement(card)["user"] != remove_measurement(readout)["user"]:
                raise ValueError("Card context changed")
            out.append(
                [
                    remove_measurement(other),
                    remove_measurement(card),
                    other,
                    card,
                    match,
                    readout,
                ]
            )
        panels.append(out)
    if list(map(len, panels)) != [24, 48]:
        raise ValueError("Missing training topics")
    return panels


def config():
    files = narrow.checked()["files"]
    return {
        "version": 1,
        "source": files[PARENT]["sha256"],
        "width": narrow.config()["base"],
        "anchors": anchor.config(),
        "displays": digest(material()),
        "gain": GAIN,
        "cap": CAP,
        "penalty": RIDGE,
        "shortlist": SHORTLIST,
        "keep": KEEP,
        "rank": RANK,
        "batch": BATCH,
        "prompt": route.PROMPT,
    }


def encode(tok, groups):
    train, protected = anchor.material()
    seen = {tuple(p) for batch in [*train, protected] for g in batch for p, _ in g}
    panels = []
    for panel in groups:
        tasks = []
        for group in panel:
            for k, row, legal in zip(
                KINDS,
                group,
                ((FACT,), (WEB,), (FACT,), (WEB,), (FACT,), (57445, 14089)),
                strict=True,
            ):
                p, t = m.nt.transfer.encode(tok, row)
                if (
                    tuple(p) in seen
                    or p[-4:] != [34, 35, 6566, 1058]
                    or t[0] not in legal
                    or t[-1] != 2
                ):
                    raise ValueError("Changed action or repeated prompt")
                seen.add(tuple(p))
                tasks.append((k, p, t))
        panels.append(tasks)
    return panels


def parent(gg, source=None):
    import torch

    f = gg.GGUFReader(str(narrow.path(PARENT) if source is None else source))
    data = {t.name: t.data for t in f.tensors}
    if (
        len(data) != 2 * len(SITES)
        or float(f.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 4 * RANK
    ):
        raise ValueError("Unexpected parent")
    params = []
    for i in SITES:
        a, b = (
            torch.from_numpy(data[m.base.b.f.o.names(i)[2] + ext].copy()).cuda()
            for ext in (".lora_a", ".lora_b")
        )
        if a.shape != (RANK * 2, narrow.cut.WIDTH) or b.shape != (m.HIDDEN, 2 * RANK):
            raise ValueError("Different repair")
        params.append((a, b))
    return params


def prompts(engine, examples):
    result = []
    empty = [row for row in examples if row[0] in KINDS[:2]]
    for j in range(0, len(empty), BATCH):
        rows = empty[j : j + BATCH]
        inputs = m.nt.transfer.batch(
            [(p, t[:1]) for _, p, t in rows], engine.tok.pad_token_id, "cuda"
        )
        if inputs[1][2].tolist() != [FACT, WEB] * (len(rows) // 2):
            raise ValueError("Unpaired prompts")
        result.append(inputs)
    return result


def margin(engine, batch):
    import torch.nn.functional as F

    x, (ids, pos, _) = batch
    h = m.base.core.backbone_of(engine)(input_ids=x, use_cache=False).last_hidden_state[
        ids, pos
    ]
    z = F.linear(h, engine.model.lm_head.weight[[FACT, WEB]]).float()
    return z[:, 0] - z[:, 1]


def direction(output, gradient, rms):
    import torch

    b = output.double()
    g = gradient.double()
    coeff = torch.linalg.solve(b.T @ b, b.T @ g)
    strength = (b @ coeff).norm()
    if not torch.isfinite(strength) or strength <= 0 or not 0 < rms < math.inf:
        raise ValueError("Inactive update direction")
    scale = min(CAP * rms, GAIN / strength.item())
    # Adapter multiplier is two. The requested displacement is in residual coordinates.
    vector = (coeff * (0.5 * scale / strength)).float()
    shift = 2 * (output.float() @ vector)
    return vector, shift, float(strength * CAP * rms)


def gradients(engine, batches, params):
    import torch

    sums = [0.0] * len(SITES)
    sizes = [0.0] * len(SITES)
    n = 0
    with torch.enable_grad():
        for batch in batches:
            ids, pos, _ = batch[1]
            deltas = []

            def capture(module, args, out, ids=ids, pos=pos, deltas=deltas):
                i = len(deltas)
                point = out[ids, pos]
                sizes[i] += point.detach().float().norm(dim=1).sum()
                v = torch.zeros_like(point, requires_grad=True)
                deltas.append(v)
                result = out.clone()
                result[ids, pos] = point + v
                return result

            with ExitStack() as stack:
                for layer in m.base.core.layers_of(engine):
                    stack.enter_context(
                        layer.mlp.down_proj.register_forward_hook(capture)
                    )
                scores = margin(engine, batch)
                for i, g in enumerate(torch.autograd.grad(scores.sum(), deltas)):
                    sums[i] += g.float().sum(dim=0)
            n += len(ids)
    return {
        i: direction(params[i][1][:, RANK:], sums[i] / n, float(sizes[i] / n))
        for i in SITES
    }


def intervention(engine, batches, i, shift):
    import torch

    layer = m.base.core.layers_of(engine)[i].mlp.down_proj
    values = []
    for batch in batches:
        ids, pos, _ = batch[1]

        def change(module, args, out, ids=ids, pos=pos):
            result = out.clone()
            result[ids, pos] += shift.to(out)
            return result

        with layer.register_forward_hook(change):
            values.append(margin(engine, batch))
    return torch.cat(values)


def signed(engine, batches, dirs, candidates):
    import torch

    def baseline():
        return torch.cat([margin(engine, b) for b in batches])

    original = baseline()
    effects = {}
    for i in candidates:
        d = dirs[i][1]
        up = intervention(engine, batches, i, d)
        down = intervention(engine, batches, i, -d)
        effects[i] = [
            float((up - original).mean()),
            float((down - original).mean()),
            float((up - down).mean() / 2),
        ]
        print("Measured", i, round(effects[i][-1], 5), flush=True)
    if not torch.equal(original, baseline()):
        raise ValueError("Removing activation intervention changed logits")
    return effects


def sampled(group):
    slots = []
    targets = []
    for i, (kind, p, t) in enumerate(group):
        n = len(p) - 1
        if kind not in KINDS or n < route.PROMPT or len(t) < 2:
            raise ValueError("Unrecognized request")
        before = [j * (n - 1) // (route.PROMPT - 1) for j in range(route.PROMPT)]
        for j in (*before, *range(n, n + len(t))):
            slots.append((i, j))
            absent = float(j == n and kind == "missing")
            present = float(j == n and kind == "supplied")
            targets.append((absent, absent + present, present))
    return slots, targets


def collect(engine, batches, sites):
    import torch

    features = {k: [] for k in sites}
    labels = []
    for group, batch in batches:
        slots, targets = sampled(group)
        labels.extend(targets)
        ix = tuple(torch.tensor(slots, device=batch[0].device).T)

        def capture(i, ix=ix):
            def hook(module, args):
                features[i].append(args[0][ix].clone())

            return hook

        with ExitStack() as stack:
            for i in sites:
                layer = m.base.core.layers_of(engine)[i].mlp.down_proj
                stack.enter_context(layer.register_forward_pre_hook(capture(i)))
            m.base.core.backbone_of(engine)(input_ids=batch[0], use_cache=False)
    return {k: torch.cat(v) for k, v in features.items()}, labels


def edit_rows(x, labels, q):
    import torch

    if x.ndim != 2 or len(x) != len(labels) or len(labels[0]) != len(ARMS):
        raise ValueError("Incomplete features")
    x = x.float()
    norms = x.norm(dim=1, keepdim=True)
    if not torch.all(norms > 0):
        raise ValueError("Empty feature")
    z = anchor.project(x / norms, q)
    y = x.new_tensor(labels) / norms
    gram = z @ z.T
    gram.diagonal().add_(RIDGE * gram.diagonal().mean())
    readout = anchor.project(torch.linalg.solve(gram, y).T @ z, q)
    scales = readout.norm(dim=1, keepdim=True)
    if not torch.all(scales > 0):
        raise ValueError("Degenerate card fit")
    return readout * (scales[:1] / scales)


def changes(pair, vector, readouts):
    import torch

    from rule_anchor_gain import size

    a, b = pair
    count = len(vector)
    if (
        len(a) != 2 * count
        or b.shape[1] != 2 * count
        or readouts.shape != (len(ARMS), a.shape[1])
    ):
        raise ValueError("Different transfer rank")
    proposals = {}
    lengths = []
    for key, r in zip(ARMS, readouts, strict=True):
        first = a[:count]
        after = (a[count:].float() + vector[:, None] * r[None, :]).to(a)
        lengths.append(2 * size((after.double() - a[count:].double(), b[:, count:])))
        proposals[key] = (torch.cat((first, after)), b)
    if not all(0 < v < math.inf and abs(v / lengths[0] - 1) < 0.01 for v in lengths):
        raise ValueError("Weight changes not matched after rounding")
    return proposals, lengths


def accuracy(engine, batches, weights):
    values = []
    with fit.attach(engine, SITES, weights):
        for group, batch in batches:
            top, loss = rank.predictions(engine, batch)
            start = 0
            for k, _, t in group:
                end = start + len(t)
                values.append(
                    (k, top[start] == t[0], top[start:end] == t, mean(loss[start:end]))
                )
                start = end
            if start != len(top):
                raise ValueError("Truncated diagnostic")
    return values


def summary(values):
    if len(values) % len(KINDS) or any(
        v[0] != KINDS[i % len(KINDS)] for i, v in enumerate(values)
    ):
        raise ValueError("Unmatched card group")
    result = {}
    for i, k in enumerate(KINDS):
        rows = values[i :: len(KINDS)]
        result[k] = [
            len(rows),
            sum(r[1] for r in rows),
            sum(r[2] for r in rows),
            mean(r[3] for r in rows),
        ]
    result["pairs"] = [
        [
            sum(
                x[j] and y[j]
                for x, y in zip(values[i::6], values[i + 1 :: 6], strict=True)
            )
            for j in (1, 2)
        ]
        for i in (0, 2, 4)
    ]
    return result


def select(values, n):
    if len(values) < n or not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Missing causal effect")
    return sorted(sorted(values, key=lambda i: (-values[i], i))[:n])


def study(engine, gg, examples, weights):

    native = narrow.data()[:2]
    cohorts = [m.nt.transfer.batch(g, engine.tok.pad_token_id, "cuda") for g in native]
    openings = [prompts(engine, g) for g in examples]
    sets = [route.batches(engine, g) for g in examples]
    core = [(a[:RANK], b[:, :RANK]) for a, b in weights]
    with fit.attach(engine, SITES, core):
        bases, _ = anchor.collect(engine, cohorts[0], native[0], sites=SITES)
    with fit.attach(engine, SITES, weights):
        original = anchor.observe(engine, cohorts)
        dirs = gradients(engine, openings[0], weights)
        best = select({i: v[2] for i, v in dirs.items()}, SHORTLIST)
        effects = signed(engine, openings[0], dirs, best)
        chosen = select({i: v[2] for i, v in effects.items()}, KEEP)
        repeat = signed(engine, openings[1], dirs, chosen)
        features, targets = collect(engine, sets[0], chosen)
    print("Selected", chosen, flush=True)
    edits = {k: list(weights) for k in ARMS}
    info = []
    for i in SITES:
        row = {
            "site": i,
            "predicted": dirs[i][2],
            "fit": effects.get(i),
            "check": repeat.get(i),
        }
        if i in chosen:
            r = edit_rows(features[i], targets, bases[i])
            fixed, row["norms"] = changes(weights[i], dirs[i][0], r)
            for k in ARMS:
                edits[k][i] = fixed[k]
        info.append(row)
    files = {}
    tests = {PARENT: [summary(accuracy(engine, b, weights)) for b in sets]}
    base = rank.predictions(engine, sets[1][0][1])
    for k, w in edits.items():
        with fit.attach(engine, SITES, w):
            predicted = anchor.observe(engine, cohorts)
        checks = [accuracy(engine, b, w) for b in sets]
        loaded = fit.down_lora.export(gg, path(k), w, layers=SITES, alpha=4 * RANK)
        with fit.attach(engine, SITES, loaded):
            if predicted != anchor.observe(engine, cohorts):
                raise ValueError("Reload changed native checks")
        for b, result in zip(sets, checks, strict=True):
            if accuracy(engine, b, loaded) != result:
                raise ValueError("Reload changed tool predictions")
        if base != rank.predictions(engine, sets[1][0][1]):
            raise ValueError("Narrow rollback failed")
        files[k] = {
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
            "native": anchor.comparison(original, predicted),
        }
        tests[k] = [summary(v) for v in checks]
        print("Verified", k, tests[k][1]["pairs"], flush=True)
    with fit.attach(engine, SITES, weights):
        if original != anchor.observe(engine, cohorts):
            raise ValueError("Changed parent")
    return {
        "files": files,
        "diagnostics": tests,
        "sites": info,
        "positions": len(targets),
    }


def validate(data, budget):
    info = data["sites"]
    if [r["site"] for r in info] != SITES or data["positions"] <= 144 * route.PROMPT:
        raise ValueError("Missing layers or positions")
    best = select({r["site"]: r["predicted"] for r in info}, SHORTLIST)
    if [r["site"] for r in info if r["fit"] is not None] != best:
        raise ValueError("Unexpected shortlist")
    chosen = select({i: info[i]["fit"][2] for i in best}, KEEP)
    for i, r in enumerate(info):
        if (r["check"] is not None) != (i in chosen) or ("norms" in r) != (i in chosen):
            raise ValueError("Unexpected site")
        for hook in (r["fit"], r["check"]):
            if hook is not None:
                pos, neg, shift = hook
                if not (
                    all(math.isfinite(v) for v in hook)
                    and abs(shift - (pos - neg) * 0.5) < 1e-4
                ):
                    raise ValueError("Unverified intervention")
        if i in chosen:
            n = r["norms"]
            if len(n) != len(ARMS) or not all(
                0 < z < math.inf and abs(z / n[0] - 1) < 0.01 for z in n
            ):
                raise ValueError("Mismatched updates")
    files = data["files"]
    if set(files) != set(ARMS) or len({r["sha256"] for r in files.values()}) != len(
        ARMS
    ):
        raise ValueError("Missing file")
    for f in files.values():
        if f["bytes"] != budget or len(f["native"]) != 8:
            raise ValueError("Missing transfer costs")
        for n, d, a, b in f["native"]:
            if not (0 <= d <= n and n > 0 and 0 <= a < math.inf and 0 <= b < math.inf):
                raise ValueError("Native check failed")
    tests = data["diagnostics"]
    if set(tests) != {PARENT, *ARMS}:
        raise ValueError("Missing displays")
    for vals in tests.values():
        for r, count in zip(vals, (24, 48), strict=True):
            if set(r) != {*KINDS, "pairs"}:
                raise ValueError("Incorrect breakdown")
            for k in KINDS:
                n, start, full, loss = r[k]
                if not (
                    n == count and 0 <= full <= start <= n and 0 <= loss < math.inf
                ):
                    raise ValueError("Bad display total")
            for i, (opening, action) in zip((0, 2, 4), r["pairs"], strict=True):
                if not 0 <= action <= opening <= count:
                    raise ValueError("Wrong paired totals")
                for j, num in enumerate((opening, action), 1):
                    a, b = r[KINDS[i]][j], r[KINDS[i + 1]][j]
                    if not a + b - count <= num <= min(a, b):
                        raise ValueError("Impossible intersection")


def checked(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or digest(data) != doc["digest"]:
        raise ValueError("Changed comparison")
    validate(data, narrow.path(PARENT).stat().st_size)
    for k, f in data["files"].items():
        if f["sha256"] != checksum(path(k)) or path(k).stat().st_size != f["bytes"]:
            raise ValueError("Edited deployment changed")
    return data


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    gg = m.base.tensors.library()
    file, _ = m.layer_trial.file_info(anchor.MODEL)
    book = m.base.decode(gg, file, cfg["anchors"]["model"])
    cut = narrow.verify_cut(gg, book, narrow.config())
    engine, _ = m.load_deployed(gg, book)
    before = m.base.fingerprint(engine.model)
    groups = encode(engine.tok, material())
    if (
        digest(groups)
        != "a97e52f16679b36c8b8b4bb25403141c95c23061c3afeaefbba1ecceccdd02ec"
    ):
        raise ValueError("Different training displays")
    with torch.no_grad(), narrow.narrower(engine, cut):
        results = study(engine, gg, groups, parent(gg))
    if (
        before != m.base.fingerprint(engine.model)
        or cfg != config()
        or checksum(narrow.MODEL) != cfg["width"]
    ):
        raise ValueError("Changed deployment or calibration")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": results, "digest": digest(results)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified causal edits", flush=True)


if __name__ == "__main__":
    run()
