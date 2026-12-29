"""Replay the last layer alone and compare tool contrast to the complete vocabulary."""

import math
from statistics import mean

import rule_local_repair as r
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

m, q = r.m, r.q
SITE = 25
ROOT = r.ROOT
DONE = ROOT / "final-response.json"
PANELS = ("Check", "Reworded")
PATCHES = ("Wide output", *r.ARMS)
ALL = ("Parent", *PATCHES, *("All " + k for k in r.ARMS), "During")


def job():
    from campaign import Work

    return Work(
        "rule-local-fidelity",
        DONE,
        ("./torch-run", "rule_local_fidelity.py"),
        (r.DONE,),
    )


def inputs(tok):
    groups = m.turns.material()
    pairs = m.turns.encode(tok, groups)[1]
    panels = m.inputs(tok)
    if digest(panels) != r.PIN:
        raise ValueError("Changed calibration")
    first = m.openings(panels["check"])
    second = []
    for j in range(0, 48, 4):
        for k in range(4):
            a, b = groups[1][j][k], groups[1][j + 1][k]
            idx = (j + 1) * len(m.turns.KINDS) + k
            _, p, y = pairs[idx]
            if (
                a["gold"] != b["gold"]
                or a["user"] == b["user"]
                or first[len(second)][1] != y[:1]
            ):
                raise ValueError("Wrong rephrasing")
            second.append((p, y[:1]))
    if len({tuple(p) for p, _ in first + second}) != 96:
        raise ValueError("Missing or repeated decisions")
    return dict(zip(PANELS, (first, second), strict=True))


def config():
    return {
        "version": 1,
        "parent": read(r.DONE)["digest"],
        "site": SITE,
        "material": digest(m.turns.material()),
        "batch": m.BATCH,
    }


def adapter(gg, path, widths, ranks):
    import torch

    src = gg.GGUFReader(str(path))
    book = {v.name: v.data for v in src.tensors}
    if float(src.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8 or len(
        book
    ) != 2 * sum(bool(k) for k in ranks):
        raise ValueError("Wrong adapter")
    out = {}
    for i, (width, rank) in enumerate(zip(widths, ranks, strict=True)):
        if not rank:
            continue
        a, w = (
            torch.from_numpy(book[m.files.cut.f.o.names(i)[2] + end].copy()).cuda()
            for end in (".lora_a", ".lora_b")
        )
        if a.shape != (rank, width) or w.shape != (q.m.HIDDEN, rank):
            raise ValueError("Invalid projection")
        out[i] = m.effective([(a, w)])[0]
    return out


def metrics(z, gold, tool_margin):
    import torch

    chosen = z.argmax(-1)
    rows = torch.arange(len(z), device=z.device)
    scores = z[rows, gold]
    other = z.clone()
    other[rows, gold] = -torch.inf
    gap = scores - other.max(1).values
    return torch.stack((tool_margin, gap, (chosen == gold).float()), dim=1).tolist()


def batch(engine, items, original, wide, parent, repairs):
    import torch

    import projection_exchange as replay

    ids, (rows, pos, gold) = q.pack(engine, items)
    ix = rows, pos
    if gold.tolist() != [m.c.FACT, m.c.WEB] * (len(gold) // 2):
        raise ValueError("Unpaired commands")
    body = q.core.backbone_of(engine)
    layer = body.layers[SITE].mlp.down_proj
    head = engine.model.lm_head
    vocab = head.weight[[m.c.FACT, m.c.WEB]]
    results = {}
    effects = {}

    def evaluate(h):
        v = torch.nn.functional.linear(h, vocab).float()
        return metrics(head(h).float(), gold, v[:, 0] - v[:, 1])

    def attach(weights):
        return q.fit.attach(engine, list(weights), list(weights.values()))

    def save(module, args, out):
        ys.append(out[ix].float())

    ys = []
    with attach(parent), layer.register_forward_hook(save):
        parts, state, h = m.collect(engine, ids, ix, wide, original, [SITE], True)
        results["Parent"] = evaluate(h)
    baseline = ys.pop()
    changes = {"Wide output": parts[SITE][1]}
    expected = {}
    for key, weights in repairs.items():
        with attach({SITE: weights[SITE]}), layer.register_forward_hook(save):
            expected[key] = evaluate(replay.suffix(body, state, ix, SITE))
        changes[key] = ys.pop() - baseline
        with attach(weights):
            results["All " + key] = evaluate(replay.forward(body, (ids, ix)))

    def patch(delta):
        def inject(module, args, out):
            v = out.clone()
            v[ix] = (out[ix].float() + delta).to(out)
            return v

        with layer.register_forward_hook(inject):
            return evaluate(replay.suffix(body, state, ix, SITE))

    swap = rows ^ 1
    with attach(parent):
        for key, delta in changes.items():
            own = patch(delta)
            other = patch(delta[swap])
            if key in expected and own != expected[key]:
                raise ValueError(
                    "Activation replay differs from actual final projection"
                )
            results[key] = own
            effects[key] = [
                [x[0] - base[0], y[0] - base[0]]
                for x, y, base in zip(own, other, results["Parent"], strict=True)
            ]
        if not torch.equal(h, replay.forward(body, (ids, ix))):
            raise ValueError("Changed parent state")
    return results, effects


def study(engine, gg, source):
    panels = inputs(engine.tok)
    wide = q.core.remember(engine)
    weights = m.narrow.rank.original(gg, "cuda", "during")
    original = dict(zip(r.a.SITES, weights, strict=True))
    parent_file = r.SOURCE.checked()["files"][r.PARENT]
    widths = parent_file["widths"]
    parent = adapter(
        gg,
        r.SOURCE.path(r.PARENT),
        widths,
        [4 if i in original else 0 for i in q.LAYERS],
    )
    repairs = {
        k: adapter(gg, r.path(k), widths, source["files"][k]["ranks"]) for k in r.ARMS
    }
    packed = q.m.base.decode(gg, r.model(r.ARMS[0]), parent_file["model"])
    data = {
        label: {"results": {k: [] for k in ALL}, "effects": {k: [] for k in PATCHES}}
        for label in PANELS
    }

    def intact():
        result = {}
        with q.fit.attach(engine, r.a.SITES, weights):
            for label, items in panels.items():
                result[label] = []
                for j in range(0, len(items), m.BATCH):
                    packed_batch = q.pack(engine, items[j : j + m.BATCH])
                    z = q.forward(engine, packed_batch)
                    result[label].extend(
                        metrics(z, packed_batch[1][2], z[:, m.c.FACT] - z[:, m.c.WEB])
                    )
        return result

    reference = intact()
    with r.b.f.apply(engine, packed, [], sites=[]):
        for label, items in panels.items():
            data[label]["results"]["During"] = reference[label]
            for j in range(0, len(items), m.BATCH):
                v, w = batch(
                    engine, items[j : j + m.BATCH], original, wide, parent, repairs
                )
                for name, rows in v.items():
                    data[label]["results"][name].extend(rows)
                for name, rows in w.items():
                    data[label]["effects"][name].extend(rows)
                print("Replayed final responses", label, j + m.BATCH, flush=True)
    if intact() != reference:
        raise ValueError("Changed original predictions")
    return data


def checked(path=None):
    doc = read(path or DONE)
    data = doc["data"]
    if (
        doc["digest"] != digest(data)
        or doc["config"] != config()
        or set(data) != set(PANELS)
        or data["Check"]["effects"]["Wide output"]
        != r.records()["maps"]["check"][str(SITE)]
    ):
        raise ValueError("Changed last-layer contrast")
    for part in data.values():
        for name, keys, size in (("results", ALL, 3), ("effects", PATCHES, 2)):
            if set(part[name]) != set(keys):
                raise ValueError("Missing projection")
            for rows in part[name].values():
                if len(rows) != 48 or any(
                    len(v) != size
                    or not all(map(math.isfinite, v))
                    or (size == 3 and v[2] not in (0, 1))
                    for v in rows
                ):
                    raise ValueError("Invalid predictions")
    return data


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    source = r.checked()
    gg = q.m.base.tensors.library()
    src, _ = q.m.layer_trial.file_info(r.a.MODEL)
    sha = m.narrow.config()["parent"]
    engine, _ = q.m.load_deployed(gg, q.m.base.decode(gg, src, sha))
    before = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(engine, gg, source)
    if (
        q.m.base.fingerprint(engine.model) != before
        or checksum(src) != sha
        or cfg != config()
    ):
        raise ValueError("Original changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified last-layer exchange", flush=True)


def summary(rows):
    return [int(sum(x[2] for x in rows[j::2])) for j in (0, 1)] + [
        sum(bool(x[2] and y[2]) for x, y in zip(rows[::2], rows[1::2], strict=True)),
        *(f"{mean(x[1] for x in rows[j::2]):+.3f}" for j in (0, 1)),
    ]


def report():
    if not DONE.exists():
        return []
    lines = []
    for label, part in checked().items():
        for name in ALL:
            changes = part["effects"].get(name)
            effect = f"{mean(m.contrast(changes)):+.4f}" if changes else "—"
            lines.append(row(label, name, effect, *summary(part["results"][name])))
    return [
        "### Does the final projection preserve the decision signal?",
        "",
        "The [last-layer replay](ACTIVATIONS.md#does-the-projection-reproduce-the-signal-it-was-meant-to-restore) uses 24 matched pairs per wording. Exchange compares the database versus web effect of the correct output change with the change from the opposite display. Wide output uses the wider layer at the same reduced input. The three individual edits change only the last projection. All uses the entire exported adapter at every position. During runs the wider model throughout.",
        "",
        "Database and Web count correct first tokens against the full vocabulary. Both requires the correct first token on each side. Gap is the mean score of the required token minus the highest other score. Correct first tokens need not yield correct arguments or completed searches.",
        "",
        "| Sample | Intervention | Exchange | Database /24 | Web /24 | Both /24 | Database gap | Web gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    run()
