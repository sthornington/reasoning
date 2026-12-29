"""Find where a width cut destroys decisions by passing one computation into the other."""

import itertools
import math
from statistics import mean

import projection_exchange as replay
import rule_local_fidelity as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r, m, q = f.r, f.m, f.q
b = r.b
ROOT = f.ROOT / "handoff"
DONE = ROOT / "map.json"
PANELS = ("Select", *f.PANELS)
MODES = ("Prefix", "Last", "Exchanged", "Tail")
DEPTH = len(q.LAYERS)


def job():
    from campaign import Work

    return Work(
        "rule-handoff-map",
        DONE,
        ("./torch-run", "rule_handoff.py"),
        (f.DONE, r.SOURCE.DONE),
    )


def config():
    return {
        "version": 1,
        "inputs": r.PIN,
        "control": read(f.DONE)["digest"],
        "source": read(r.SOURCE.DONE)["digest"],
        "batch": m.BATCH,
    }


def drops(source):
    return [
        m.files.cut.COUNT - w // m.files.cut.BLOCK
        for w in source["files"][r.PARENT]["widths"]
    ]


def boundaries(cut):
    if (
        len(cut) != DEPTH
        or cut.count(18) != 8
        or cut.count(9) != 10
        or cut.count(0) != 8
        or cut[-1] != 18
    ):
        raise ValueError("Unexpected original cuts")
    return [0, *[i + 1 for i, n in enumerate(cut) if n]]


def join(cut, depth, prefix):
    if depth < 0 or depth > len(cut):
        raise ValueError("Invalid boundary")
    return [0 if (i < depth) == prefix else n for i, n in enumerate(cut)]


def copies(engine, gg, source, all_masks=False):
    original = dict(
        zip(r.a.SITES, m.narrow.rank.original(gg, "cuda", "during"), strict=True)
    )
    cut = drops(source)
    book = []
    for i, wide in enumerate(q.core.remember(engine)):
        choices = (0, 9, 18) if all_masks else sorted({0, cut[i]})
        book.append(
            {
                n: b.slice_layer(
                    wide, original.get(i), source["plans"][i][str(n)], m.files.cut.BLOCK
                )
                for n in choices
            }
        )
    return book


def inputs(tok):
    rows = m.inputs(tok)
    if digest(rows) != r.PIN:
        raise ValueError("Changed inputs")
    splits = {"Select": m.openings(rows["selection"]), **f.inputs(tok)}
    if len({tuple(p) for v in splits.values() for p, y in v}) != 144:
        raise ValueError("Missing or repeated opening")
    return splits


def trace(body, payload):
    terminal = []

    def final(module, args):
        terminal.append((args, {}))

    with body.norm.register_forward_pre_hook(final):
        states, h = replay.trace(body, payload)
    if len(terminal) != 1 or len(states) != DEPTH:
        raise ValueError("Incomplete trace")
    return states + terminal, h


def transplant(narrow, wide, ix, exchange):
    """Change just the decision state at each prompt's own final position."""
    if narrow.shape != wide.shape or len(narrow) % 2:
        raise ValueError("Unmatched states")
    out = narrow.clone()
    if exchange:
        diff = wide[ix].float() - narrow[ix].float()
        out[ix] = (
            narrow[ix].float() + diff.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
        ).to(out)
    else:
        out[ix] = wide[ix]
    return out


def resume(body, cache, ix, depth):
    # The extra terminal entry captures the input to the final normalization.
    if len(cache) != len(body.layers) + 1 or not 0 <= depth < len(cache):
        raise ValueError("Unmatched decoder depth")
    if depth == len(body.layers):
        return body.norm(cache[depth][0][0])[ix]
    return replay.suffix(body, cache[:-1], ix, depth)


def with_input(cache, i, x):
    changed = cache.copy()
    args, kw = cache[i]
    changed[i] = ((x, *args[1:]), kw)
    return changed


def measure(engine, items, book, cut, probe):
    import torch

    ids, (rows, cols, labels) = q.pack(engine, items)
    if labels.tolist() != [m.c.FACT, m.c.WEB] * (m.BATCH // 2):
        raise ValueError("Unpaired decisions")
    ix = (rows, cols)
    body = q.core.backbone_of(engine)

    def readout(h):
        z = engine.model.lm_head(h).float()
        return f.metrics(z, labels, z[:, m.c.FACT] - z[:, m.c.WEB])

    intact = [0] * DEPTH
    with b.change(engine, book, intact):
        wide, teacher = trace(body, (ids, ix))
    depths = boundaries(cut)
    results = {str(i): {} for i in depths}
    with b.change(engine, book, cut):
        narrow, parent = trace(body, (ids, ix))
        for i in depths:
            out = results[str(i)]
            x = wide[i][0][0]
            y = narrow[i][0][0]
            for mode in MODES[:3]:
                v = x if mode == "Prefix" else transplant(y, x, ix, mode == "Exchanged")
                out[mode] = readout(resume(body, with_input(narrow, i, v), ix, i))
            if i == 0 and any(v != readout(parent) for v in out.values()):
                raise ValueError("Identity intervention changed output")
        if not torch.equal(parent, replay.forward(body, (ids, ix))):
            raise ValueError("Residual intervention remained")
    with b.change(engine, book, intact):
        for i in depths:
            results[str(i)]["Tail"] = readout(resume(body, narrow, ix, i))
        if not torch.equal(teacher, replay.forward(body, (ids, ix))):
            raise ValueError("Unmodified predictions changed")
    for key, expected in (("0", parent), (str(DEPTH), teacher)):
        if results[key]["Prefix"] != readout(expected) or results[key][
            "Last"
        ] != readout(expected):
            raise ValueError("Wrong endpoint")
    if probe:
        for i in depths[1:]:
            for mode in ("Prefix", "Tail"):
                with b.change(engine, book, join(cut, i, mode == "Prefix")):
                    actual = readout(replay.forward(body, (ids, ix)))
                if actual != results[str(i)][mode]:
                    raise ValueError(
                        "Activation does not match the corresponding weight edit"
                    )
    return results


def step_scores(table, cut):
    """Gain in the required token's margin, averaged over two restoration orders."""
    depths = boundaries(cut)
    scores = {}
    for before, after in itertools.pairwise(depths):
        a, c = table[str(before)], table[str(after)]
        scores[after - 1] = mean(
            (forward[1] - prior[1] + back[1] - later[1]) / 2
            for prior, forward, back, later in zip(
                a["Prefix"], c["Prefix"], a["Tail"], c["Tail"], strict=True
            )
        )
    return scores


def checked(path=None):
    doc = read(path or DONE)
    data = doc["data"]
    cut = drops(r.SOURCE.records())
    previous = f.checked()
    depths = boundaries(cut)
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or set(data) != set(PANELS)
    ):
        raise ValueError("Invalid trace")
    for label, table in data.items():
        if set(table) != set(map(str, depths)):
            raise ValueError("Missing boundary")
        for values in table.values():
            if set(values) != set(MODES):
                raise ValueError("Missing direction")
            for rows in values.values():
                if len(rows) != 48 or not all(
                    len(v) == 3 and all(map(math.isfinite, v)) and v[2] in (0, 1)
                    for v in rows
                ):
                    raise ValueError("Changed predictions")
        initial, end = table["0"], table[str(DEPTH)]
        if (
            initial["Prefix"] != end["Tail"]
            or initial["Tail"] != end["Prefix"]
            or initial["Last"] != initial["Exchanged"]
            or initial["Prefix"] != initial["Last"]
            or end["Prefix"] != end["Last"]
        ):
            raise ValueError("Mismatched crossover controls")
        if label in f.PANELS:
            for key, field in (("Parent", "Prefix"), ("During", "Tail")):
                if [v[1:] for v in initial[field]] != [
                    v[1:] for v in previous[label]["results"][key]
                ]:
                    raise ValueError("Changed parent or wider predictions")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    source = r.SOURCE.checked()
    cut = drops(source)
    gg = q.m.base.tensors.library()
    src, _ = q.m.layer_trial.file_info(r.a.MODEL)
    sha = m.narrow.config()["parent"]
    engine, _ = q.m.load_deployed(gg, q.m.base.decode(gg, src, sha))
    before = q.m.base.fingerprint(engine.model)
    data = {}
    with torch.no_grad():
        book = copies(engine, gg, source)
        for label, items in inputs(engine.tok).items():
            table = {str(i): {k: [] for k in MODES} for i in boundaries(cut)}
            for j in range(0, len(items), m.BATCH):
                v = measure(
                    engine,
                    items[j : j + m.BATCH],
                    book,
                    cut,
                    label == "Select" and j == 0,
                )
                for i, group in v.items():
                    for k, rows in group.items():
                        table[i][k].extend(rows)
                print("Verified boundary sweep", label, j + m.BATCH, flush=True)
            data[label] = table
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
    print("Verified both weight orders", flush=True)


if __name__ == "__main__":
    run()
