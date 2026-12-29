"""Separate shifts of the old decision, its competitor and its weakest position."""

import math

import rule_group_slope as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b, f, q, h, m, mix = s.b, s.f, s.q, s.h, s.m, s.mix
ROOT = s.ROOT / "trace"
DONE = ROOT / "trace.json"
PATH = s.ARMS[0]
PROBES = ("product", "missing", "supplied", "found")
DIRECTIONS = ("drop", "restore")


def job():
    from campaign import Work

    return Work(
        "rule-margin-trace", DONE, ("./torch-run", "rule_margin_trace.py"), (s.DONE,)
    )


def config():
    return {
        "version": 1,
        "slope": read(s.DONE)["digest"],
        "inputs": mix.old.r.PIN,
        "batch": m.BATCH,
        "arm": PATH,
        "directions": list(DIRECTIONS),
        "physical": list(PROBES),
    }


def frame(logits, batch, reference=None):
    """Measure a changed answer on the original target, position, and full response."""
    import torch

    row, col, label = batch[1]
    n = len(batch[0])
    ix = torch.arange(len(label), device=label.device)
    if logits.shape[0] != len(label) or not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    right = logits[ix, label]
    rivals = logits.clone()
    rivals[ix, label] = -torch.inf
    alt, rival = rivals.max(1)
    gaps = right - alt
    del rivals
    if reference is None:
        worst = right.new_full((n,), torch.inf).scatter_reduce_(0, row, gaps, "amin")
        first = row.new_full((n,), len(row)).scatter_reduce_(
            0, row, torch.where(gaps == worst[row], ix, len(row)), "amin"
        )
        if (first >= len(row)).any():
            raise ValueError("Missing answer")
        reference = (first, rival[first])
        loss, columns = s.bottleneck(logits, batch)
        if not torch.equal(columns, col[first]) or not torch.equal(
            loss, gaps[first].sum()
        ):
            raise ValueError("Original derivative used a different target")
    first, old_rival = reference
    if (
        not torch.equal(row[first], torch.arange(n, device=row.device))
        or (old_rival == label[first]).any()
    ):
        raise ValueError("Unmatched reference")
    fixed = right[first] - logits[first, old_rival]
    position = gaps[first]
    rows = mix.margins(logits, batch)
    result = [
        [x, y, v, ok]
        for x, y, (v, ok) in zip(fixed.tolist(), position.tolist(), rows, strict=True)
    ]
    return reference, result


def margins(rows):
    """Validate the order implied by relaxing each constraint."""
    result = {}
    for key, items in rows.items():
        for x, y, z, ok in items:
            if not (
                all(map(math.isfinite, (x, y, z)))
                and x >= y >= z
                and type(ok) is bool
                and (z == 0 or ok == (z > 0))
            ):
                raise ValueError("Invalid margin hierarchy")
        result[key] = [[z, ok] for _, _, z, ok in items]
    mix.validate(result)
    return result


def measure(engine, split, refs=None):
    saved = {}
    out = {k: [] for k in mix.SIZES}
    for k, j, batch in mix.batches(engine, split):
        target = None if refs is None else refs[k, j]
        saved[k, j], rows = frame(q.forward(engine, batch), batch, target)
        out[k].extend(rows)
    margins(out)
    return saved, out


def one(engine, cache, refs, base, other, cuts, alt, site):
    body = q.core.backbone_of(engine)
    result = {k: [] for k in mix.SIZES}
    samples = {}
    with b.change(engine, base, cuts):
        hook = mix.patch(other[site][alt[site]])
        with body.layers[site].mlp.register_forward_hook(hook):
            for key, j, batch, pos, saved in cache:
                hidden = h.replay.suffix(body, saved, pos, site)
                _, rows = frame(
                    engine.model.lm_head(hidden).float(), batch, refs[key, j]
                )
                result[key].extend(rows)
                if key in PROBES and j == 0:
                    samples[key] = (batch, rows)
    if set(samples) != set(PROBES):
        raise ValueError("Missing independent physical check")
    with b.change(engine, mix.flip(base, other, [site]), mix.flip(cuts, alt, [site])):
        for key, (batch, expected) in samples.items():
            if frame(q.forward(engine, batch), batch, refs[key, 0])[1] != expected:
                raise ValueError("Patched activation differs from the physical layer")
    margins(result)
    return result


def verify_survey(survey, split, parent, original):
    base = parent[split]["base"]
    mix.validate(base)
    probes = parent[split]["probes"]
    if set(survey["deployed"]) != set(s.ARMS):
        raise ValueError("Missing endpoint")
    for name, observations in survey["deployed"].items():
        if margins(observations) != parent["files"][name]["tests"][split]:
            raise ValueError("Changed full intervention")
    for direction in DIRECTIONS:
        table = survey[direction]
        if set(table) != set(map(str, range(h.DEPTH))):
            raise ValueError("Missing layer")
        for key, rows in table.items():
            actual = margins(rows)
            if direction == "drop" and key in probes and actual != probes[key]["path"]:
                raise ValueError("Previously checked layer changed")
    if split == "selection" and survey["signals"] != parent[split]["signals"]:
        raise ValueError("Changed original predictions")
    expected = sum(mix.SIZES.values())
    for i, signals in enumerate(survey["signals"]):
        width = b.cut.COUNT - len(original[i])
        if len(signals) != expected or any(
            len(pair) != 2
            or any(
                len(row) != width or not all(map(math.isfinite, row)) for row in pair
            )
            for pair in signals
        ):
            raise ValueError("Invalid signal matrix")
    if len(survey["signals"]) != h.DEPTH:
        raise ValueError("Wrong depth")


def survey(engine, split, panels, parent, original, old, cuts, books, reduced, cfg):
    file = ROOT / (split + ".json")
    examples = panels[split]
    prior = parent[split]["base"]
    with b.change(engine, old, cuts):
        refs, rows = measure(engine, examples)
    if margins(rows) != prior or any(
        x != y or y != z for group in rows.values() for x, y, z, _ in group
    ):
        raise ValueError("Starting decisions changed")
    if file.exists():
        record = read(file)
        if record["config"] != cfg or digest(record["data"]) != record["digest"]:
            raise ValueError("Stale trace")
        data = record["data"]
        verify_survey(data, split, parent, original)
        return data
    if split == "selection":
        signals = parent[split]["signals"]
    else:
        checked, signals = s.sample(engine, examples, old, cuts)
        if checked != prior:
            raise ValueError("Check differentiation mismatch")
    data = {"signals": signals, "deployed": {}}
    for name, book in books.items():
        with b.change(engine, book, reduced):
            _, rows = measure(engine, examples, refs)
        if margins(rows) != parent["files"][name]["tests"][split]:
            raise ValueError("New endpoint does not replay")
        data["deployed"][name] = rows
    for direction in DIRECTIONS:
        if direction == "drop":
            base, other, counts, alt = old, books[PATH], cuts, reduced
            expected = prior
        else:
            base, other, counts, alt = books[PATH], old, reduced, cuts
            expected = parent["files"][PATH]["tests"][split]
        cache, observed = s.gate.cache_inputs(engine, examples, base, counts)
        if observed != expected:
            raise ValueError("Changed cache")
        data[direction] = {}
        for i in reversed(range(h.DEPTH)):
            data[direction][str(i)] = one(
                engine, cache, refs, base, other, counts, alt, i
            )
            print("Verified intervention", split, direction, i, flush=True)
        del cache
        with b.change(engine, base, counts):
            if mix.measure(engine, examples) != expected:
                raise ValueError("Original endpoint did not return")
    verify_survey(data, split, parent, original)
    tmp = file.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    tmp.replace(file)
    return data


def records(file=None):
    record = read(file or DONE)
    if (
        record["config"] != config()
        or record["digest"] != digest(record["data"])
        or set(record["data"]) != set(m.STAGES)
    ):
        raise ValueError("Changed causal trace")
    parent = s.records()
    original = read(s.SOURCE.DONE)["data"]["original"]
    for split in m.STAGES:
        verify_survey(record["data"][split], split, parent, original)
    return record["data"]


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    parent = s.checked()
    source = read(s.SOURCE.DONE)["data"]
    original = source["original"]
    cuts = [len(v) for v in original]
    reduced = [n + s.DROP for n in cuts]
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    params = dict(
        zip(b.anchor.SITES, m.narrow.rank.original(gg, "cuda", "during"), strict=True)
    )
    with torch.no_grad():
        full = [{0: (w, params.get(i))} for i, w in enumerate(q.core.remember(engine))]
        old = f.book_for(full, cuts, original)
        books = {
            name: f.book_for(full, reduced, v["mask"])
            for name, v in parent["files"].items()
        }
        panels = mix.prepare(engine)
        data = {
            k: survey(
                engine, k, panels, parent, original, old, cuts, books, reduced, cfg
            )
            for k in m.STAGES
        }
        with b.change(engine, full, [0] * h.DEPTH):
            if mix.measure(engine, panels["check"]) != source["wide"]:
                raise ValueError("Wider student did not return")
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed model after trace")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    records(tmp)
    tmp.replace(DONE)
    print("Verified both directions and rollback", flush=True)


if __name__ == "__main__":
    run()
