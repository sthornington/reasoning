"""Select surviving FFN channels by preserving matched changes during generation."""

import math

import prefix_effect as p
import trace_width as w
from core_fit import backbone_of, layers_of, remember
from host_snapshot import fingerprint
from inquiry import write
from rolling_tasks import KINDS, panel
from route_transfer import load_checked
from skills_probe import digest
from width_study import read

MARKER = w.BASE / "contrast.json"
REFERENCE = "mixed_5120"
STUDIES = (REFERENCE, *w.CONTRAST)
SEEDS = (4219901, 4219902)
RATIO = 0.25


def validate_pairs(rows):
    if not rows or len(rows) % 4:
        raise ValueError("Incomplete training groups")
    for start in range(0, len(rows), 4):
        block = rows[start : start + 4]
        if (
            len({q.domain for q in block}) != 1
            or block[0].uid[:-1] == block[2].uid[:-1]
        ):
            raise ValueError("Controls must cross distinct pairs of the same skill")
        if any(
            a.uid[:-1] != b.uid[:-1] or a.answer == b.answer
            for a, b in zip(block[::2], block[1::2], strict=True)
        ):
            raise ValueError("Missing changed premise")


def cases(seed):
    if seed not in SEEDS:
        raise ValueError("Unknown replication")
    rows = panel(seed, "eval", dict.fromkeys(KINDS, 4))
    result = [q for k in KINDS for q in [r for r in rows if r.domain == k][:8]]
    validate_pairs(result)
    return result


def spec():
    fit = w.questions("fit")
    validate_pairs(fit)
    sections = [fit, w.questions("check"), *(cases(s) for s in SEEDS)]
    if len({q.prompt for rows in sections for q in rows}) != sum(map(len, sections)):
        raise ValueError("Reused training or verification case")
    return {
        **w.spec(),
        "control": read(w.done(REFERENCE)),
        "seeds": list(SEEDS),
        "replications": [digest(x) for x in sections[2:]],
        "offsets": p.OFFSETS,
        "ratio": RATIO,
        "matched_version": 1,
    }


def coordinates(queries, prefixes, pad, device):
    """Four distinct questions on each of their four prefixes, same offsets."""
    import torch

    if len(queries) != 4 or len(prefixes) != 4 or len(set(map(tuple, queries))) != 4:
        raise ValueError("Need two full question pairs")
    ids, ends = [], []
    for text in prefixes:
        if len(text) > p.LIMIT or any(token in (2, 35) for token in text):
            raise ValueError("Invalid work")
        for q in queries:
            ids.append(q + text)
            ends.append([len(q) - 1 + min(j, len(text)) for j in p.OFFSETS])
    width = max(map(len, ids))
    return (
        torch.tensor([x + [pad] * (width - len(x)) for x in ids], device=device),
        torch.tensor(ends, device=device),
    )


def differences(values, ends):
    """Use the identical states under two matchings. Drop repeated end positions."""
    import torch

    if len(values) != 16 or ends.shape != (16, len(p.OFFSETS)):
        raise ValueError("Wrong intervention grid")
    xs = values[torch.arange(16, device=values.device)[:, None], ends]
    xs = xs.reshape(4, 4, ends.shape[1], -1).float()
    valid = torch.ones_like(ends[::4], dtype=torch.bool)
    valid[:, 1:] = ends[::4, 1:] > ends[::4, :-1]
    x = xs.transpose(1, 2)[valid]
    # The matched pairs change the premise. The other pairing crosses both
    # problems while comparing the first versions and then the revised versions.
    return (
        (x[:, ::2] - x[:, 1::2]).flatten(0, 1),
        (x[:, :2] - x[:, 2:]).flatten(0, 1),
    )


def moments(engine, work, baseline):
    import torch

    buckets = [[torch.zeros_like(x) for x in baseline] for _ in w.CONTRAST]
    seen = [0] * len(baseline)

    def collect(i):
        def hook(layer, args):
            edits = differences(args[0], ends)
            for pool, x in zip(buckets, edits, strict=True):
                pool[i].addmm_(x.T, x)
            seen[i] += len(edits[0])

        return hook

    handles = []
    try:
        for i, layer in enumerate(layers_of(engine)):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(collect(i)))
        for queries, prefixes in work:
            if len(queries) != len(prefixes) or len(queries) % 4:
                raise ValueError("Partial generated work")
            for start in range(0, len(queries), 4):
                ids, ends = coordinates(
                    queries[start : start + 4],
                    prefixes[start : start + 4],
                    engine.tok.pad_token_id,
                    "cuda",
                )
                backbone_of(engine)(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if len(set(seen)) != 1 or not seen[0]:
        raise ValueError("Not all layers saw the same samples")
    return dict(zip(w.CONTRAST, buckets, strict=True)), seen[0]


def combine(base, delta):
    if base.ndim != 2 or base.size(0) != base.size(1) or base.shape != delta.shape:
        raise ValueError("Different activation dimensions")
    a, b = float(base.trace()), float(delta.trace())
    if not (0 < a < math.inf and 0 < b < math.inf):
        raise ValueError("Degenerate activation map")
    return base.add(delta, alpha=RATIO * a / b)


def fit(engine):
    import torch

    work = []
    grams, total = w.moments(engine, capture=work)
    if (
        total != w.validate(REFERENCE)["positions"]
        or sum(len(x) for x, _ in work) != 128
    ):
        raise ValueError("Parent no longer emits the same amount of work")
    base = [
        w.pool(a, b) for a, b in zip(*[grams[k] for k in w.KINDS_OF_INPUT], strict=True)
    ]
    del grams
    # Reconstruct the existing comparison at tensor precision before selecting
    # any new survivors. This catches a drift in the calibration/model/runtime.
    expected = w.narrow(engine, base, 5120)
    original, fp = load_checked(w.name(REFERENCE))
    if fp != read(w.done(REFERENCE))["model"] or any(
        not torch.equal(x, y)
        for a, b in zip(remember(original), expected, strict=True)
        for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("Mixed calibration did not reproduce the control")
    del original, expected
    print("Reproduced unmodified 5120 calibration", flush=True)
    edits, count = moments(engine, work, base)
    return base, edits, count, total


def validation_batches(engine):
    # New generated material stays in memory only. The same prefix is fed to
    # every saved model for both questions of a matched pair.
    for seed in SEEDS:
        for questions, work in w.generate(engine, "transfer", items=cases(seed)):
            for j in range(0, len(work), 2 * p.BATCH):
                yield p.encode(
                    questions[j : j + 2 * p.BATCH],
                    work[j : j + 2 * p.BATCH],
                    engine.tok.pad_token_id,
                    "cuda",
                )


def compare(parent, model, batches):
    import torch

    results = []
    weights = remember(model)
    for batch in batches:
        before = p.logits(parent, batch)
        reference = before.softmax(-1)
        with w.patch(parent, weights, w.BLOCKS["all"]):
            proposed = p.logits(parent, batch)
        actual = p.logits(model, batch)
        if not torch.equal(proposed, actual) or not torch.equal(
            before, p.logits(parent, batch)
        ):
            raise ValueError("Restored or reloaded computation differs")
        results.extend(
            p.scores(actual.softmax(-1), reference, p.focus(reference, batch[1]))
        )
    return results


def checked(data):
    metrics = data["results"]
    if (
        data["spec"] != spec()
        or data["digest"] != digest(metrics)
        or set(metrics) != set(STUDIES)
        or data["models"] != {k: read(w.done(k)) for k in STUDIES}
        or not 256 <= data["comparisons"] <= 256 * len(p.OFFSETS)
    ):
        raise ValueError("Changed matched compression run")
    for k, rows in metrics.items():
        if (
            w.validate(k)["parameters"] != 2447539200
            or len(rows) != 32
            or any(len(x) != 4 or not all(0 <= y <= 1.001 for y in x) for x in rows)
            or any(a[3] != b[3] for a, b in zip(rows, metrics[REFERENCE], strict=True))
        ):
            raise ValueError("Unmatched activation probes")
    return data


def build():
    import torch

    info = spec()
    engine, fp = load_checked(w.PARENT)
    if fp != info["source"] or len(layers_of(engine)) != 26:
        raise ValueError("Wrong compression source")
    with torch.inference_mode():
        base, edits, count, total = fit(engine)
        print("Contrasts per layer", count, flush=True)
        tests = [w.encode(engine.tok, x, y) for x, y in w.generate(engine, "check")]
        baseline = w.probs(engine, tests)
        for arm, (_, width) in w.CONTRAST.items():
            delta = edits.pop(arm)
            if w.done(arm).exists():
                w.validate(arm)
                del delta
                continue
            weights = w.narrow(engine, map(combine, base, delta), width)
            del delta
            result = w.export(engine, arm, weights, tests, baseline, info, total)
            del weights
            child, model = load_checked(w.name(arm))
            outputs = w.probs(child, tests)
            if (
                digest(outputs.argmax(-1).tolist()) != result["probe"]
                or result["effects"]["all"] != w.dist(outputs, baseline)
                or not torch.equal(w.probs(engine, tests), baseline)
            ):
                raise ValueError("Reload does not reproduce the physical compression")
            del child, outputs
            write_result = {"model": model, "experiment": digest(result)}
            write(w.done(arm), write_result)
            w.validate(arm)
            print("Verified", arm, flush=True)
        del base, edits
        batches = list(validation_batches(engine))
        metrics = {}
        for arm in STUDIES:
            child, model = load_checked(w.name(arm))
            if model != read(w.done(arm))["model"]:
                raise ValueError("Reopened model changed")
            metrics[arm] = compare(engine, child, batches)
            del child
            print("Matched response", arm, len(metrics[arm]), flush=True)
        if fingerprint(engine.model) != fp:
            raise ValueError("Changed parent after calibration")
    record = {
        "spec": info,
        "models": {k: read(w.done(k)) for k in STUDIES},
        "comparisons": count,
        "results": metrics,
        "digest": digest(metrics),
    }
    write(MARKER, checked(record))


def job():
    from campaign import Work

    return Work(
        "trace-width-contrast",
        MARKER,
        ("./torch-run", "contrast_width.py"),
        (w.followup().marker, w.done(REFERENCE)),
    )


if __name__ == "__main__":
    if MARKER.is_file():
        checked(read(MARKER))
    else:
        build()
