"""Measure the effect of spare projection columns on a matched change of premise."""

import math
from contextlib import contextmanager

import bit_map as m
import bit_tensors as t
import ffn_residual as r
import prefix_effect as p
from binding_portable import checksum
from core_fit import assign, layers_of, remember, restore
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from rolling_tasks import KINDS, panel
from route_transfer import load_checked
from skills_probe import digest

MARKER = r.ROOT / "probe.json"
SEEDS = (1289031, 1289032)
NPAIR = 16


def cases(seed):
    if seed not in SEEDS:
        raise ValueError("Invalid split")
    data = panel(seed, "eval", dict.fromkeys(KINDS, 4))
    rows = [q for k in KINDS for q in [v for v in data if v.domain == k][:8]]
    if len(rows) != NPAIR * 2 or any(
        a.uid[:-1] != b.uid[:-1] or a.answer == b.answer
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ):
        raise ValueError("Incomplete counterfactuals")
    return rows


def spec():
    questions = [q for seed in SEEDS for q in cases(seed)]
    if len({q.prompt for q in questions}) != len(questions):
        raise ValueError("Repeated input")
    return {
        "inputs": digest(questions),
        "files": {k: r.verified(k)["sha256"] for k in r.ARMS},
        "source": r.spec()["base"],
        "offsets": p.OFFSETS,
        "focus": p.COUNT,
        "batch": p.BATCH,
        "version": 1,
    }


def batches(engine):
    for seed in SEEDS:
        for prompts, work in p.w.generate(
            engine, "correction", items=cases(seed), limit=p.LIMIT
        ):
            for i in range(0, len(prompts), p.BATCH * 2):
                q = prompts[i : i + p.BATCH * 2]
                partial = work[i : i + p.BATCH * 2]
                yield (
                    p.encode(q, partial, engine.tok.pad_token_id, "cuda"),
                    [len(v) for v in partial],
                )


def load_book(g, path, identity):
    if checksum(path) != identity:
        raise ValueError("File changed")
    return r.o.table(g.GGUFReader(str(path)))


def expanded(gguf, arm, source, old):
    """Rebuild with the deployed row order. Only the final 96 down columns can differ."""
    import numpy as np
    import torch

    meta = r.verified(arm)
    book = load_book(gguf, r.path(arm), meta["sha256"])
    replacements = []
    for keys, info, prior in zip(
        map(r.o.names, range(r.N)), meta["layers"], old, strict=True
    ):
        rows = info["selection"]
        layer = []
        for key, x in zip(keys[:2], prior[:2], strict=True):
            original = source[key].data.reshape(r.WIDTH, -1)
            moved = book[key].data.reshape(r.PAD, -1)
            if not np.array_equal(moved[: r.WIDTH], original) or not np.array_equal(
                moved[r.WIDTH :], original[rows]
            ):
                raise ValueError("Unexpected copied rows")
            layer.append(torch.cat((x, x[rows]), dim=0))
        down = t.decode(book[keys[-1]], "cuda")
        if down.shape != (r.HIDDEN, r.PAD):
            raise ValueError("Wrong expansion")
        replacements.append((*layer, down))
    return replacements


@contextmanager
def install(engine, matrices):
    before = remember(engine)
    try:
        for layer, values in zip(layers_of(engine), matrices, strict=True):
            assign(layer, values)
        yield
    finally:
        restore(engine, before)


def probe(engine, book, g):
    import torch

    original = remember(engine)
    data = list(batches(engine))
    refs = [p.logits(engine, batch).softmax(-1) for batch, _ in data]
    masks = [p.focus(ref, batch[1]) for (batch, _), ref in zip(data, refs, strict=True)]
    empty = expanded(g, "pad", book, original)
    baseline = [d for _, _, d in empty]
    if any(torch.count_nonzero(d[:, r.WIDTH :]).item() for d in baseline):
        raise ValueError("Empty cells are active")
    results = {}
    for k in r.ARMS:
        weights = empty if k == "pad" else expanded(g, k, book, original)
        donor = [v[2] for v in weights]
        if any(
            not torch.equal(a[:, : r.WIDTH], b[:, : r.WIDTH])
            for a, b in zip(donor, baseline, strict=True)
        ):
            raise ValueError("Other down columns changed")
        # A random policy duplicates other rows. Null these columns first and check
        # that the resulting computation still gives the very same baseline logits.
        muted = [(a, b, d) for (a, b, _), d in zip(weights, baseline, strict=True)]
        results[k] = []
        with install(engine, muted):
            for (batch, _), ref, mask in zip(data, refs, masks, strict=True):
                before = p.logits(engine, batch)
                if k == "random":
                    with install(engine, empty):
                        if not torch.equal(p.logits(engine, batch), before):
                            raise ValueError("Different untreated state")
                if k == "pad":
                    actual = before
                else:
                    with m.replace(engine, donor, range(r.N)):
                        hook = p.logits(engine, batch)
                    with m.replace(engine, donor, range(r.N), actual=True):
                        actual = p.logits(engine, batch)
                    if not torch.equal(actual, hook) or not torch.equal(
                        before, p.logits(engine, batch)
                    ):
                        raise ValueError(
                            "Physical projection and hook disagree or failed rollback"
                        )
                results[k].extend(p.scores(actual.softmax(-1), ref, mask))
        print("Verified", k, len(results[k]), flush=True)
    if not all(
        torch.equal(p.logits(engine, b).softmax(-1), ref)
        for (b, _), ref in zip(data, refs, strict=True)
    ):
        raise ValueError("Changed original predictions")
    return {"results": results, "lengths": [v for _, lens in data for v in lens]}


def verified(record):
    scores = record["results"]
    count = NPAIR * len(SEEDS)
    if (
        record["spec"] != spec()
        or set(scores) != set(r.ARMS)
        or len(record["lengths"]) != 2 * count
        or any(type(n) != int or not 0 <= n <= p.LIMIT for n in record["lengths"])
        or digest((scores, record["lengths"])) != record["digest"]
    ):
        raise ValueError("Invalid probe")
    for result in scores.values():
        if (
            len(result) != count
            or any(
                len(a) != 4
                or any(not math.isfinite(v) or not 0 <= v <= 1.0001 for v in a)
                for a in result
            )
            or any(a[3] != b[3] for a, b in zip(result, scores["pad"], strict=True))
        ):
            raise ValueError("Unmatched reference")
    return scores


def run():
    import torch

    cfg = spec()
    g = t.library()
    src = load_book(g, r.PARENT, cfg["source"])
    engine, identity = load_checked(r.SOURCE)
    if identity != r.spec()["source"]:
        raise ValueError("Native parent mismatch")
    original = host_snapshot(engine.model)
    with torch.inference_mode():
        try:
            params = dict(engine.model.named_parameters())
            if set(params) != set(t.native_names().values()):
                raise ValueError("Incompatible architecture")
            for key, name in t.native_names().items():
                params[name].copy_(t.decode(src[key], "cuda").reshape_as(params[name]))
            base = fingerprint(engine.model)
            result = probe(engine, src, g)
            if base == identity or fingerprint(engine.model) != base:
                raise ValueError("Q4 rollback failed")
        finally:
            for name, param in engine.model.named_parameters():
                param.copy_(original[name])
        if fingerprint(engine.model) != identity:
            raise ValueError("Native rollback failed")
    record = {
        "spec": cfg,
        **result,
        "digest": digest((result["results"], result["lengths"])),
    }
    verified(record)
    write(MARKER, record)


def job():
    from campaign import Work

    return Work("repair-probe", MARKER, ("./torch-run", "residual_probe.py"), (r.DONE,))


if __name__ == "__main__":
    run()
