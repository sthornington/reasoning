"""Narrow the first measured reasoning checkpoint using either questions or generated context."""

import argparse
from contextlib import contextmanager

from cognition import DIRECT
from conditional_width import choose
from core_calibration import packed
from core_fit import assign, backbone_of, layers_of, ntext, recover, remember, restore
from distill_answers import store
from host_snapshot import fingerprint
from infer import path_for
from inquiry import ROOT, write
from matched_width import name as paired
from reasoning_guard import ORIGINALS
from rolling_tasks import KINDS, panel
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import DAMPING, read

BASE = ROOT / "trace-width"
PARENT = paired("core")
WIDTHS = (5120, 3072)
KINDS_OF_INPUT = ("question", "generated")
BLOCKS = {
    "early": tuple(range(9)),
    "middle": tuple(range(9, 18)),
    "late": tuple(range(18, 26)),
    "all": tuple(range(26)),
}
BASE_WIDTH = 8352
SEED = 470817
LIMIT = 96
ARMS = {f"{k}_{w}": (k, w) for w in WIDTHS for k in KINDS_OF_INPUT}


ORIGINAL_ARMS = dict(ARMS)
MIXED = {f"mixed_{width}": ("mixed", width) for width in WIDTHS}
ARMS.update(MIXED)
CONTRAST = {k + "_5120": (k, 5120) for k in ("contrast", "unrelated")}
ARMS.update(CONTRAST)


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown edit")
    return "traced_" + arm


def done(arm):
    return BASE / (name(arm) + ".json")


def questions(split):
    count = {"fit": 32, "check": 8}[split]
    rows = panel(SEED, "fit" if split == "fit" else "eval", dict.fromkeys(KINDS, 4))
    return [v for k in KINDS for v in [q for q in rows if q.domain == k][:count]]


def spec():
    meta = read(LAB / PARENT / "confirmed.json")
    if (
        meta["backbone"] != ORIGINALS["core"][1]
        or meta["model"] != read(LAB / PARENT / "export.json")["digest"]
    ):
        raise ValueError("Wrong early model")
    return {
        "source": meta["model"],
        "questions": {k: digest(questions(k)) for k in ("fit", "check")},
        "length": LIMIT,
        "seed": SEED,
        "damping": DAMPING,
        "prior_blocks": 32,
        "format": 1,
    }


def span(tokens):
    """End at the first end-of-reply or end-of-work marker. Do not retain the marker."""
    stop = next((i for i, x in enumerate(tokens) if x in (2, 35)), len(tokens))
    return tokens[:stop]


def generate(engine, split, *, items=None, limit=LIMIT):
    import torch

    tok = engine.tok
    if tok.eos_token_id != 2 or tok.encode(
        "[THINK][/THINK]", add_special_tokens=False
    ) != [34, 35]:
        raise ValueError("Unexpected tokenizer")
    system = DIRECT + "\n\n" + (path_for("student") / "SYSTEM_PROMPT.txt").read_text()
    rows = questions(split) if items is None else items
    for j in range(0, len(rows), 16):
        texts = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": q.prompt},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            + "[THINK]"
            for q in rows[j : j + 16]
        ]
        batch = tok(
            texts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        if not torch.all(batch.input_ids[:, -1] == 34):
            raise ValueError("Expected left padding")
        out = engine.model.generate(
            **batch,
            max_new_tokens=limit,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        qids = [
            x[m.bool()].tolist()
            for x, m in zip(batch.input_ids, batch.attention_mask, strict=True)
        ]
        extra = [span(v) for v in out[:, batch.input_ids.shape[1] :].tolist()]
        print(split, j + len(qids), "positions", sum(map(len, extra)), flush=True)
        yield qids, extra


def masks(lengths, counts, width):
    import torch

    pos = torch.arange(width, device=lengths.device)[None, :]
    n = lengths[:, None]
    k = counts[:, None]
    if not ((counts >= 0) & (counts <= lengths) & (lengths + counts <= width)).all():
        raise ValueError("Unmatched calibration lengths")
    return ((pos >= n - k) & (pos < n), (pos >= n) & (pos < n + k))


def encode(tok, query, extra):
    import torch

    rows = [q + t for q, t in zip(query, extra, strict=True)]
    width = max(map(len, rows))
    ids = torch.tensor(
        [s + [tok.pad_token_id] * (width - len(s)) for s in rows], device="cuda"
    )
    n = torch.tensor(list(map(len, query)), device="cuda")
    k = torch.tensor(list(map(len, extra)), device="cuda")
    return ids, n, k


def moments(engine, *, capture=None):
    """Use identical broad calibration and equal position counts on each side."""
    import torch

    layers = layers_of(engine)
    left = [torch.zeros((BASE_WIDTH, BASE_WIDTH), device="cuda") for _ in layers]
    right = [torch.zeros_like(v) for v in left]

    def collect(ids, regions):
        def monitor(i):
            def hook(module, args):
                for g, m in zip((left[i], right[i]), regions, strict=True):
                    if m is None:
                        continue
                    v = args[0][m].contiguous()
                    if len(v):
                        g.add_(torch.mm(v.T, v, out_dtype=torch.float32))

            return hook

        handles = [
            layer.mlp.down_proj.register_forward_pre_hook(monitor(i))
            for i, layer in enumerate(layers)
        ]
        try:
            backbone_of(engine)(input_ids=ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()

    prior = packed(engine.tok, "fit", 32)
    for x in prior.to("cuda").split(8):
        collect(x, (torch.ones_like(x, dtype=torch.bool), None))
    for x, y in zip(left, right, strict=True):
        y.copy_(x)
    total = 0
    for query, extra in generate(engine, "fit"):
        if capture is not None:
            capture.append((query, extra))
        ids, n, k = encode(engine.tok, query, extra)
        regions = masks(n, k, ids.shape[1])
        total += int(k.sum())
        collect(ids, regions)
    if total == 0:
        raise ValueError("No generated positions")
    return {"question": left, "generated": right}, total


def narrow(engine, grams, width):
    import torch

    result = []
    for j, (l, g) in enumerate(zip(layers_of(engine), grams, strict=True)):
        down = l.mlp.down_proj.weight
        keep = choose(down, g, width, DAMPING, "conditional", SEED + j)
        fitted = recover(down, g, keep, DAMPING)
        if not torch.isfinite(fitted).all():
            raise ValueError("Nonfinite correction")
        result.append(
            (
                l.mlp.gate_proj.weight.index_select(0, keep),
                l.mlp.up_proj.weight.index_select(0, keep),
                fitted,
            )
        )
    return result


@contextmanager
def patch(engine, weights, sites):
    """Substitute only the proposed MLP outputs on the current layer inputs."""
    import torch.nn.functional as F

    hooks = []
    try:
        for i in sites:

            def change(module, args, out, i=i):
                gate, up, down = weights[i]
                x = args[0]
                return F.linear(
                    module.act_fn(F.linear(x, gate)) * F.linear(x, up), down
                )

            hooks.append(layers_of(engine)[i].mlp.register_forward_hook(change))
        yield
    finally:
        for h in hooks:
            h.remove()


def probs(engine, tests):
    import torch

    output = []
    for ids, n, k in tests:
        h = backbone_of(engine)(input_ids=ids, use_cache=False).last_hidden_state
        idx = torch.arange(len(n), device=n.device)
        final = engine.model.lm_head(h[idx, n + k - 1])
        prompt = engine.model.lm_head(h[idx, n - 1])
        output.append(torch.stack((prompt, final), dim=1).float().softmax(-1))
    return torch.cat(output)


def dist(a, b):
    return (0.5 * (a - b).abs().sum(-1)).tolist()


def export(engine, arm, weights, tests, baseline, info, total):
    import torch

    origin = remember(engine)
    cfg = backbone_of(engine).config
    old = cfg.intermediate_size
    width = ARMS[arm][1]
    changes = {}
    for region, sites in BLOCKS.items():
        with patch(engine, weights, sites):
            swap = probs(engine, tests)
            changes[region] = dist(swap, baseline)
    if not torch.equal(probs(engine, tests), baseline):
        raise ValueError("Activation rollback failed")
    folder = LAB / name(arm)
    tmp = folder.with_suffix(".partial")
    tmp.mkdir(exist_ok=True)
    try:
        for m, w in zip(layers_of(engine), weights, strict=True):
            assign(m, w)
        cfg.intermediate_size = engine.model.config.intermediate_size = width
        expected = ORIGINALS["core"][0] - 3 * len(weights) * 3072 * (BASE_WIDTH - width)
        if ntext(engine) != expected:
            raise ValueError("Incorrect parameter count")
        observed = probs(engine, tests)
        if not torch.equal(swap, observed):
            raise ValueError("Full activation swap did not match the actual edit")
        # Store validation summaries and a digest, never the generated text or activations.
        meta = {
            "spec": info,
            "arm": arm,
            "positions": total,
            "effects": changes,
            "parameters": expected,
            "probe": digest(observed.argmax(-1).tolist()),
        }
        if not folder.exists():
            store(engine, tmp)
            write(tmp / "trace.json", meta)
            write(
                tmp / "width.json",
                {"width": width, "parent": info["source"], "parameters": expected},
            )
            tmp.rename(folder)
        elif (
            read(folder / "trace.json") != meta
            or fingerprint(engine.model) != read(folder / "export.json")["digest"]
        ):
            raise ValueError("Conflict with saved edit")
    finally:
        restore(engine, origin)
        cfg.intermediate_size = engine.model.config.intermediate_size = old
    if (
        not torch.equal(baseline, probs(engine, tests))
        or fingerprint(engine.model) != info["source"]
    ):
        raise ValueError("Source rollback failed")
    return meta


def pool(q, g):
    if q.shape != g.shape or q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError("Mismatched moment matrices")
    return (q + g) * 0.5


def verify_replay(engine, grams, total, tests, baseline):
    import torch

    for kind in KINDS_OF_INPUT:
        arm = kind + "_3072"
        meta = validate(arm)
        if meta["positions"] != total:
            raise ValueError("Different trace length")
        # Verify the regenerated calibration by reproducing every 3,072-wide weight.
        child, _ = load_checked(name(arm))
        fitted = narrow(engine, grams[kind], 3072)
        if any(
            not torch.equal(x, y)
            for old, new in zip(remember(child), fitted, strict=True)
            for x, y in zip(old, new, strict=True)
        ):
            raise ValueError("Calibration replay changed the actual edit")
        if dist(probs(child, tests), baseline) != meta["effects"]["all"]:
            raise ValueError("Changed validation states")
        del child, fitted
        print("Reproduced", arm, flush=True)


def build(mixed=False):
    import torch

    engine, fp = load_checked(PARENT)
    info = spec()
    if fp != info["source"] or len(layers_of(engine)) != 26:
        raise ValueError("Wrong parent")
    with torch.inference_mode():
        grams, total = moments(engine)
        tests = [encode(engine.tok, x, y) for x, y in generate(engine, "check")]
        if any((k == 0).any() for _, _, k in tests):
            raise ValueError("Empty test prefix")
        baseline = probs(engine, tests)
        selection = MIXED if mixed else ORIGINAL_ARMS
        if mixed:
            verify_replay(engine, grams, total, tests, baseline)
            grams = {
                "mixed": [
                    pool(a, b)
                    for a, b in zip(grams["question"], grams["generated"], strict=True)
                ]
            }
        for arm, (kind, width) in selection.items():
            if done(arm).exists():
                validate(arm)
                continue
            print("Fitting", arm, flush=True)
            weights = narrow(engine, grams[kind], width)
            result = export(engine, arm, weights, tests, baseline, info, total)
            del weights
            reloaded, model = load_checked(name(arm))
            if (
                digest(probs(reloaded, tests).argmax(-1).tolist()) != result["probe"]
                or not torch.equal(baseline, probs(engine, tests))
                or result["effects"]["all"] != dist(probs(reloaded, tests), baseline)
            ):
                raise RuntimeError("Saved edit changed the intervention")
            del reloaded
            write(done(arm), {"model": model, "experiment": digest(result)})
            validate(arm)
    write(
        BASE / ("mixed.json" if mixed else "complete.json"),
        {a: read(done(a)) for a in selection},
    )


def validate(arm):
    if arm in CONTRAST:
        from contrast_width import spec as source_spec
    else:
        source_spec = spec
    saved = read(LAB / name(arm) / "trace.json")
    manifest = read(LAB / name(arm) / "export.json")
    if (
        read(done(arm)) != {"model": manifest["digest"], "experiment": digest(saved)}
        or saved["spec"] != source_spec()
        or saved["arm"] != arm
        or saved["positions"] <= 0
        or saved["parameters"] != manifest["parameters"]
        or set(saved["effects"]) != set(BLOCKS)
    ):
        raise ValueError("Mismatched calibration")
    for values in saved["effects"].values():
        if len(values) != len(questions("check")) or not all(
            len(pair) == 2 and all(0 <= v <= 1.0001 for v in pair) for pair in values
        ):
            raise ValueError("Invalid distributions")
    return saved


def job():
    from campaign import Work

    return Work(
        "trace-width",
        BASE / "complete.json",
        ("./torch-run", "trace_width.py"),
        (LAB / PARENT / "confirmed.json",),
    )


def followup():
    from campaign import Work

    return Work(
        "trace-width-mixed",
        BASE / "mixed.json",
        ("./torch-run", "trace_width.py", "--mixed"),
        (BASE / "complete.json",),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true")
    build(parser.parse_args().mixed)
