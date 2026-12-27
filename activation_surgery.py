"""Map individual attention heads. Freeze selection, replicate exact patches and measure reversible column edits."""

import json
import random
import statistics
from contextlib import contextmanager

from activation_map import OUT, TARGET, baselines, compare, families, modules, stats
from host_snapshot import fingerprint
from inquiry import cases, parse, rollout, write
from local_archive import SYSTEM
from skills_probe import digest, load_engine
from training_sets import sets


def select(scores, norms):
    chosen = max(range(len(scores)), key=scores.__getitem__)
    quiet = min(
        [h for h in range(len(scores)) if h != chosen], key=lambda h: abs(scores[h])
    )
    nearest = sorted(
        [h for h in range(len(scores)) if h not in (chosen, quiet)],
        key=lambda h: abs(norms[h] - norms[chosen]),
    )
    control = random.Random(48591).choice(nearest[:4])
    return {"peak": chosen, "quiet": quiet, "matched": control}


def span(head, width):
    return slice(head * width, (head + 1) * width)


@contextmanager
def scale(module, columns, gain):
    import torch

    saved = module.weight[:, columns].detach().clone()
    try:
        with torch.no_grad():
            module.weight[:, columns].copy_((saved.float() * gain).to(saved.dtype))
        yield
    finally:
        with torch.no_grad():
            module.weight[:, columns].copy_(saved)
            assert torch.equal(module.weight[:, columns], saved)


def full_answers(engine, wording):
    samples = [r for group in families("holdout", wording) for r in group[:2]]
    answers = []
    for i in range(0, len(samples), 32):
        rows = samples[i : i + 32]
        reply = engine.generate([(r["system"], r["user"]) for r in rows], 16)
        for row, (text, _, done) in zip(rows, reply, strict=True):
            kind, value = parse(text, done)
            answers.append(kind == "answer" and value == row["gold"])
    return [a and b for a, b in zip(answers[::2], answers[1::2], strict=True)]


def checks(engine):
    sample = random.Random(21535).sample(sets()["dev"], 96)
    correct = []
    for i in range(0, len(sample), 32):
        group = sample[i : i + 32]
        reply = engine.generate([(SYSTEM, r.prompt) for r in group], 12)
        correct.extend(
            done and text.strip().casefold() == r.answer.casefold()
            for r, (text, _, done) in zip(group, reply, strict=True)
        )
    decisions = rollout(engine, cases("dev", n=8))
    return {"earlier": correct, "search": [r["grounded"] for r in decisions]}


def surgery(engine, module, selection, width, identity):
    # No gain on this diagnostic is a release decision.
    tests = [
        ("unchanged", None, 1.0),
        ("peak_zero", "peak", 0.0),
        ("quiet_zero", "quiet", 0.0),
        ("matched_zero", "matched", 0.0),
        ("peak_up", "peak", 1.25),
        ("matched_up", "matched", 1.25),
    ]
    path = OUT / "edits"
    protocol = digest([identity, selection, tests, families("holdout", "novel")])
    for name, key, gain in tests:
        file = path / (name + ".json")
        if file.exists():
            assert json.loads(file.read_text())["digest"] == protocol
            continue
        cols = span(selection[key or "peak"], width)
        with scale(module, cols, gain):
            results = {
                wording: full_answers(engine, wording)
                for wording in ("familiar", "variant", "novel")
            }
            results.update(checks(engine))
        assert fingerprint(engine.model) == identity
        write(file, {"digest": protocol, "scores": results})
        print(name, {k: sum(v) for k, v in results.items()}, flush=True)


def run(engine):
    scan = json.loads((OUT / "map.json").read_text())
    assert fingerprint(engine.model) == scan["model"]
    key = next(k for k in scan["selection"] if k.endswith(".attn"))
    module = dict(modules(engine))[key]
    width = engine.model.config.head_dim
    n = engine.model.config.num_attention_heads
    assert width * n == module.in_features
    path = OUT / "heads.json"
    if not path.exists():
        batches, base = baselines(engine, "map")
        assert base == scan["baseline"]
        data = []
        for h in range(n):
            values = compare(engine, batches, module, channels=span(h, width))
            print(key, h, round(statistics.fmean(values["contrast"]), 5), flush=True)
            data.append(values)
        scores = [statistics.fmean(r["contrast"]) for r in data]
        norms = [
            module.weight[:, span(h, width)].float().norm().item() for h in range(n)
        ]
        selection = select(scores, norms)
        write(
            path,
            {
                "key": key,
                "model": scan["model"],
                "selection": selection,
                "norms": norms,
                "width": width,
                "rows": data,
            },
        )
    locked = json.loads(path.read_text())
    assert locked["key"] == key and locked["model"] == scan["model"]
    picked = locked["selection"]
    print("Locked heads", picked, flush=True)
    for wording in ("familiar", "variant"):
        path = OUT / ("heads-" + wording + ".json")
        if path.exists():
            continue
        batches, base = baselines(engine, "replicate", wording)
        assert base == json.loads((OUT / (wording + ".json")).read_text())["baseline"]
        data = {}
        for name, h in picked.items():
            data[name] = compare(engine, batches, module, channels=span(h, width))
            print(key, name, wording, stats(data[name]), flush=True)
        write(path, {"selection": picked, "rows": data})
    surgery(engine, module, picked, width, scan["model"])
    if not (OUT / "basis.json").exists():
        from basis_trial import run as test_basis

        test_basis(engine)


if __name__ == "__main__":
    import torch
    from transformers.utils import logging

    logging.set_verbosity_error()
    with torch.inference_mode():
        run(load_engine(TARGET))
