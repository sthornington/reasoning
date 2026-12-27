"""Localize routing updates in activation space, then transfer them in a single pass."""

import argparse
import json
import random
from contextlib import contextmanager

from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import cases, measure, write
from loop_tasks import OUT, SOURCE, one_token, puzzles
from loop_trial import SEEDS, SPAN, examples
from skills_probe import LAB, digest, evaluate, load_engine
from training_sets import sets
from transfer import batch, encode

ROOT = OUT / "transfer"
FULL = tuple(range(26))
ARMS = ("all", "top", "random", "recurrent", "norm", "weak", "rest")
SPLITS = ("route", "route_changed")


def read(path):
    return json.loads(path.read_text())


def groups(damage, norms, start):
    if len(damage) != len(FULL) or len(norms) != len(FULL):
        raise ValueError("Wrong layer count")
    order = sorted(FULL, key=lambda i: -damage[i])
    return {
        "all": list(FULL),
        "top": order[:SPAN],
        "weak": order[-SPAN:],
        "rest": order[SPAN:],
        "random": random.Random(19483).sample(FULL, SPAN),
        "recurrent": list(range(start, start + SPAN)),
        "norm": sorted(FULL, key=lambda i: -norms[i])[:SPAN],
    }


def load_checked(name):
    engine = load_engine(name)
    identity = read(LAB / name / "export.json")["digest"]
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Checkpoint fingerprint mismatch")
    return engine, identity


def projections(engine):
    return [
        (layer.self_attn.q_proj, layer.self_attn.v_proj) for layer in layers_of(engine)
    ]


@contextmanager
def replace_outputs(target, source):
    hooks = []
    try:
        for current, original in zip(target, source, strict=True):

            def intervene(module, inputs, output, original=original):
                return original(inputs[0])

            hooks.append(current.register_forward_hook(intervene))
        yield
    finally:
        for handle in hooks:
            handle.remove()


@contextmanager
def transplant(target, source, indices):
    previous = []
    try:
        for i in indices:
            for current, trained in zip(target[i], source[i], strict=True):
                previous.append((current, current.weight))
                current.weight = trained.weight
        yield
    finally:
        for proj, weight in reversed(previous):
            proj.weight = weight


def margins(engine, batches):
    import torch

    values = []
    for tokens, (index, pos, labels) in batches:
        hidden = backbone_of(engine)(
            input_ids=tokens, use_cache=False
        ).last_hidden_state
        last = hidden[index[::2], pos[::2]]
        logits = engine.model.lm_head(last).float()
        right = labels[::2]
        other = right.view(-1, 2).flip(1).flatten()
        rows = torch.arange(len(right), device=right.device)
        values.append((logits[rows, right] - logits[rows, other]).view(-1, 2).mean(1))
    return torch.cat(values)


def probe(base, trained, split):
    import torch

    orig = projections(base)
    learned = projections(trained)
    data = [encode(trained.tok, r) for r in examples(split)]
    if any(len(y) != 2 for _, y in data):
        raise ValueError("Not a single-token answer")
    batches = [
        batch(data[i : i + 16], trained.tok.pad_token_id, "cuda")
        for i in range(0, len(data), 16)
    ]
    baseline = margins(trained, batches)
    changes = []
    for i in FULL:
        with replace_outputs(learned[i], orig[i]):
            damage = baseline - margins(trained, batches)
        changes.append(damage.mean().item())
        if i % 5 == 0:
            print(split, "tested", i + 1, "of", len(FULL), flush=True)
    if not torch.equal(baseline, margins(trained, batches)):
        raise RuntimeError("Outputs changed after rollback")
    return {
        "digest": digest(puzzles(split)),
        "margin": baseline.mean().item(),
        "damage": changes,
    }


def measure_arm(engine, path, meta):
    done = path / "results.json"
    if done.exists():
        if read(done) != meta:
            raise ValueError("Arm changed")
        return
    path.mkdir(exist_ok=True, parents=True)
    write(path / "protocol.json", meta)
    for split in SPLITS:
        one_token(engine, split, path / (split + ".json"))
    previous = path / "previous.json"
    if not previous.exists():
        evaluate(engine, sets()["dev"], previous.with_suffix(".tmp"))
        previous.with_suffix(".tmp").replace(previous)
    measure(engine, cases("dev"), path / "decisions.json")


def run(seed):
    import torch

    base, identity = load_checked(SOURCE)
    label = f"loop_repeat_{seed}"
    trained, learned_id = load_checked(label)
    spec = read(LAB / label / "layout.json")
    if (
        spec["plan"]["source"] != identity
        or spec["seed"] != seed
        or spec["mode"] != "repeat"
    ):
        raise RuntimeError("Mismatched training provenance")
    folder = ROOT / str(seed)
    orig = projections(base)
    learned = projections(trained)
    original_weights = dict(base.model.named_parameters())
    changed = [
        k
        for k, w in trained.model.named_parameters()
        if not torch.equal(w, original_weights[k])
    ]
    if len(changed) != 52 or any(
        not k.endswith((".self_attn.q_proj.weight", ".self_attn.v_proj.weight"))
        for k in changed
    ):
        raise RuntimeError("Unexpected changes beyond Q/V")
    norms = [
        sum(
            (x.weight.float() - y.weight.float()).square().sum().item()
            for x, y in zip(a, b, strict=True)
        )
        for a, b in zip(orig, learned, strict=True)
    ]
    meta = {"source": identity, "trained": learned_id, "seed": seed}
    for split in ("localize", "recheck"):
        path = folder / f"{split}.json"
        if not path.exists():
            result = probe(base, trained, split)
            if fingerprint(trained.model) != learned_id:
                raise RuntimeError("Hook rollback failed")
            write(path, {**meta, **result, "norms": norms})
        record = read(path)
        if any(record[k] != v for k, v in meta.items()) or record["digest"] != digest(
            puzzles(split)
        ):
            raise ValueError("Scan provenance changed")
        if seed == SEEDS[0] and split == "localize":
            selected = groups(record["damage"], norms, spec["plan"]["start"])
            print("Fixed groups", selected, flush=True)
            if (ROOT / "groups.json").exists() and read(
                ROOT / "groups.json"
            ) != selected:
                raise RuntimeError("Discovery selection changed")
            write(ROOT / "groups.json", selected)
    selected = read(ROOT / "groups.json")
    for arm in ARMS:
        target = folder / arm
        config = {**meta, "arm": arm, "blocks": selected[arm]}
        if (target / "results.json").exists() and read(
            target / "results.json"
        ) == config:
            continue
        if (target / "protocol.json").exists() and read(
            target / "protocol.json"
        ) != config:
            raise ValueError("Changed partial experiment")
        with transplant(orig, learned, selected[arm]):
            if arm == "all" and fingerprint(base.model) != learned_id:
                raise RuntimeError("Full transplant mismatch")
            measure_arm(base, target, config)
        if (
            fingerprint(base.model) != identity
            or fingerprint(trained.model) != learned_id
        ):
            raise RuntimeError("Weight rollback failed")
        write(target / "results.json", config)
        print("Restoration verified", seed, arm, flush=True)


def controls(name):
    engine, identity = load_checked(name)
    folder = ROOT / name
    config = {"source": identity, "arm": name}
    measure_arm(engine, folder, config)
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Control changed")
    write(folder / "results.json", config)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=[SOURCE, *map(str, SEEDS), *(f"loop_plain_{i}" for i in SEEDS)]
    )
    model = parser.parse_args().model
    with torch.inference_mode():
        if model.isdigit():
            run(int(model))
        else:
            controls(model)
