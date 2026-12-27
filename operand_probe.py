"""Which feed-forward outputs preserve both digits across all six decisions?"""

import argparse
import random

from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import write
from operands import ROOT, digit_ids, protocol, questions, source, training
from route_transfer import load_checked
from skills_probe import LAB
from subtraction_probe import restore_at
from subtraction_swap import exchange
from transfer import batch, encode
from width_study import SEEDS, parent, read


def choose(values):
    if len(values) != 26:
        raise ValueError("Expected 26 blocks")
    order = sorted(range(26), key=lambda i: -values[i])
    return {
        "soft": order[:6],
        "weak": order[-6:],
        "random": random.Random(405871).sample(range(26), 6),
        "late": list(range(20, 26)),
    }


def prepare(tok, split, device="cuda"):
    import torch

    digits = digit_ids(tok)
    qs = questions(split)
    data = []
    for j in range(0, len(qs), 24):
        group = qs[j : j + 24]
        pairs = []
        for i, q in enumerate(group):
            prefix, answer = encode(tok, training(q))
            if len(answer) != 4 or answer[1:3] != [digits[int(d)] for d in q.answer]:
                raise ValueError("Unmatched digit tokens")
            if (
                i % 2
                and sum(a != b for a, b in zip(prefix, pairs[-1][0], strict=True)) != 1
            ):
                raise ValueError("Not a one-token counterfactual")
            pairs.append((prefix, answer[:3]))
        tokens, (index, pos, targets) = batch(pairs, tok.pad_token_id, device)
        selection = torch.arange(len(index), device=device) % 3 != 0
        data.append((tokens, index[selection], pos[selection], targets[selection]))
    return data


def aggregate(logps):
    import torch

    if logps.ndim != 1 or logps.numel() % 12 or not torch.isfinite(logps).all():
        raise ValueError("Invalid digit likelihoods")
    # Every family has three instructions, two versions and two answer digits.
    joint = logps.reshape(-1, 3, 2, 2).sum(-1)
    axis = torch.arange(len(joint), device=joint.device) % 2
    rows = torch.arange(len(joint), device=joint.device)
    return torch.stack(
        [
            joint.flatten(1).amin(1),
            joint[rows, axis].mean(1),
            joint[rows, 1 - axis].mean(1),
            joint[:, 2].mean(1),
        ],
        dim=1,
    )


def measure(engine, data):
    import torch
    import torch.nn.functional as F

    scores = []
    for tokens, idx, pos, gold in data:
        h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
        logits = engine.model.lm_head(h[idx, pos])
        scores.append(-F.cross_entropy(logits.float(), gold, reduction="none"))
    return aggregate(torch.cat(scores))


def identities(seed):
    return {
        "student": read(LAB / source(seed) / "export.json")["digest"],
        "parent": read(LAB / parent(seed) / "export.json")["digest"],
        "seed": seed,
        "map": protocol("map"),
        "replicate": protocol("replicate"),
    }


def inspect(base, guide, seed):
    import torch

    target, donor = layers_of(base), layers_of(guide)
    first = prepare(base.tok, "map")
    old = measure(base, first)
    changes = []
    for i in range(26):
        with restore_at(target, donor, [i]):
            changes.append((measure(base, first) - old).mean(0).tolist())
        if i % 5 == 0:
            print("Mapped block", i, flush=True)
    if not torch.equal(old, measure(base, first)):
        raise RuntimeError("Mapping changed the model")
    proposed = choose([v[0] for v in changes])
    selected = (
        proposed
        if seed == SEEDS[0]
        else read(ROOT / str(SEEDS[0]) / "scan.json")["selected"]
    )
    data = prepare(base.tok, "replicate")
    before = measure(base, data)
    ref = measure(guide, data)
    groups = {}
    for arm, sites in selected.items():
        with restore_at(target, donor, sites):
            hook = measure(base, data)
        with exchange(target, donor, sites):
            plus = measure(base, data)
            minus = measure(guide, data)
        if not torch.equal(hook, plus):
            raise RuntimeError("Substitution and weight exchange differ")
        if not torch.equal(before, measure(base, data)) or not torch.equal(
            ref, measure(guide, data)
        ):
            raise RuntimeError("Joint rollback changed the result")
        groups[arm] = {
            "insert": (plus - before).tolist(),
            "remove": (ref - minus).tolist(),
        }
        print(arm, "restored", (plus - before).mean(0).tolist(), flush=True)
    return {
        "changes": changes,
        "selected": selected,
        "proposed": proposed,
        "groups": groups,
        "student_scores": before.tolist(),
        "parent_scores": ref.tolist(),
    }


def run(seed):
    import torch

    base, a = load_checked(source(seed))
    guide, b = load_checked(parent(seed))
    meta = identities(seed)
    if (a, b) != (meta["student"], meta["parent"]) or read(
        LAB / source(seed) / "width.json"
    )["parent"] != b:
        raise ValueError("Mismatched sources")
    with torch.no_grad():
        with exchange(layers_of(base), layers_of(guide), list(range(26))):
            if fingerprint(base.model) != b or fingerprint(guide.model) != a:
                raise ValueError("Differences outside feed-forward weights")
        output = inspect(base, guide, seed)
        if fingerprint(base.model) != a or fingerprint(guide.model) != b:
            raise RuntimeError("Failed fingerprint rollback")
        write(ROOT / str(seed) / "scan.json", {**meta, **output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    run(parser.parse_args().seed)
