"""Reversible feed-forward restoration and fixed-width down-projection repairs."""

import argparse
import random
from contextlib import contextmanager

from core_eval import SYSTEM
from core_fit import backbone_of, layers_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from subtraction import ARMS, ROOT, choose, coefficient, contrast, narrow, tasks
from transfer import encode
from width_study import parent, read


def batches(tok, split, device="cuda"):
    import torch

    examples = tasks(split)
    answer_start = tok.encode(" ", add_special_tokens=False)
    for i in range(0, len(examples), 32):
        chunk = examples[i : i + 32]
        seqs = []
        axes = []
        for j, row in enumerate(chunk):
            prefix, answer = encode(
                tok, {"system": SYSTEM, "user": row.prompt, "gold": row.answer}
            )
            if answer[: len(answer_start)] != answer_start:
                raise ValueError("Unexpected answer prefix")
            seqs.append(prefix + answer_start)
            if j % 4 in (0, 1):
                axes.append(answer[len(answer_start)])
        for offset in range(0, len(chunk), 4):
            edits = []
            for first in (offset, offset + 2):
                edits.append(
                    [
                        (a, b)
                        for a, b in zip(seqs[first], seqs[first + 1], strict=True)
                        if a != b
                    ]
                )
            if len(edits[0]) != 1 or edits[0] != edits[1]:
                raise ValueError("Counterfactual alignment failed")
        width = max(map(len, seqs))
        tokens = torch.tensor(
            [s + [tok.pad_token_id] * (width - len(s)) for s in seqs], device=device
        )
        last = torch.tensor([len(s) - 1 for s in seqs], device=device)
        choices = torch.tensor(axes, device=device).reshape(-1, 2)
        if (choices[:, 0] == choices[:, 1]).any():
            raise ValueError("Ambiguous tens digit")
        yield tokens, last, choices


def forward(engine, data):
    import torch

    result = []
    for tokens, last, choices in data:
        hidden = backbone_of(engine)(
            input_ids=tokens, use_cache=False
        ).last_hidden_state
        rows = torch.arange(len(tokens), device=tokens.device)
        pred = engine.model.lm_head(hidden[rows, last]).float()
        choice = pred.gather(1, choices.repeat_interleave(4, dim=0))
        margin = (choice[:, 0] - choice[:, 1]).reshape(-1, 4)
        result.append(
            torch.stack([margin[:, 0] - margin[:, 1], margin[:, 2] - margin[:, 3]], 1)
        )
    return torch.cat(result)


@contextmanager
def restore_at(target, source, sites):
    hooks = []
    try:
        for i in sites:

            def replace(module, args, output, i=i):
                return source[i].mlp(args[0])

            hooks.append(target[i].mlp.register_forward_hook(replace))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def movement(old, new):
    result = (new - old).mean(0)
    return {
        "answer": result[0].item(),
        "control": result[1].item(),
        "net": (result[0] - result[1]).item(),
    }


def scan(engine, guide, seed, meta):
    import torch

    small, big = layers_of(engine), layers_of(guide)
    available = ROOT / "selection.json"
    if seed == 1917:
        data = list(batches(engine.tok, "map"))
        old = forward(engine, data)
        changes = []
        for i in range(26):
            with restore_at(small, big, [i]):
                changes.append(movement(old, forward(engine, data)))
            if i % 4 == 0:
                print("Scanned", i + 1, flush=True)
        if not torch.equal(old, forward(engine, data)):
            raise RuntimeError("Intervention altered baseline")
        selection = choose([d["net"] for d in changes])
        spec = {
            "map": digest(tasks("map")),
            "changes": changes,
            "groups": selection,
            "meta": meta,
        }
        if available.exists() and read(available)["groups"] != selection:
            raise RuntimeError("Selection drift")
        write(available, spec)
    selection = read(available)["groups"]
    data = list(batches(engine.tok, "replicate"))
    old = forward(engine, data)
    result = {
        "baseline": movement(torch.zeros_like(old), old),
        "gap": movement(old, forward(guide, data)),
    }
    for name, sites in selection.items():
        with restore_at(small, big, sites):
            result[name] = movement(old, forward(engine, data))
        if not torch.equal(old, forward(engine, data)):
            raise RuntimeError("Joint restoration altered baseline")
        print(name, result[name], flush=True)
    return {
        **meta,
        "selection": selection,
        "replicate": digest(tasks("replicate")),
        "effects": result,
    }


def collect(engine, guide, selection):
    import torch

    student, large = layers_of(engine), layers_of(guide)
    sites = sorted({i for group in selection.values() for i in group})
    observations = {i: [] for i in sites}
    for tokens, last, _ in batches(engine.tok, "fit"):
        ids = torch.arange(len(tokens), device=tokens.device)

        def capture(i, ids=ids, last=last):
            def record(module, args, output):
                x = args[0][ids, last]
                layer = student[i].mlp
                state = layer.act_fn(layer.gate_proj(x)) * layer.up_proj(x)
                residual = large[i].mlp(x).float() - output[ids, last].float()
                observations[i].append((state, residual))

            return record

        hooks = [student[i].mlp.register_forward_hook(capture(i)) for i in sites]
        try:
            backbone_of(engine)(input_ids=tokens, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
    return {
        i: tuple(torch.cat(cols) for cols in zip(*parts, strict=True))
        for i, parts in observations.items()
    }


def repair(engine, arm, values, selection):
    import torch

    indices = selection[arm if arm in ("random", "weak") else "top"]
    for i in indices:
        state, error = values[i]
        if arm == "ordinary":
            # One observation per family, balanced over the four roles.
            idx = [4 * j + j % 4 for j in range(len(state) // 4)]
            x, y = state[idx], error[idx]
        else:
            x, y = contrast(state), contrast(error)
            if arm == "shuffled":
                perm = list(range(len(y)))
                random.Random(419202).shuffle(perm)
                y = y[perm]
        update = coefficient(x, y)
        projection = layers_of(engine)[i].mlp.down_proj
        value = (projection.weight.float() + update).to(projection.weight.dtype)
        if not torch.isfinite(value).all():
            raise RuntimeError("Invalid update")
        projection.weight = torch.nn.Parameter(value, requires_grad=False)


def run(seed):
    import torch

    engine, identity = load_checked(narrow(seed))
    guide, reference = load_checked(parent(seed))
    meta = {"seed": seed, "narrow": identity, "parent": reference}
    if read(LAB / narrow(seed) / "width.json")["parent"] != reference:
        raise RuntimeError("Wrong parent")
    folder = ROOT / str(seed)
    with torch.no_grad():
        if not (folder / "scan.json").is_file():
            record = scan(engine, guide, seed, meta)
            if (
                fingerprint(engine.model) != identity
                or fingerprint(guide.model) != reference
            ):
                raise RuntimeError("Fingerprint changed")
            write(folder / "scan.json", record)
        fixed = read(folder / "scan.json")
        if (
            any(fixed[k] != v for k, v in meta.items())
            or fixed["selection"] != read(ROOT / "selection.json")["groups"]
        ):
            raise RuntimeError("Inconsistent provenance")
        values = collect(engine, guide, fixed["selection"])
        original = [l.mlp.down_proj.weight for l in layers_of(engine)]
        for arm in ARMS:
            name = f"sum_{seed}_{arm}"
            recipe = {
                **meta,
                "fit": digest(tasks("fit")),
                "arm": arm,
                "selection": fixed["selection"],
                "ridge": 0.1,
            }
            if (LAB / name / "edit.json").is_file():
                if read(LAB / name / "edit.json") != recipe:
                    raise RuntimeError("Wrong prior edit")
                continue
            try:
                repair(engine, arm, values, fixed["selection"])
                tmp = LAB / (name + ".partial")
                tmp.mkdir(exist_ok=True)
                store(engine, tmp)
                write(tmp / "edit.json", recipe)
                tmp.rename(LAB / name)
            finally:
                for layer, w in zip(layers_of(engine), original, strict=True):
                    layer.mlp.down_proj.weight = w
            if fingerprint(engine.model) != identity:
                raise RuntimeError("Failed weight rollback")
            print("Verified", arm, flush=True)
        if (
            fingerprint(engine.model) != identity
            or fingerprint(guide.model) != reference
        ):
            raise RuntimeError("Edit changed original")
        write(folder / "restored.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=(1917, 7093))
    run(p.parse_args().seed)
