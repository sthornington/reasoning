"""Test a causal repair of missing final answers without adding deployed parameters."""

import argparse
import math
import random
from contextlib import contextmanager
from statistics import mean

from core_fit import backbone_of, layers_of
from depth_fit import FINAL, label, marker
from distill_answers import store
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from relay_study import ROOT, collect, protocol
from route_transfer import load_checked, replace_outputs
from skills_probe import LAB, digest, load_engine
from width_study import SEEDS, read

SEED = SEEDS[0]
SOURCE = label(SEED, "weakpermuted")
BASE = ROOT / "closing"
MAP = BASE / "selection.json"
REPLAY = BASE / "replication.json"
ARMS = {
    "high": "Strongest",
    "low": "Weakest",
    "random": "Random",
    "shuffle": "Shuffled targets",
}
SPLITS = {"map": 24, "replicate": 32}
RNG = 803317
PENALTY = 0.05
CLOSE, END = 35, 2
SYSTEM = "Give the arithmetic result in one short equation."


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown closing edit")
    return f"closing_{SEED}_{arm}"


def candidates(seed):
    return {name(a): "Finish · " + t for a, t in ARMS.items()} if seed == SEED else {}


def cases(split):
    if split == "product":
        rng = random.Random(490678)
        for a, b in rng.sample(
            [(i, j) for i in range(11, 40) for j in range(2, 10)], 32
        ):
            yield f"Multiply {a} by {b}.", f"{a} × {b} = {a * b}."
        return
    rng = random.Random(RNG + int(split == "replicate"))
    pairs = rng.sample(
        [(a, b) for a in range(52, 90) for b in range(11, 41)], SPLITS[split]
    )
    for a, b in pairs:
        if split == "map":
            yield f"What is the sum of {a} and {b}?", f"{a} + {b} = {a + b}."
        else:
            yield f"Subtract {b} from {a}.", f"{a} - {b} = {a - b}."


def inputs(tok, split):
    system = SYSTEM + "\n\n" + (path_for("student") / "SYSTEM_PROMPT.txt").read_text()
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    nl = encode("\n")
    if (
        len(nl) != 1
        or encode("[THINK][/THINK]") != [34, CLOSE]
        or tok.eos_token_id != END
    ):
        raise ValueError("Unexpected boundary tokens")
    rows = []
    for q, equation in cases(split):
        prefix = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": q}],
            add_generation_prompt=True,
            tokenize=False,
        )
        left = encode(prefix + "[THINK]")
        right = encode(equation)
        if left[-1] != 34 or not right:
            raise ValueError("Missing marker or equation")
        rows.extend([left + [token] + right for token in (nl[0], CLOSE)])
    return rows


def data(rows, pad, device="cuda"):
    import torch

    for i in range(0, len(rows), 16):
        block = rows[i : i + 16]
        lengths = [len(r) for r in block]
        x = [r + [pad] * (max(lengths) - len(r)) for r in block]
        yield (
            torch.tensor(x, device=device),
            torch.arange(len(x), device=device),
            torch.tensor(lengths, device=device) - 1,
        )


def margins(engine, batches):
    import torch

    ids = torch.tensor([CLOSE, END], device=batches[0][0].device)
    weight = engine.model.lm_head.weight.index_select(0, ids).float()
    outputs = []
    for x, idx, pos in batches:
        z = backbone_of(engine)(input_ids=x, use_cache=False).last_hidden_state[
            idx, pos
        ]
        logits = z.float() @ weight.T
        outputs.append((logits[:, 0] - logits[:, 1]).view(-1, 2))
    return torch.cat(outputs).tolist()


def distance(x, y):
    if not x or any(
        len(pair) != 2 or not all(map(math.isfinite, pair)) for pair in [*x, *y]
    ):
        raise ValueError("Invalid marker margins")
    return mean(
        abs(u - v) for a, b in zip(x, y, strict=True) for u, v in zip(a, b, strict=True)
    )


def selection(effects, reference):
    if set(effects) != set(map(str, range(26))):
        raise ValueError("Incomplete block map")
    ordered = sorted(range(26), key=lambda j: (distance(effects[str(j)], reference), j))
    return {
        "high": ordered[:4],
        "low": ordered[-4:],
        "random": random.Random(RNG).sample(ordered[4:-4], 4),
        "shuffle": ordered[:4],
    }


def spec():
    from reasoning_guard import expected_id

    model = expected_id(SOURCE)
    if read(marker(SEED, "weakpermuted"))["model"] != model:
        raise ValueError("Wrong route checkpoint")
    return {
        "donor": expected_id("student"),
        "recipient": model,
        "cases": digest([SYSTEM, *(list(cases(s)) for s in SPLITS)]),
        "rng": RNG,
        "penalty": PENALTY,
        "version": 1,
        "route": protocol(FINAL),
    }


def mlps(model):
    return [layer.mlp for layer in layers_of(model)]


def swap(recipient, donor, ids):
    return replace_outputs(
        [mlps(recipient)[i] for i in ids], [mlps(donor)[i] for i in ids]
    )


def discover(student, original, batches, encoded):
    discoveries = {}
    base = margins(student, batches)
    target = margins(original, batches)
    for i in range(26):
        with swap(student, original, [i]):
            discoveries[str(i)] = margins(student, batches)
        print(
            "Block",
            i,
            distance(base, target) - distance(discoveries[str(i)], target),
            flush=True,
        )
    if margins(student, batches) != base:
        raise RuntimeError("Block rollback failed")
    info = {
        "spec": spec(),
        "input": digest(encoded),
        "base": base,
        "target": target,
        "scan": discoveries,
        "sites": selection(discoveries, target),
    }
    if MAP.is_file() and read(MAP) != info:
        raise ValueError("Changed selection")
    write(MAP, info)
    return info


def features(student, original, batches, indices):
    """Collect paired gated features and same-input residuals, never donor states."""
    import torch

    values = {i: ([], []) for i in indices}
    for x, idx, pos in batches:
        handles = []
        try:
            for i in indices:
                block = mlps(student)[i]
                ref = mlps(original)[i]

                def gate(module, args, out, k=i, rows=idx, at=pos):
                    values[k][0].append(args[0][rows, at].float())

                def error(module, args, out, k=i, rows=idx, at=pos, donor=ref):
                    target = donor(args[0])
                    values[k][1].append(
                        target[rows, at].float() - out[rows, at].float()
                    )

                handles.append(block.down_proj.register_forward_hook(gate))
                handles.append(block.register_forward_hook(error))
            backbone_of(student)(input_ids=x, use_cache=False)
        finally:
            for h in handles:
                h.remove()
    result = {k: (torch.cat(a), torch.cat(b)) for k, (a, b) in values.items()}
    if any(len(a) != len(b) or len(a) != SPLITS["map"] * 2 for a, b in result.values()):
        raise RuntimeError("Wrong calibration split or hook count")
    return result


def shuffled_indices(n):
    if n < 4 or n % 2:
        raise ValueError("Expected pairs")
    order = list(range(n // 2))
    rng = random.Random(RNG)
    rng.shuffle(order)
    # Swap whole pairs in a random cycle. Preserve open/closed membership.
    out = [0] * n
    for src, dst in zip(order, order[1:] + order[:1], strict=True):
        out[2 * src : 2 * src + 2] = [2 * dst, 2 * dst + 1]
    return out


def correction(x, y, shuffle=False):
    import torch

    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("Expected aligned feature and target matrices")
    if shuffle:
        y = y[shuffled_indices(len(y))]
    gram = x @ x.T
    lam = PENALTY * gram.diagonal().mean()
    if not 0 < lam.item() < math.inf:
        raise ValueError("No finite feature energy")
    gram.diagonal().add_(lam)
    # Compute a dual ridge fit without a width by width inverse.
    return torch.linalg.solve(gram, y).T @ x


@contextmanager
def edit(engine, saved, sites, shuffle):
    import torch

    before = []
    norms = []
    try:
        for k in sites:
            layer = mlps(engine)[k].down_proj
            w = layer.weight
            change = correction(*saved[k], shuffle)
            if change.shape != w.shape:
                raise ValueError("Incorrect down projection")
            updated = (w.float() + change).to(w.dtype)
            norm = (updated.float() - w.float()).norm().item()
            if not 0 < norm < math.inf:
                raise ValueError("Edit vanished or exploded")
            before.append((layer, w))
            layer.weight = torch.nn.Parameter(updated, requires_grad=False)
            norms.append(norm)
        yield norms
    finally:
        for layer, weight in reversed(before):
            layer.weight = weight


def save(engine, arm, metadata, *, naming=name):
    path = LAB / naming(arm)
    origin = read(LAB / SOURCE / "export.json")
    if path.exists():
        if (
            read(path / "closing.json") != metadata
            or fingerprint(engine.model) != read(path / "export.json")["digest"]
        ):
            raise ValueError("Conflicting edit on resume")
    else:
        tmp = path.with_suffix(".partial")
        tmp.mkdir(exist_ok=True)
        store(engine, tmp)
        write(tmp / "closing.json", metadata)
        write(tmp / "width.json", read(LAB / SOURCE / "width.json"))
        tmp.rename(path)
    result = read(path / "export.json")
    if result["digest"] == origin["digest"] or any(
        origin[k] != result[k] for k in ("bytes", "parameters")
    ):
        raise RuntimeError("Unchanged weights or changed storage")
    return result


def scan():
    import torch

    from reasoning_guard import original_id

    student, fp = load_checked(SOURCE)
    donor = load_engine("student")
    if original_id(donor, "student") != spec()["donor"] or fp != spec()["recipient"]:
        raise ValueError("Unmatched sources")
    enc = {s: inputs(student.tok, s) for s in SPLITS}
    if enc != {s: inputs(donor.tok, s) for s in SPLITS}:
        raise ValueError("Tokenization mismatch")
    with torch.inference_mode():
        train, test = (list(data(enc[s], student.tok.pad_token_id)) for s in SPLITS)
        locked = discover(student, donor, train, enc["map"])
        ids = sorted({k for sites in locked["sites"].values() for k in sites})
        saved = features(student, donor, train, ids)
        rep = {
            "selection": digest(locked),
            "input": digest(enc["replicate"]),
            "base": margins(student, test),
            "target": margins(donor, test),
            "swaps": {},
            "edits": {},
            "exports": {},
        }
        for arm, sites in locked["sites"].items():
            if arm != "shuffle":
                with swap(student, donor, sites):
                    rep["swaps"][arm] = margins(student, test)
            with edit(student, saved, sites, arm == "shuffle") as norms:
                meta = {
                    "selection": digest(locked),
                    "arm": arm,
                    "norms": norms,
                    "replicate": margins(student, test),
                }
                rep["edits"][arm] = meta
                rep["exports"][arm] = save(student, arm, meta)
            if (
                margins(student, test) != rep["base"]
                or fingerprint(student.model) != fp
            ):
                raise RuntimeError("Incomplete weight rollback")
        if len({e["digest"] for e in rep["exports"].values()}) != len(ARMS):
            raise ValueError("Identical edits")
        original_id(donor, "student")
        write(REPLAY, rep)


def verified():
    locked, rep = read(MAP), read(REPLAY)
    if (
        locked["spec"] != spec()
        or locked["sites"] != selection(locked["scan"], locked["target"])
        or digest(locked) != rep["selection"]
        or set(rep["exports"]) != set(ARMS)
        or set(rep["swaps"]) != set(ARMS) - {"shuffle"}
    ):
        raise ValueError("Changed study")
    for arm in ARMS:
        folder = LAB / name(arm)
        meta = read(folder / "closing.json")
        if (
            rep["exports"][arm] != read(folder / "export.json")
            or meta != rep["edits"][arm]
            or meta["selection"] != rep["selection"]
            or meta["arm"] != arm
            or len(meta["replicate"]) != SPLITS["replicate"]
        ):
            raise ValueError("Changed closing export")
        distance(meta["replicate"], rep["target"])
    return locked, rep


def done(arm):
    return ROOT / name(arm) / "complete.json"


def evaluate(arm):
    import torch

    _, rep = verified()
    engine, identity = load_checked(name(arm))
    if identity != rep["exports"][arm]["digest"]:
        raise ValueError("Unmatched reload")
    encoded = inputs(engine.tok, "replicate")
    with torch.inference_mode():
        observed = margins(engine, list(data(encoded, engine.tok.pad_token_id)))
    if digest(encoded) != rep["input"] or observed != rep["edits"][arm]["replicate"]:
        raise RuntimeError("Reloaded marker logits changed")
    rows = collect(engine, name(arm), identity, FINAL, "direct")
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Evaluation changed the edit")
    write(
        done(arm),
        {"model": identity, "replication": digest(rep), "answers": digest(rows)},
    )


def jobs():
    from campaign import Work
    from policy_public import job as public
    from reasoning_guard import job as guard

    yield Work(
        "closing-scan",
        REPLAY,
        ("./torch-run", "closing_edit.py", "scan"),
        (marker(SEED, "weakpermuted"), guard("student").marker),
    )
    for a in ARMS:
        yield Work(
            "closing-check-" + a,
            done(a),
            ("./torch-run", "closing_edit.py", a),
            (REPLAY,),
        )
        yield public(name(a))
    for a in ARMS:
        yield guard(name(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("scan", *ARMS))
    arm = parser.parse_args().arm
    if arm == "scan":
        scan()
    else:
        evaluate(arm)
