"""First-action distribution transfer with matched-label controls on a compressed student."""

import argparse
import random
from types import SimpleNamespace

from distill_answers import store
from evidence_policy import ACTIONS, ROOT, action_ids, cases, protocol
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from redistribute import name
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import fit
from width_study import SEEDS, read

ARMS = ("soft", "keys", "shuffled", "hard")
TEMPERATURE = 2.0
WEIGHT = 0.25


def student(seed):
    return name(seed, "retained")


def trained(seed, arm):
    return f"policy_{seed}_{arm}"


def targets(examples, record, arm, device, *, initials=ACTIONS):
    import torch
    import torch.nn.functional as F

    rows = record["rows"]
    if [q.uid for q in examples] != [r["uid"] for r in rows]:
        raise ValueError("Unaligned action targets")
    labels = torch.tensor([initials.index(q.gold[0]) for q in examples], device=device)
    logits = torch.tensor(
        [r["scores"] for r in rows], device=device, dtype=torch.float32
    )
    if logits.shape != (len(rows), 4) or not torch.isfinite(logits).all():
        raise ValueError("Invalid response vectors")
    if arm == "keys":
        goals = F.one_hot(labels, 4).float()
    elif arm == "hard":
        goals = F.one_hot(logits.argmax(dim=1), 4).float()
    elif arm in ("soft", "shuffled"):
        goals = (logits / TEMPERATURE).softmax(dim=1)
        if arm == "shuffled":
            # Random cyclic permutations preserve every gold-class distribution.
            order = list(range(len(rows)))
            rng = random.Random(711614)
            for action in initials:
                ids = [i for i, q in enumerate(examples) if q.gold[0] == action]
                rng.shuffle(ids)
                for i, j in zip(ids, ids[1:] + ids[:1], strict=True):
                    order[i] = j
            goals = goals[order]
    else:
        raise ValueError(arm)
    return labels, goals


def loss_function(ids, labels, goals):
    import torch
    import torch.nn.functional as F

    tokens = torch.tensor(ids, device=goals.device)

    def extra(rows, first, expected):
        index = list(rows)
        if not torch.equal(tokens[labels[index]], expected):
            raise ValueError("Action and gold tokens diverged")
        lp = F.log_softmax(first.index_select(1, tokens).float() / TEMPERATURE, dim=1)
        return (
            WEIGHT * TEMPERATURE**2 * F.kl_div(lp, goals[index], reduction="batchmean")
        )

    return extra


def fit_policy(seed, arm):
    import torch

    examples = cases("fit")
    record = read(ROOT / "teacher/fit.json")
    if (
        record["protocol"] != protocol("fit")
        or record["model"] != path_for("teacher").name
    ):
        raise RuntimeError("Different reference")
    engine, identity = load_checked(student(seed))
    engine.model.requires_grad_(False)
    ids = action_ids(engine.tok)
    labels, goals = targets(examples, record, arm, "cuda")
    torch.manual_seed(seed)
    args = SimpleNamespace(seed=seed, rank=8, batch=16, lr=0.00012)
    merges = fit(
        engine,
        [q.training() for q in examples],
        args,
        action_loss=loss_function(ids, labels, goals),
    )
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Training altered original weights")
    for merge in merges:
        merge()
    model = trained(seed, arm)
    folder = LAB / (model + ".partial")
    folder.mkdir(exist_ok=True)
    store(engine, folder)
    write(folder / "width.json", read(LAB / student(seed) / "width.json"))
    if (
        read(folder / "export.json")["parameters"]
        != read(LAB / student(seed) / "export.json")["parameters"]
    ):
        raise RuntimeError("Capacity changed")
    write(
        folder / "policy.json",
        {
            "source": identity,
            "fit": record["protocol"],
            "teacher": digest(record),
            "temperature": TEMPERATURE,
            "weight": WEIGHT,
            "settings": vars(args),
            "arm": arm,
        },
    )
    folder.rename(LAB / model)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=ARMS)
    opts = p.parse_args()
    fit_policy(opts.seed, opts.arm)
