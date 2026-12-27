"""Fit teacher response differences to a four-site update without touching the source."""

import argparse
import math
import random

import logic_groups as g
import logic_map as m
import logic_teacher as t
from binding_portable import checksum
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from transfer import batch, encode, low_rank
from width_study import read

FITS = {
    "paired": ("mapped", True, False),
    "ordinary": ("mapped", False, False),
    "random": ("random", True, False),
    "weak": ("weak", True, False),
    "key": ("mapped", True, True),
    "salvage": ("mapped", True, False),
    "repeat": ("mapped", True, False),
}
SETTINGS = {
    "rank": 8,
    "epochs": 3,
    "rate": 0.00035,
    "gain": 2,
    "families": 3,
    "seed": 786115,
}
BASE = g.BASE / "updates"


def path(role, fit):
    if role not in m.MODELS or fit not in FITS:
        raise ValueError("Unregistered weights")
    return BASE / f"{role}-{fit}.json"


def training(fit):
    qs = g.panel("fit")
    replies = t.responses("fit")
    if digest(replies) != read(t.DONE)["fit"]:
        raise ValueError("Unmatched supervision")
    return training_groups(fit, qs, replies)


def training_groups(fit, qs, replies):
    _, _, keys = FITS[fit]
    if len(qs) != len(replies) or len(qs) % 4:
        raise ValueError("Unmatched quartet data")
    groups = []
    leftovers = [[], []]
    for start in range(0, len(qs), 4):
        group = []
        for q, r in zip(qs[start : start + 4], replies[start : start + 4], strict=True):
            if q.uid != r["uid"]:
                raise ValueError("Misaligned teacher target")
            if r["finished"] and r["answer"] in q.choices:
                group.append(
                    (q.uid, q.prompt, q.choices, q.gold if keys else r["answer"])
                )
            else:
                group.append(None)
        if all(group):
            groups.append(group)
        else:
            for j, pair in enumerate((group[:2], group[2:])):
                if all(pair):
                    leftovers[j].append(pair)
    if not groups:
        raise ValueError("No complete teacher decisions")
    if fit in ("salvage", "repeat"):
        # The loss compares rows strictly within each intact pair. Groups always
        # have one changing pair and one stable pair, with no shared labels.
        n = min(map(len, leftovers))
        if not n:
            raise ValueError("No further balanced pairs")
        if fit == "salvage":
            groups.extend(leftovers[0][i] + leftovers[1][i] for i in range(n))
        else:
            rng = random.Random(SETTINGS["seed"] + 1)
            pool = groups.copy()
            rng.shuffle(pool)
            groups.extend(pool[i % len(pool)] for i in range(n))
    return groups


def duplicate_control():
    """Both fits use the same seed, layer selection, order, objective and optimizer."""
    return (
        t.DONE.is_file()
        and FITS["paired"][:2] == FITS["key"][:2]
        and training("paired") == training("key")
    )


def spec(role, fit):
    selection, _, _ = FITS[fit]
    data = m.validate(read(m.MARKER))
    return {
        "source": data["spec"]["models"][role],
        "teacher": t.spec("fit"),
        "choices": read(t.DONE)["fit"],
        "map": data["digest"],
        "indices": data["sites"][selection],
        "fit": fit,
        "settings": SETTINGS,
        "groups": len(training(fit)),
        "targets": digest(training(fit)),
        "version": 1,
    }


def objective(scores, labels, options, paired):
    import torch
    import torch.nn.functional as F

    # Supervise letter and EOS. A pair is never split or reordered.
    loss = F.cross_entropy(scores.float(), labels)
    if paired:
        logits = scores[::2].float().gather(1, options)
        target = (options == labels[::2, None]).float()
        if not torch.all(target.sum(-1) == 1):
            raise ValueError("Missing teacher letter")
        errors = (logits.softmax(-1) - target).reshape(-1, 2, 4)
        change = (errors[:, 0] - errors[:, 1]).square().sum(-1).mean()
        loss = loss + change
    return loss


def inputs(tok, groups, device):
    examples = []
    options = []
    for group in groups:
        if len(group) != 4 or group[0][2] != group[1][2] or group[2][2] != group[3][2]:
            raise ValueError("Unpaired labels")
        for _, prompt, choices, gold in group:
            ids, answer = encode(
                tok, {"user": prompt, "system": g.DIRECT, "gold": gold}
            )
            if len(answer) != 2 or answer[-1] != tok.eos_token_id:
                raise ValueError("Expected one answer token")
            codes = [tok.encode(" " + k, add_special_tokens=False) for k in choices]
            if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != 4:
                raise ValueError("Ambiguous options")
            examples.append((ids, answer))
            options.append([c[0] for c in codes])
    import torch

    return (
        *batch(examples, tok.pad_token_id, device),
        torch.tensor(options, device=device),
    )


def train(role, fit):
    import torch
    from safetensors.torch import save_file

    target = path(role, fit)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = spec(role, fit)
    if target.is_file():
        return verified(role, fit)
    model, fp = load_checked(m.MODELS[role])
    if fp != meta["source"]:
        raise ValueError("Wrong student")
    model.model.requires_grad_(False)
    layers = layers_of(model)
    s = SETTINGS
    torch.manual_seed(s["seed"])
    groups = training(fit)
    rng = random.Random(s["seed"])
    handles = []
    weights = {}
    history = []
    try:
        for i in meta["indices"]:
            (a, b), _ = low_rank(
                layers[i].self_attn.o_proj, s["rank"], gain=s["gain"], handles=handles
            )
            weights[f"{i}.A"] = a
            weights[f"{i}.B"] = b
        parameters = list(weights.values())
        opt = torch.optim.AdamW(
            parameters, lr=s["rate"], betas=(0.9, 0.98), weight_decay=0.0, fused=True
        )
        for epoch in range(s["epochs"]):
            rng.shuffle(groups)
            for j in range(0, len(groups), s["families"]):
                tokens, (ix, pos, labels), choices = inputs(
                    model.tok, groups[j : j + s["families"]], "cuda"
                )
                opt.zero_grad(set_to_none=True)
                h = backbone_of(model)(
                    input_ids=tokens, use_cache=False
                ).last_hidden_state
                logits = model.model.lm_head(h[ix, pos])
                loss = objective(logits, labels, choices, FITS[fit][1])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                opt.step()
                history.append(loss.item())
            print(role, fit, epoch, history[-1], flush=True)
    finally:
        for h in handles:
            h.remove()
    if fingerprint(model.model) != fp:
        raise ValueError("Failed fit rollback")
    tmp = target.with_suffix(".partial")
    save_file({k: w.detach().cpu().contiguous() for k, w in weights.items()}, str(tmp))
    digest_ = checksum(tmp)
    tmp.replace(target.with_suffix(".safetensors"))
    write(target, {"spec": meta, "history": history, "sha256": digest_})
    return verified(role, fit)


def verified(role, fit):
    target = path(role, fit)
    info = read(target)
    meta = spec(role, fit)
    if (
        info["spec"] != meta
        or len(info["history"])
        != math.ceil(meta["groups"] / SETTINGS["families"]) * SETTINGS["epochs"]
        or not all(math.isfinite(x) and x >= 0 for x in info["history"])
        or checksum(target.with_suffix(".safetensors")) != info["sha256"]
    ):
        raise ValueError("Changed low-rank fit")
    return info


def job(role, fit):
    from campaign import Work

    return Work(
        f"logic-fit-{role}-{fit}",
        path(role, fit),
        ("./torch-run", "logic_fit.py", role, fit),
        (t.DONE, m.MARKER),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=m.MODELS)
    parser.add_argument("fit", choices=FITS)
    args = parser.parse_args()
    train(args.role, args.fit)
