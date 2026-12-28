"""Distinguish the response to a mismatched observation from a preference for search."""

import math
from statistics import mean

import state_mix as m
import transfer_trial as trial
from inquiry import write
from skills_probe import digest
from width_study import read

x = m.x
DONE = m.ROOT / "contrast.json"
BOOKS = ("A", "B", "C")
PHRASES = ("I", "II")
ARMS = ("cut", "steps", "answers", m.SELECTED, "loss", "shift", "quiet")


def split(obs):
    # In the parent data, the sign is reversed for supplied matching evidence.
    z = obs["margin"]
    if len(z) != 36 or not all(map(math.isfinite, z)):
        raise ValueError("Invalid panel")
    return [(b + a, (b - a) / 2) for a, b in zip(z[1::3], z[2::3], strict=True)]


def averages(obs):
    return tuple(map(mean, zip(*split(obs), strict=True)))


def select(data):
    ref, mid = averages(data["scores"]["steps"]["discovery"])
    candidates = {
        i: (a - ref, b - mid) for i, (a, b) in enumerate(map(averages, data["single"]))
    }
    if len(candidates) != m.N:
        raise ValueError("Missing single layer check")
    loss = min(candidates, key=lambda i: candidates[i][0])
    del candidates[loss]
    shift = max(candidates, key=lambda i: abs(candidates[i][1]))
    del candidates[shift]
    quiet = min(candidates, key=lambda i: math.hypot(*candidates[i]))
    return {"loss": loss, "shift": shift, "quiet": quiet}


def panels():
    result = {}
    for book, (directory, snapshot) in zip(
        BOOKS,
        (
            (x.e.task, x.e.SNAPSHOT),
            (x.h.cards, x.h.SNAPSHOT),
            (trial.book, x.h.SNAPSHOT),
        ),
        strict=True,
    ):
        catalog = read(snapshot)
        for phrase, origin in zip(PHRASES, x.PANELS, strict=True):
            for reverse in (0, 1):
                items = []
                for q in x.questions(directory, origin):
                    if reverse:
                        op = "at least" if q["above"] else "less than"
                        other = "less than" if q["above"] else "at least"
                        if q["q"].count(op) != 1:
                            raise ValueError("Changed comparator")
                        q.update(q=q["q"].replace(op, other), above=not q["above"])
                    items.append(
                        x.render(q, [("facts", q["name"])], catalog, directory)
                    )
                result[f"{book}-{phrase}-{reverse}"] = items
    if result["A-I-0"] != x.prompts("discovery") or result["B-II-0"] != x.prompts(
        "replication"
    ):
        raise ValueError("Cannot reproduce original prompts")
    if len({tuple(t) for v in result.values() for t in v}) != 432:
        raise ValueError("Repeated probe")
    return result


def config(data, inputs):
    return {
        "version": 1,
        "parent": digest(data),
        "selection": select(data),
        "prompts": digest(inputs),
    }


def batch(tok, prompts):
    import torch

    ids = x.e.pr.tokenize(tok, prompts)["direct"]
    size = max(map(len, ids))
    return (
        torch.tensor(
            [v + [tok.pad_token_id] * (size - len(v)) for v in ids], device="cuda"
        ),
        torch.tensor([len(v) - 1 for v in ids], device="cuda"),
    )


def validate(scores, data, inputs):
    if set(scores) != set(ARMS):
        raise ValueError("Missing intervention")
    for k, values in scores.items():
        if set(values) != set(inputs):
            raise ValueError("Incomplete crossed test")
        for v in values.values():
            split(v)
            if (
                len(v["right"]) != 3
                or not 0 <= v["all"] <= min(v["right"]) <= max(v["right"]) <= 12
            ):
                raise ValueError("Inconsistent decisions")
        if k in data["scores"]:
            for key, old in zip(("A-I-0", "B-II-0"), x.PANELS, strict=True):
                if values[key] != data["scores"][k][old]:
                    raise ValueError("Original probe changed")


def run():
    import torch

    data = m.checked()
    inputs = panels()
    cfg = config(data, inputs)
    with m.s.card_focus.deployed(m.s.n.SOURCE) as (engine, g), torch.no_grad():
        a, b = [m.bridge.donor(g, k) for k in m.s.NATIVE]
        batches = {k: batch(engine.tok, v) for k, v in inputs.items()}

        def logits(k):
            return x.base.s.last(engine, batches[k])

        raw = {k: logits(k) for k in batches}
        scores = {"cut": {k: m.observation(v) for k, v in raw.items()}}
        edits = {
            "steps": [],
            "answers": range(m.N),
            m.SELECTED: data["selection"][m.SELECTED],
            **{k: [i] for k, i in cfg["selection"].items()},
        }
        for arm, sites in edits.items():
            with m.swap(engine, a, b, set(sites)):
                scores[arm] = {k: m.observation(logits(k)) for k in batches}
            if not torch.equal(logits("A-I-0"), raw["A-I-0"]):
                raise ValueError("Incomplete rollback")
            print("Compared", arm, flush=True)
        if not all(torch.equal(logits(k), v) for k, v in raw.items()):
            raise ValueError("Cut changed")
    if cfg != config(m.checked(), panels()):
        raise ValueError("Source changed")
    validate(scores, data, inputs)
    write(DONE, {"config": cfg, "scores": scores, "digest": digest(scores)})


def checked():
    doc = read(DONE)
    data = m.checked()
    inputs = panels()
    if doc["config"] != config(data, inputs) or doc["digest"] != digest(doc["scores"]):
        raise ValueError("Changed probe")
    validate(doc["scores"], data, inputs)
    return doc["scores"], doc["config"]["selection"]


def job():
    from campaign import Work

    return Work(
        "state-evidence-contrast", DONE, ("./torch-run", "state_contrast.py"), (m.DONE,)
    )


if __name__ == "__main__":
    run()
