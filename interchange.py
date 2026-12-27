"""Can causal responses of a larger dense model supervise a smaller one?"""

import argparse
import math
import random
from contextlib import contextmanager
from functools import lru_cache
from statistics import mean

from core_fit import backbone_of, layers_of
from download import MODELS
from inquiry import ROOT, write
from route_transfer import load_checked
from skills_probe import LAB, digest, load_engine
from transfer import encode
from width_study import read

BASE = ROOT / "interchange"
SOURCE = "compact_1917_joint"
ROLES = {"dense": "14B", "small": "2.45B", "middle": "8B", "student": "Unedited 3.43B"}
TRAIN = ("total", "record", "rule")
N = {"map": 6, "repeat": 12, "fit": 48, "test": 32}
SEEDS = {"map": 935016, "repeat": 551120, "fit": 920951, "test": 654115}
SITES = {
    "dense": (4, 9, 14, 19, 24, 29, 34, 39),
    "student": (2, 5, 9, 12, 15, 18, 22, 25),
    "small": (2, 5, 9, 12, 15, 18, 22, 25),
    "middle": (3, 7, 12, 16, 20, 24, 29, 33),
}
LIMIT = 8
SYSTEM = "Answer with the single letter of the correct option. Give only that letter."


def family(rng, kind, novel, index):
    """A digit reverses the answer in one context and leaves the other unchanged."""
    names = rng.sample(["Iris", "Ken", "Omar", "Vic", "Anya", "Max", "Ted", "Zia"], 2)
    p, q = names
    start = rng.randrange(21, 69)
    step = 10
    stop = start + step
    labels = "AB"
    pivot = start + rng.randrange(1, step)
    high = bool((index // 2) % 2)
    fixed = start - 3 if index % 4 in (1, 2) else stop + 3
    other = rng.randrange(11, 89)
    flip = rng.randrange(2)
    a, b = labels[:: (-1 if flip else 1)]
    result = []
    for relevant in (True, False):
        for n in (start, stop):
            bound = pivot if relevant else fixed
            if kind == "total":
                fee = other // 6
                limit = bound + fee
                if novel:
                    stem = f"{p} has {n} vouchers and gets another {fee}. At least {limit} are needed for a pass. Does {p} qualify?"
                else:
                    stem = f"{p} has {n} points. Add {fee} points. Is the new total at least {limit}?"
                positive = n + fee >= limit
            elif kind == "record":
                selected = p if relevant else q
                field = "pressure" if novel else "height"
                if novel:
                    stem = f"The old {field} entry of {other} for {p} is void. The new entry is {n}. For {q} it is {fixed}. Is the current {field} for {selected} above {pivot}?"
                else:
                    stem = f"{p} first reported {field} {other}, then corrected it to {n}. {q} reported {fixed}. Is the {field} for {selected} greater than {pivot}?"
                positive = (n if relevant else fixed) > pivot
            elif kind == "rule":
                selected = p if relevant else q
                if novel:
                    stem = f"Badge {n} belongs to {p}. Badge {fixed} belongs to {q}. Only badges numbered below {pivot} unlock this door. Can {selected} open it?"
                else:
                    stem = f"{p} has ticket {n}. {q} has ticket {fixed}. Tickets below {pivot} grant entry. May {selected} enter?"
                positive = (n if relevant else fixed) < pivot
            elif kind == "gap":
                stem = f"{p} collected {n} samples. {q} collected {bound - 2}. Did {p} collect at least two more than {q}?"
                positive = n >= bound
            else:
                raise ValueError("Unknown problem")
            if high:
                stem += f"\n{a} = yes. {b} = no."
            else:
                stem += f"\n{b} = no. {a} = yes."
            result.append(
                {"system": SYSTEM, "user": stem, "gold": a if positive else b}
            )
    return {"kind": kind, "letters": labels, "rows": result}


@lru_cache(None)
def groups(split):
    rng = random.Random(SEEDS[split])
    kinds = (*TRAIN, "gap") if split == "test" else TRAIN
    data = [family(rng, k, split == "test", i) for k in kinds for i in range(N[split])]
    if split == "test":
        # Repeat the exact same problems, changing only the choice alphabet.
        swap_letters = str.maketrans("AB", "XY")

        def relabel(r):
            question, options = r["user"].rsplit("\n", 1)
            return {
                **r,
                "user": question + "\n" + options.translate(swap_letters),
                "gold": r["gold"].translate(swap_letters),
            }

        data.extend(
            [
                {
                    "kind": g["kind"],
                    "letters": "XY",
                    "rows": [relabel(r) for r in g["rows"]],
                }
                for g in data
            ]
        )
    for g in data:
        a, b, c, d = [r["gold"] for r in g["rows"]]
        if a == b or c != d:
            raise ValueError("Invalid contrast")
    return data


def check_sets():
    users = [r["user"] for k in N for g in groups(k) for r in g["rows"]]
    if len(users) != len(set(users)):
        raise ValueError("Overlapping question")


def spec(role):
    check_sets()
    return {
        "role": role,
        "source": read(LAB / SOURCE / "export.json")["digest"]
        if role == "small"
        else MODELS[role][1],
        "panels": {k: digest(groups(k)) for k in N},
        "sites": list(SITES.get(role, ())),
        "limit": LIMIT,
        "version": 1,
    }


def tokens(tok, families):
    ids, actions = [], []
    for g in families:
        texts = [encode(tok, r)[0] for r in g["rows"]]
        diff = []
        for x, y in zip(texts[::2], texts[1::2], strict=True):
            changes = [(a, b) for a, b in zip(x, y, strict=True) if a != b]
            if len(changes) != 1:
                raise ValueError("Unmatched intervention tokens")
            diff.append(changes[0])
        if diff[0] != diff[1]:
            raise ValueError("Different changes")
        options = [tok.encode(" " + v, add_special_tokens=False) for v in g["letters"]]
        if any(len(o) != 1 for o in options):
            raise ValueError("Action must have one token")
        ids.extend(texts)
        actions.extend([[o[0] for o in options]] * 4)
    return ids, actions


def batch(tok, families):
    import torch

    ids, actions = tokens(tok, families)
    width = max(map(len, ids))
    return (
        torch.tensor(
            [x + [tok.pad_token_id] * (width - len(x)) for x in ids], device="cuda"
        ),
        torch.tensor([len(x) - 1 for x in ids], device="cuda"),
        torch.tensor(actions, device="cuda"),
    )


@contextmanager
def swap(layer):
    """Exchange one attention branch within each pair, with gradients through both sides."""

    def exchange(module, args, output):
        if output.shape[0] % 4:
            raise ValueError("Split family")
        return output.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)

    handle = layer.self_attn.o_proj.register_forward_hook(exchange)
    try:
        yield
    finally:
        handle.remove()


def choice_loss(scores, options):
    """Negative log probability that the first token belongs to either option."""
    import torch

    return (
        torch.logsumexp(scores, dim=1)
        - torch.logsumexp(scores.gather(1, options), dim=1)
    ).mean()


def margins(engine, inputs, *, choices=False):
    import torch

    ids, last, options = inputs
    h = backbone_of(engine)(input_ids=ids, use_cache=False).last_hidden_state
    h = h[torch.arange(len(h), device=h.device), last]
    # Two rows of the shared vocabulary head suffice for the decision margin.
    logits = (engine.model.lm_head.weight[options].float() * h[:, None, :].float()).sum(
        -1
    )
    margin = (logits[:, 0] - logits[:, 1]).reshape(-1, 4)
    if choices:
        return margin, choice_loss(engine.model.lm_head(h).float(), options)
    return margin


def effect(g, base, patched):
    sign = 1 if g["rows"][0]["gold"] == g["letters"][0] else -1
    shifts = [p - b for b, p in zip(base, patched, strict=True)]
    sensitive = sign * (shifts[1] - shifts[0]) / 2
    neutral = sign * (shifts[3] - shifts[2]) / 2
    return sensitive, neutral, sensitive - neutral


def score(families, base, patched):
    return [effect(g, b, p) for g, b, p in zip(families, base, patched, strict=True)]


def pick(role, records):
    by_site = {}
    for i in SITES[role]:
        values = score(groups("map"), records["base"], records[str(i)])
        by_site[i] = mean(v[-1] for v in values)
    return max(by_site, key=by_site.get)


def measure(engine, split, sites):
    import torch

    rows = groups(split)
    values = {k: [] for k in ("base", *map(str, sites))}
    with torch.inference_mode():
        for j in range(0, len(rows), 6):
            inputs = batch(engine.tok, rows[j : j + 6])
            base = margins(engine, inputs)
            values["base"].extend(base.tolist())
            for site in sites:
                with swap(layers_of(engine)[site]):
                    values[str(site)].extend(margins(engine, inputs).tolist())
            if not torch.equal(base, margins(engine, inputs)):
                raise ValueError("Failed intervention rollback")
    return values


def free(engine, families=None):
    rows = [
        r for g in (groups("test") if families is None else families) for r in g["rows"]
    ]
    results = []
    for j in range(0, len(rows), 24):
        prompts = [(q["system"], q["user"]) for q in rows[j : j + 24]]
        answers = engine.generate(prompts, LIMIT)
        for text, n, done in answers:
            results.append([text.strip() if done else "", int(n), bool(done)])
    return results


def hits(results, families=None):
    answers = [
        (r["gold"], g["letters"])
        for g in (groups("test") if families is None else families)
        for r in g["rows"]
    ]
    valid, ok = [], []
    for (text, n, done), (gold, letters) in zip(results, answers, strict=True):
        if not (
            type(n) is int
            and type(done) is bool
            and 0 <= n <= LIMIT
            and (done or (n == LIMIT and text == ""))
        ):
            raise ValueError("Invalid response")
        valid.append(done and text.upper() in tuple(letters))
        ok.append(done and text.upper() == gold)
    return valid, ok


def validate(data, role):
    if data["spec"] != spec(role):
        raise ValueError("Mismatched protocol")
    hits(data["answers"])
    if role == "teacher":
        return
    best = pick(role, data["map"])
    if best != data["best"]:
        raise ValueError("Selection changed")
    for k in ("map", "repeat", "fit"):
        if set(data[k]) != {
            "base",
            *(map(str, SITES[role]) if k == "map" else [str(best)]),
        }:
            raise ValueError("Missing site")
        for values in data[k].values():
            if len(values) != len(groups(k)) or not all(
                len(v) == 4 and all(math.isfinite(x) for x in v) for v in values
            ):
                raise ValueError("Incorrect margins")
    if data["training"] != digest(data["fit"]):
        raise ValueError("Changed training data")


def output(role):
    return BASE / (role + ".json")


def checked(role):
    data = read(output(role))
    validate(data, role)
    return data


def run(role):
    data = {"spec": spec(role)}
    if role == "teacher":
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=1536, memory_fraction=0.695)
    else:
        from host_snapshot import fingerprint

        engine = load_checked(SOURCE)[0] if role == "small" else load_engine(role)
        data["tokens"] = digest(tokens(engine.tok, groups("fit")))
        data["evaluation"] = digest(tokens(engine.tok, groups("test"))[0])
        data["map"] = measure(engine, "map", SITES[role])
        best = pick(role, data["map"])
        data["best"] = best
        print(role, "selected", best, flush=True)
        data["repeat"] = measure(engine, "repeat", [best])
        data["fit"] = measure(engine, "fit", [best])
        data["training"] = digest(data["fit"])
        if role == "small" and fingerprint(engine.model) != data["spec"]["source"]:
            raise RuntimeError("Modified student")
    data["answers"] = free(engine)
    validate(data, role)
    write(output(role), data)
    if role == "teacher":
        from entry_rule import run as entry

        entry(role, engine)
    print(role, "test", sum(hits(data["answers"])[1]), flush=True)


def job(role):
    from campaign import Work

    driver = (
        ("./vllm-run", "memory_watch.py") if role == "teacher" else ("./torch-run",)
    )
    deps = (LAB / SOURCE / "export.json",) if role == "small" else ()
    return Work(
        "interchange-" + role, output(role), (*driver, "interchange.py", role), deps
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*ROLES, "teacher"))
    run(parser.parse_args().role)
