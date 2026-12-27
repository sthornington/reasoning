"""Controlled subtraction probes for locating and restoring a skill after narrowing."""

import random
import re
from functools import lru_cache

from skills_probe import Case, generate_cases
from width_study import ROOT as WIDTH
from width_study import label, parent

ROOT = WIDTH / "subtraction"
COUNTS = {
    "map": 32,
    "fit": 128,
    "replicate": 48,
    "test": 96,
    "unit": 96,
    "difference": 32,
    "repeat": 48,
}
SELECTION = 6
ARMS = ("contrast", "ordinary", "shuffled", "random", "weak")
EVAL = ("test", "unit")


def narrow(seed):
    return label(seed, 5120, "context")


def names(seed):
    return (parent(seed), narrow(seed), *(f"sum_{seed}_{arm}" for arm in ARMS))


@lru_cache(maxsize=1)
def inputs():
    rng = random.Random(5146927)

    def key(total, a, b):
        return total, min(a, b), max(a, b)

    used = {
        key(*map(int, re.findall(r"\d+", q.prompt)))
        for split in ("dev", "fit", "test")
        for q in generate_cases(split, 48, ("inventory",))
    }
    results = {}
    for split, count in COUNTS.items():
        rows = []
        delta = 1 if split == "unit" else 10
        while len(rows) < count:
            a, b = rng.sample(range(12, 39), 2)
            r = rng.randrange(21, 60)
            total = r + a + b
            if total >= 100 or r - delta < 10 or b + delta >= 50:
                continue
            keys = {key(total, a, b), key(total, a, b + delta)}
            if keys & used:
                continue
            used.update(keys)
            rows.append((total, a, b, delta))
        results[split] = tuple(rows)
    return results


def tasks(split):
    out = []
    for i, (total, a, b, delta) in enumerate(inputs()[split]):
        for which in ("after", "before"):
            for j, amount in enumerate((b, b + delta)):
                if split in EVAL:
                    stem = f"A route is {total} km long. A hiker covers {a} km on Saturday and {amount} km on Sunday."
                    when = "Sunday" if which == "after" else "Saturday"
                    prompt = f"{stem} How many kilometers are left at the end of {when}? Give just the integer."
                else:
                    stem = f"A shop had {total} notebooks. It sold {a} on Monday and {amount} on Tuesday."
                    when = "Tuesday" if which == "after" else "Monday"
                    prompt = f"{stem} How many notebooks remained at the end of {when}? Give just the integer."
                gold = total - a - (amount if which == "after" else 0)
                out.append(
                    Case(f"sub-{split}-{which}-{i}-{j}", which, prompt, str(gold))
                )
    return out


def choose(values):
    if len(values) != 26:
        raise ValueError("Expected 26 blocks")
    ranked = sorted(range(len(values)), key=lambda i: -values[i])
    return {
        "top": ranked[:SELECTION],
        "weak": ranked[-SELECTION:],
        "random": random.Random(103369).sample(range(26), SELECTION),
    }


def contrast(x):
    blocks = x.float().reshape(-1, 4, x.shape[-1])
    return (blocks[:, 0] - blocks[:, 1]) - (blocks[:, 2] - blocks[:, 3])


def coefficient(features, targets, ridge=0.1):
    """Dual ridge regression from features to missing residuals."""
    import torch

    if len(features) != len(targets) or ridge <= 0:
        raise ValueError("Mismatched ridge problem")
    x = features.double()
    y = targets.double()
    normal = x @ x.T
    normal.diagonal().add_(ridge * normal.diagonal().mean().clamp_min(1e-12))
    beta = torch.cholesky_solve(y, torch.linalg.cholesky(normal))
    # Keep the large output projection product in float32.
    return beta.float().T @ features.float()


def jobs(seed):
    from campaign import Work, screen

    if seed == 1917:
        required = (screen(narrow(seed)).marker,)
    else:
        required = (screen(narrow(seed)).marker, ROOT / "selection.json")
    restored = ROOT / str(seed) / "restored.json"
    yield Work(
        f"sub-probe-{seed}",
        restored,
        ("./torch-run", "subtraction_probe.py", str(seed)),
        required,
    )
    for name in names(seed):
        need = (restored,) if name.startswith("sum_") else (screen(name).marker,)
        yield Work(
            "sub-free-" + name,
            ROOT / name / "complete.json",
            ("./torch-run", "subtraction_eval.py", name),
            need,
        )
    if seed == 1917:
        yield Work(
            "sub-teacher",
            ROOT / "teacher/complete.json",
            ("./vllm-run", "memory_watch.py", "subtraction_eval.py", "teacher"),
        )
