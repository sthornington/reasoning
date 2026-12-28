"""Compare reading an answer with reading both inputs to its last operation."""

import random
import re
from collections import Counter

import digit_geometry as g
from inquiry import write
from skills_probe import digest
from width_study import read

f = g.f
DONE = f.ROOT / "parts.json"
SEED = 387362
KEYS = ("subtotal", "operand", "both", "direct", "combined", "control")
PERM = random.Random(SEED).sample(range(10), 10)


def labels(rows):
    out = []
    for prompt, work, answer in rows:
        rec = re.search(r"=(-?\d+)\. (-?\d+)([+-]\d+)$", work)
        if not rec:
            raise ValueError("Missing last operation")
        subtotal, left, right = map(int, rec.groups())
        if (
            subtotal != left
            or subtotal + right != int(answer)
            or abs(right) != int(re.findall(r"\d+", prompt)[-1])
        ):
            raise ValueError("Inconsistent last operation")
        out.append((left % 10, right % 10, int(answer) % 10))
    for start in range(0, len(out), 100):
        if Counter((x, y) for x, y, _ in out[start : start + 100]) != Counter(
            (i, j) for i in range(10) for j in range(10)
        ):
            raise ValueError("Unbalanced final operation")
    return out


def predict(x, train, test):
    import torch
    import torch.nn.functional as F

    if (
        len(x) != len(train)
        or len(x) not in (200, 400)
        or len(test) == 0
        or train.shape[1] != 3
    ):
        raise ValueError("Incomplete split")
    targets = F.one_hot(train, 10).float().flatten(1)
    logits = f.decode(x, targets, test)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite fit")
    return logits.view(len(test), 3, 10).argmax(2)


def score(pred, actual):
    import torch

    if pred.shape != actual.shape or pred.shape != (400, 3):
        raise ValueError("Mismatched prediction set")
    s, x, y = pred.T
    left, right, gold = actual.T
    if not torch.equal((left + right) % 10, gold):
        raise ValueError("Invalid component labels")
    both = (s == left) & (x == right)
    hit = {
        "subtotal": s == left,
        "operand": x == right,
        "both": both,
        "direct": y == gold,
        "combined": (s + x) % 10 == gold,
        "control": (torch.tensor(PERM, device=s.device)[s] + x) % 10 == gold,
    }
    return {k: f.accuracy(v.long().tolist(), [1] * 400) for k, v in hit.items()}


def cross(states, answers):
    import torch

    if len(states) != 400 or len(answers) != 400:
        raise ValueError("Missing calibration cases")
    preds = torch.cat(
        [
            predict(states[200:], answers[200:], states[:200]),
            predict(states[:200], answers[:200], states[200:]),
        ]
    )
    return score(preds, answers)


def config():
    return {
        "version": 1,
        "calibration": g.config(),
        "permutation": PERM,
        "targets": digest(labels(f.cases()[:400])),
    }


def validate(stats):
    if set(stats) != set(map(str, f.SITES)):
        raise ValueError("Missing layer")
    for table in stats.values():
        if set(table) != set(f.POSITIONS):
            raise ValueError("Missing position")
        for entry in table.values():
            if set(entry) != set(KEYS):
                raise ValueError("Missing classifier")
            for arr in entry.values():
                if len(arr) != 4 or any(
                    not (0 <= n <= 100 and max(0, n - 50) <= p <= n // 2)
                    for n, p in arr
                ):
                    raise ValueError("Incorrect accuracy")
            for k in ("subtotal", "operand", "combined"):
                if any(
                    any(i > j for i, j in zip(a, b, strict=True))
                    for a, b in zip(entry["both"], entry[k], strict=True)
                ):
                    raise ValueError("Contradictory component count")


def checked():
    rec = read(DONE)
    if rec["config"] != config() or digest(rec["data"]) != rec["digest"]:
        raise ValueError("Changed replay")
    validate(rec["data"])
    return rec["data"]


def run():
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    cfg = config()
    answers = torch.tensor(labels(f.cases()[:400]))
    stored = load_file(str(f.TRAIN), device="cpu")
    data = {}
    for i in f.SITES:
        x = stored[f"states.{i}"].float()
        data[str(i)] = {
            pos: cross(x[:, j], answers) for j, pos in enumerate(f.POSITIONS)
        }
    validate(data)
    if cfg != config():
        raise ValueError("Changed weights")
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    checked()


def job():
    from campaign import Work

    return Work("digit-parts", DONE, ("./torch-run", "digit_parts.py"), (f.DONE,))


def table(data):
    lines = [
        "| Layer | Input | Subtotal | Signed operand | Both | Direct answer | External sum | Permuted sum |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    stages = ("Question", "With calculation", "Also earlier digits")
    for i in f.SITES:
        for pos, stage in zip(f.POSITIONS, stages, strict=True):
            entry = data[str(i)][pos]
            nums = [str(sum(n for n, _ in entry[k])) for k in KEYS]
            lines.append(f"| {i} | {stage} | " + " | ".join(nums) + " |")
    return [*lines, ""]


def report():
    if not DONE.is_file():
        return []
    return [
        "## Can we read both inputs to the last operation?",
        "",
        (
            "We used 400 calibration questions and held out each of two calculation lengths in turn. "
            "Each length includes all 100 combinations of subtotal and signed operand digits once per operation. "
            "We fit three linear classifiers to the same activations entering each down projection in the 1.71B model. "
            "They predict the units digits of the subtotal, the signed final operand and the answer. "
            "The supplied work explicitly includes both numbers. It ends just before the result."
        ),
        "",
        (
            "Each score counts successes out of 400. Both means the two input predictions were correct together. "
            "The external sum adds them modulo ten, so errors can cancel. The control permutes subtotal classes "
            "before addition and leaves one of ten digits unchanged. The model receives no credit for these probes or the addition."
        ),
        "",
        *table(checked()),
    ]


if __name__ == "__main__":
    run()
