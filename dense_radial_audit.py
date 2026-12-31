"""CPU replay of a token-dependent depth correction on two archived captures."""

import math
import mmap
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import rule_chain_states as wide
import rule_gaps as narrow
from binding_portable import checksum
from followups import row
from inquiry import ROOT, write
from skills_probe import digest
from width_study import read

DONE = ROOT / "dense-radial-audit.json"
START = "**Could a change in residual scale replace part of block 11?**"
ALPHA = -0.25
HIDDEN = 3072
ARMS = ("Delete", "Fixed", "Constant", "Shuffle", "Reverse")
SIZES = {"3.25B": (8448, wide.TRACE), "2.39B": (4864, narrow.STATES)}
PINS = {
    "3.25B": "98dc660b932b96ad89246af9a7a87000e517f41693477e54506502a5692c5f75",
    "2.39B": "feb56b96145c7a4ce640c648406a180c59a2968d9b3d8c421f1518c4d633e6d5",
}
COUNTS = {
    "general earlier": 168,
    "general opening": 8,
    "tools earlier": 216,
    "tools opening": 12,
    "tools later": 91,
    "logic earlier": 504,
    "logic opening": 24,
    "logic pairs": 12,
    "logic centered": 12,
}


def sources():
    # Both upstream validators check the capture against the exact local inputs.
    # Only the 44 original fitting histories enter this analysis.
    rows = wide.checked()
    data = narrow.checked()
    chain = read(wide.DONE)
    traces = {"3.25B": chain["trace"], "2.39B": data["states"]}
    if traces != PINS or rows != [r for r in narrow.config()[1] if r[1] == "fit"]:
        raise ValueError("Unexpected traces or mismatched calibration histories")
    return {
        "program": checksum(Path(__file__)),
        "traces": traces,
        "models": {
            "3.25B": chain["config"]["source"],
            "2.39B": read(narrow.DONE)["config"]["model"],
        },
        "manifests": [checksum(p) for p in (wide.DONE, narrow.DONE, narrow.t.DONE)],
        "calibration": digest(rows),
        "alpha": ALPHA,
    }, rows


@dataclass(frozen=True)
class Sample:
    prompt: int
    fold: int
    group: str
    xx: float
    xy: float
    yy: float
    scale: float
    # Only logic openings need vectors for within-pair contrasts.
    vectors: tuple = ()


def sample(prompt, fold, group, early, x, after):
    """Predict the missing update y by scale * x, where x is the block 10 output."""
    if not len(x) or not len(x) == len(early) == len(after):
        raise ValueError("Invalid state width")
    y = [a - b for a, b in zip(after, x)]
    xx, xy, yy = math.sumprod(x, x), math.sumprod(x, y), math.sumprod(y, y)
    if not xx > 0 or not math.isfinite(xx + xy + yy):
        raise ValueError("Invalid residual")
    scale = ALPHA * (1 - math.sumprod(early, x) / xx)
    if not math.isfinite(scale):
        raise ValueError("Invalid projection")
    vectors = (list(x), y) if group == "logic opening" else ()
    return Sample(prompt, fold, group, xx, xy, yy, scale, vectors)


def decode(buf, width, rows):
    # Each prompt stores 20 blocks, each with all sampled FFN rows then residuals.
    offset = 0
    seen = Counter()
    for i, (kind, split, seq, indices, n) in enumerate(rows):
        if split != "fit" or indices.count(len(seq) - n) != 1:
            raise ValueError("Unexpected split or answer boundary")
        fold = (seen[kind] if kind == "tools" else seen[kind] // 2) % 2
        seen[kind] += 1
        stride = (width + HIDDEN) * len(indices)
        for j, position in enumerate(indices):
            step = position - (len(seq) - n)
            stage = "earlier" if step < 0 else "later" if step > 0 else "opening"
            begin = offset + width * len(indices) + j * HIDDEN
            states = []
            for site in (5, 10, 11):
                start = begin + (site - 5) * stride
                states.append(buf[start : start + HIDDEN])
            yield sample(i, fold, f"{kind} {stage}", *states)
        offset += 20 * stride
    if offset != len(buf):
        raise ValueError("Wrong trace length")


def controls(samples):
    """Fit one constant on the opposite fold and permute gates within each cell."""
    constants = []
    for test in range(2):
        fit = [s for s in samples if s.fold != test]
        if not fit:
            raise ValueError("Missing training fold")
        constants.append(math.fsum(s.xy for s in fit) / math.fsum(s.xx for s in fit))
    groups = defaultdict(list)
    for i, s in enumerate(samples):
        groups[s.group, s.fold].append(i)
    shuffled = [None] * len(samples)
    for ids in groups.values():
        # A half rotation moves whole prompts when lengths match and whole logic
        # pairs together. Tool continuations vary in length, so rotate their rows.
        for j, i in enumerate(ids):
            donor = ids[(j + len(ids) // 2) % len(ids)]
            if samples[i].prompt == samples[donor].prompt:
                raise ValueError("Reused own gate")
            shuffled[i] = samples[donor].scale
    return constants, [
        (0.0, s.scale, constants[s.fold], gate, -s.scale)
        for s, gate in zip(samples, shuffled, strict=True)
    ]


def pair_energy(vectors):
    """Squared changes across adjacent logic prompts, raw and centered by fold."""
    if not vectors or len(vectors) % 2:
        raise ValueError("Expected complete pairs")
    pairs = [
        [b - a for a, b in zip(left, right, strict=True)]
        for left, right in zip(vectors[::2], vectors[1::2])
    ]
    mean = [math.fsum(col) / len(pairs) for col in zip(*pairs, strict=True)]
    raw = math.fsum(math.sumprod(v, v) for v in pairs)
    centered = math.fsum((u - m) ** 2 for v in pairs for u, m in zip(v, mean))
    return raw, centered


def score(samples):
    constants, scales = controls(samples)
    counts = Counter(s.group for s in samples)
    total = {group: [0.0] * len(ARMS) for group in COUNTS}
    for s, weights in zip(samples, scales, strict=True):
        for j, w in enumerate(weights):
            total[s.group][j] += s.yy - 2 * w * s.xy + w * w * s.xx
    for fold in range(2):
        pairs = [
            (s, w) for s, w in zip(samples, scales) if s.vectors and s.fold == fold
        ]
        if len(pairs) != 12 or any(
            b.prompt != a.prompt + 1 for (a, _), (b, _) in zip(pairs[::2], pairs[1::2])
        ):
            raise ValueError("Lost a logic pair")
        for j in range(len(ARMS)):
            errors = [[y - w[j] * x for x, y in zip(*s.vectors)] for s, w in pairs]
            for group, value in zip(
                ("logic pairs", "logic centered"), pair_energy(errors)
            ):
                total[group][j] += value
                if j == 0:
                    counts[group] += len(pairs) // 2
    if counts != COUNTS or any(not v[0] > 0 for v in total.values()):
        raise ValueError("Incomplete or empty score groups")
    return {
        "constant": constants,
        "relative": {k: [v / values[0] for v in values] for k, values in total.items()},
    }


def checked():
    doc = read(DONE)
    data = doc["data"]
    if (
        doc["config"] != sources()[0]
        or digest(data) != doc["digest"]
        or set(data) != set(SIZES)
    ):
        raise ValueError("Changed radial audit")
    for stats in data.values():
        values = stats["relative"]
        if (
            len(stats["constant"]) != 2
            or not all(map(math.isfinite, stats["constant"]))
            or set(values) != set(COUNTS)
            or any(
                len(v) != len(ARMS)
                or v[0] != 1
                or not all(0 <= e < math.inf for e in v)
                for v in values.values()
            )
        ):
            raise ValueError("Incomplete radial results")
    return data


def run():
    if sys.byteorder != "little":
        raise ValueError("Expected a little-endian host")
    cfg, rows = sources()
    data = {}
    for label, (width, path) in SIZES.items():
        with (
            path.open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m,
            memoryview(m).cast("f") as buf,
        ):
            data[label] = score(list(decode(buf, width, rows)))
    if cfg != sources()[0]:
        raise ValueError("Sources changed during audit")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


def report():
    if not DONE.is_file():
        return []
    results = checked()
    gap = max(
        abs(v[1] - v[3]) for data in results.values() for v in data["relative"].values()
    )
    lines = [
        START,
        "",
        (
            "This exploratory CPU replay reuses 1,023 sampled positions from 44 training prompts at each width. "
            "Fixed projects the change from block 5 to block 10 onto the block 10 state and subtracts one quarter of that projection. "
            "The coefficient was chosen after inspecting these traces. No model was exported and no decisions were measured."
        ),
        "",
        (
            "Each entry is squared error relative to deleting block 11, in percent. Lower is better. "
            "Constant fits one scale on the opposite half of the prompts at each width. Shuffle rotates the fixed scales between prompts within each task, stage and half. "
            "Reverse changes the sign. Centered removes the mean paired change separately in each half. The two logic contrasts use the same twelve pairs."
        ),
        "",
        (
            f"The largest absolute gap between Fixed and Shuffle is {100 * gap:.3f} percentage points. "
            "The last column ranks the five methods by unrounded error, lowest first, using their initials."
        ),
        "",
        row("Source", "Group", "Count", *ARMS, "Rank"),
        "|---|---|" + "---:|" * (len(ARMS) + 1) + "---|",
    ]
    for label, data in results.items():
        for key, n in COUNTS.items():
            v = data["relative"][key]
            rank = " ".join(
                ARMS[i][0] for i in sorted(range(len(v)), key=v.__getitem__)
            )
            lines.append(row(label, key, n, *(f"{100 * x:.2f}" for x in v), rank))
    return [*lines, ""]


def jobs():
    from campaign import Work

    yield Work(
        "dense-radial-audit",
        DONE,
        ("python3", "-B", "dense_radial_audit.py"),
        (wide.DONE, narrow.DONE, narrow.t.DONE, wide.TRACE, narrow.STATES),
    )


if __name__ == "__main__":
    run()
    print("\n".join(report()))
