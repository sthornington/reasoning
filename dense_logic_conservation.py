"""Read-only CPU diagnostic on the archived five-decision development study."""

import math
from pathlib import Path
from statistics import mean
from typing import NamedTuple

import dense_alias as alias
import dense_five_probe as probe
import dense_five_trial as trial
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

src = trial.s
RIDGE = 0.01
TOLERANCE = 0.5
SOURCES = (
    "dense_five.py",
    "dense_five_probe.py",
    "dense_five_trial.py",
    "logic_groups.py",
    "dense_alias.py",
    "dense_alias_trial.py",
)
CODE = "991cb18fcd157a76477bbf6b483da799ac4daa73857f90e054e9661705e98eab"
RECORDS = "b177c7cd366bdc88c7167beff50d302a172a4f83d7e4745dea2ea2fc9e467083"
SETTINGS = "1c7d8cfd16e7c7c8f35932ae243b24900545af34e6e3d6c604061699f82cf54a"
FOLDS = "1c21654d47059c5bedbae37046d334ef1f43507707b7ac431bcb3484278a0b11"


class Sample(NamedTuple):
    group: int
    position: int
    negative: bool
    changes: tuple


def pair(group, names, first, second):
    """Reference construction for scoring only. The model sees each row alone."""
    before, after = (alias.signs((names, None, claims)) for claims in (first, second))
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    if len(changed) != 1 or len(before) != 4 or len(set(names)) != 4:
        raise ValueError("Expected one changed clue")
    j = changed[0]
    left, right = before[j], after[j]
    delta = difference(alias.g.counts(before), alias.g.counts(after))
    if (
        left[1] != right[1]
        or len(left[0]) != len(right[0])
        or sorted(delta) != [-1, 0, 0, 1]
    ):
        raise ValueError("Expected one conserved transfer")
    return Sample(group, j, left[1], delta)


def difference(a, b):
    return tuple(y - x for x, y in zip(a, b, strict=True))


def expected(logits):
    if len(logits) != 5 or not all(map(math.isfinite, logits)):
        raise ValueError("Expected five finite count scores")
    maximum = max(logits)
    weights = [math.exp(v - maximum) for v in logits]
    return sum(i * w for i, w in enumerate(weights)) / sum(weights)


def measure(cases, deltas):
    """Count ties as failures. Group rotated or renamed copies together."""
    groups = {}
    forward = reverse = calibrated = stable = 0
    for c, d in zip(cases, deltas, strict=True):
        if len(d) != 4 or not all(map(math.isfinite, d)):
            raise ValueError("Bad count changes")
        pos = d[c.changes.index(1)]
        neg = d[c.changes.index(-1)]
        fixed = [x for x, y in zip(d, c.changes, strict=True) if not y]
        correct = pos > max(fixed) and neg < min(fixed)
        forward += correct
        reverse += neg > max(fixed) and pos < min(fixed)
        stable += all(abs(x) < TOLERANCE for x in fixed)
        calibrated += all(abs(x) < TOLERANCE for x in difference(d, c.changes))
        groups[c.group] = groups.get(c.group, True) and correct
    return (forward, reverse, calibrated, stable), {
        g for g, all_correct in groups.items() if all_correct
    }


def summarize(cases, deltas):
    counts, groups = measure(cases, deltas)
    return (*counts, len(groups))


def wins(cases, values):
    return measure(cases, values)[1]


def contrasts(scores):
    """Remove common logits, then form the changes of the four candidate rows."""
    if len(scores) % 8:
        raise ValueError("Incomplete pair")
    centered = []
    for vector in scores:
        offset = mean(vector)
        centered.append(tuple(v - offset for v in vector))
    return [
        [difference(centered[j], centered[j + 4]) for j in range(i, i + 4)]
        for i in range(0, len(scores), 8)
    ]


def changes(scores, fn):
    values = [fn(s) for s in scores]
    if len(values) % 8:
        raise ValueError("Incomplete counts")
    return [
        difference(values[i : i + 4], values[i + 4 : i + 8])
        for i in range(0, len(values), 8)
    ]


def dot(x, y):
    return sum(u * v for u, v in zip(x, y, strict=True))


def fit(x, y, shift=0):
    """Ridge on five logit changes. Rotate only the training targets for control."""
    if not x or len(x) != len(y):
        raise ValueError("Unmatched fit")
    gram = [[0.0] * 6 for _ in range(5)]
    for xs, ys in zip(x, y, strict=True):
        if len(xs) != 4 or len(ys) != 4:
            raise ValueError("Missing candidates")
        for i, vector in enumerate(xs):
            if len(vector) != 5 or not all(map(math.isfinite, vector)):
                raise ValueError("Invalid count vector")
            target = ys[(i + shift) % 4]
            for j, a in enumerate(vector):
                for k, b in enumerate(vector):
                    gram[j][k] += a * b
                gram[j][5] += a * target
    penalty = RIDGE * mean(gram[j][j] for j in range(5))
    if not penalty > 0:
        raise ValueError("Constant scores")
    for j in range(5):
        gram[j][j] += penalty
    # The regularized Gram matrix is positive definite.
    for j in range(5):
        pivot = gram[j][j]
        gram[j] = [v / pivot for v in gram[j]]
        for k in range(5):
            if j != k:
                gram[k] = [
                    a - gram[k][j] * b for a, b in zip(gram[k], gram[j], strict=True)
                ]
    return tuple(r[-1] for r in gram)


def crossfit(x, y, folds, shift=0):
    """One held-out structure family per fold, with all four rotations together."""
    if (
        not x
        or len(x) % 4
        or len(x) != len(y)
        or sorted(j for f in folds for j in f) != list(range(len(x) // 4))
    ):
        raise ValueError("Overlapping or missing groups")
    result = [None] * len(x)
    for fold in folds:
        train = [j for j in range(len(x)) if j // 4 not in fold]
        axis = fit([x[j] for j in train], [y[j] for j in train], shift)
        for g in fold:
            for j in range(4 * g, 4 * g + 4):
                result[j] = tuple(dot(r, axis) for r in x[j])
    if None in result:
        raise ValueError("Incomplete fold")
    return result


def verify_structures(cases, folds, parts):
    """Collapse order and letter aliases before checking structural separation."""
    assignment = {g: i for i, fold in enumerate(folds) for g in fold}
    owners = {}
    for i in range(0, len(cases), 4):
        names = tuple(n for n, _ in cases[i : i + 4])
        key = alias.g.signature(alias.signs((names, None, cases[i][1])))
        fold = assignment[i // 32]
        if owners.setdefault(key, fold) != fold:
            raise ValueError("A discovery structure occurs in multiple folds")
    held = {alias.g.signature(alias.signs(item)) for item in parts}
    if len(owners) != 9 or len(held) != 17 or held.intersection(owners):
        raise ValueError("Changed or overlapping structures")


def unpack(batch):
    scores = [tuple(s[2:7]) for _, _, s in batch]
    for vector in scores:
        expected(vector)
    return scores


def records():
    # Pin complete input snapshots, including settings, adapter IDs and prompt hashes.
    files = [src.OBSERVED, *(trial.marker(k) for k in trial.ORDER)]
    docs = [read(p) for p in files]
    folds = probe.split()
    if (
        digest([checksum(Path(p)) for p in SOURCES]) != CODE
        or digest((RIDGE, TOLERANCE, trial.ORDER)) != SETTINGS
        or digest(folds) != FOLDS
        or digest(docs) != RECORDS
        or any(digest(d["data"]) != d["digest"] for d in docs)
    ):
        raise ValueError("Changed source, settings, folds or development captures")
    cases = src.training()
    data, cfg = docs[0]["data"], docs[0]["config"]
    if cfg["training"] != digest(cases):
        raise ValueError("Changed discovery inputs")
    target = src.teacher(cases, lambda k, _: data[k], cfg["bonus"])
    if digest(target) != data["targets"]:
        raise ValueError("Changed earlier controller")
    prompts = src.compressed(cases)
    student = unpack(src.unpack(prompts, data["student"]))
    discovery = []
    for i in range(0, len(cases), 8):
        names = tuple(n for n, _ in cases[i : i + 4])
        first, second = cases[i][1], cases[i + 4][1]
        if cases[i : i + 8] != [(n, c) for c in (first, second) for n in names]:
            raise ValueError("Reordered candidates")
        discovery.append(pair(i // 32, names, first, second))
    for i in range(0, len(discovery), 4):
        if {c.position for c in discovery[i : i + 4]} != set(range(4)):
            raise ValueError("Unmatched rotations")

    parts = trial.p.inputs()
    verify_structures(cases, folds, parts)
    ps = trial.prompts(parts)
    if len(parts) != 204 or set(ps) & set(prompts):
        raise ValueError("Overlapping discovery and check prompts")
    # The second requested count repeats the first two count prompts exactly.
    held = []
    for i in range(0, len(parts), 4):
        if ps[i * 4 : i * 4 + 8] != ps[i * 4 + 8 : i * 4 + 16]:
            raise ValueError("Changed second request")
        a, b = parts[i : i + 2]
        if a[0] != b[0]:
            raise ValueError("Different candidates")
        held.append(pair((i // 4) % 17, a[0], a[2], b[2]))
    if held[:17] != held[17:34] or held[:17] != held[34:]:
        raise ValueError("Changed renaming")
    saved = {}
    case_digest = digest(parts)
    for k, doc in zip(trial.ORDER, docs[1:], strict=True):
        if case_digest != doc["config"]["case"] or doc["config"]["key"] != k:
            raise ValueError("Changed check inputs")
        scores = unpack(src.unpack(ps, doc["data"]["count"]))
        saved[k] = [s for j, s in enumerate(scores) if j % 16 < 8]
    if saved[trial.RESET] != saved[trial.BASE]:
        raise ValueError("Rollback failed")
    return discovery, student, target, folds, held, saved


def hard(v):
    return max(range(5), key=v.__getitem__)


def report():
    if not src.OBSERVED.exists() or not trial.marker(trial.RESET).exists():
        return []
    cases, student, target, folds, held, saved = records()
    x = contrasts(student)
    y = changes(target, hard)
    soft = changes(student, expected)
    results = [
        ("Largest score", changes(student, hard)),
        ("Expected count", soft),
        ("Fitted direction", crossfit(x, y, folds)),
        ("Cycled targets", crossfit(x, y, folds, 1)),
        ("Earlier controller", y),
    ]
    lines = [
        "### Which candidates gain or lose a true statement?",
        "",
        "This exploratory check reuses the earlier five-decision study. One candidate replaces another in one clue. One candidate gains a true statement, one loses one and two stay unchanged. The student receives each assumed candidate separately, without the requested total. Each row uses the five count scores alone.",
        "",
        "Rank requires the gaining and losing candidates to have the unique largest and smallest changes. Reverse counts the opposite ranking. Calibrated requires all four changes within half a count of their targets. Stable requires only the two unchanged candidates within that tolerance. All requires correct ranking on all four rotations of a group.",
        "",
        "| Discovery | Rank /192 | Reverse | Calibrated | Stable | All /48 |",
        "|---|---:|---:|---:|---:|---:|",
        *(row(k, *summarize(cases, v)) for k, v in results),
        "",
        "Expected count weights zero through four by their softmax probabilities. The fitted direction predicts changes in the earlier controller’s winning count from centered score changes, with ridge penalty 0.01 times the mean Gram diagonal. Each fold leaves out eight groups and all their rotations. The 48 groups use only nine distinct clue structures, each confined to one fold. The control cycles training targets by one candidate. The earlier controller had already seen discovery data.",
        "",
        "| Changed clue | Rank /48 | Reverse | Calibrated | Stable |",
        "|---|---:|---:|---:|---:|",
    ]
    for j in range(4):
        ids = [i for i, c in enumerate(cases) if c.position == j]
        lines.append(
            row(j + 1, *summarize([cases[i] for i in ids], [soft[i] for i in ids])[:4])
        )
    polarity = []
    for negative in (False, True):
        ids = [i for i, c in enumerate(cases) if c.negative == negative]
        count = summarize([cases[i] for i in ids], [soft[i] for i in ids])[0]
        polarity.append(f"{count}/{len(ids)}")
    lines += [
        "",
        f"Expected counts rank both changes correctly on {polarity[0]} positive clues and {polarity[1]} negated clues. These groups differ in structure. Tracking an added or removed name and the sign of a single clue could give the right ranking without counting the other statements.",
        "",
        "The position rows use expected counts in the original student. Each position occurs once per group and the other clues rotate too. The final comparison fits once on all discovery groups and scores the same 17 other development structures under three sets of names. Each adapter uses expected counts. All three requires correct rankings on every presentation. Gained and lost compare those structures with the unedited expected count. The repeated instruction with another requested count gives identical count prompts and is counted once.",
        "",
        "| Check | Letters /17 | Names /17 | Fixed /17 | All three /17 | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    raw = saved[trial.BASE]
    checks = [
        ("Largest score", changes(raw, hard)),
        ("Expected count", changes(raw, expected)),
    ]
    for label, shift in (("Fitted direction", 0), ("Cycled targets", 1)):
        axis = fit(x, y, shift)
        checks.append((label, changes(raw, lambda r, axis=axis: dot(r, axis))))
    for arm in trial.fit.ARMS:
        checks.append((arm + " adapter", changes(saved[arm], expected)))
    base = wins(held, changes(raw, expected))
    for label, values in checks:
        per_form = [
            summarize(held[i : i + 17], values[i : i + 17])[0] for i in (0, 17, 34)
        ]
        hit = wins(held, values)
        lines.append(row(label, *per_form, len(hit), len(hit - base), len(base - hit)))
    return [
        *lines,
        "",
        "These are restricted score comparisons on the earlier 1.52 GB uniform student. Ranking alone does not recover absolute counts or establish an independent puzzle solution. The 120B reference and the later Joint deployments are outside this check.",
        "",
    ]


if __name__ == "__main__":
    print("\n".join(report()))
