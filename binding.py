"""A balanced test of matching a value to a request before calculating a remainder."""

import random
from functools import lru_cache
from itertools import product

from core_eval import SYSTEM
from operands import BUDGET, key, panels, source
from skills_probe import Case, digest
from subtraction import inputs
from teacher_report import scores
from width_study import ROOT as WIDTH

ROOT = WIDTH / "binding"
SPLITS = ("map", "replicate", "stock", "budget")
TESTS = SPLITS[2:]
COUNTS = dict(zip(SPLITS, [12, 24, 32, 32], strict=True))
NAMES = {
    "map": "Alice Bob Emma Mark Jane Peter Anna David",
    "replicate": "Frank John Sarah Daniel Kate Tom Lisa Paul",
    "stock": "Eric Maya George Helen Jack Carol Jenny Mike",
    "budget": "Julia Sam Grace Max Louis Mary Rose Alex",
}
CELLS = tuple(product(range(2), repeat=4))
PROTECTED = ("guard", "half", "light", "placebo")
MARGINS = ("paired", "constant", "relabel", "plain", "unlocked")
FORMS = ("varied", "varfixed", "varshuffle")
GAINS = ("focus", "shift", "reverse") + PROTECTED + MARGINS + FORMS
CUTS = ("trim", "repair", "energy", "sample")
TITLES = {
    "varied": "Varied prompts with teacher",
    "varfixed": "Varied prompts with fixed target",
    "varshuffle": "Varied prompts with shuffle",
    "paired": "Teacher contrasts",
    "constant": "Fixed target",
    "relabel": "Shuffled targets",
    "plain": "Separate fits",
    "unlocked": "No preservation",
    "focus": "Selected heads",
    "shift": "Shifted heads",
    "reverse": "Opposite gain",
    "guard": "Arithmetic projection",
    "half": "Half step",
    "light": "Half projection",
    "placebo": "Permuted projection",
    "trim": "Low sensitivity",
    "repair": "Low sensitivity + refit",
    "energy": "Low energy + refit",
    "sample": "Random + refit",
}


def export(seed, arm):
    return f"bind_{seed}_{arm}"


def models(seed):
    yield source(seed), "2.45B source"
    for arm in (*GAINS, *CUTS):
        yield export(seed, arm), TITLES[arm]


@lru_cache(maxsize=1)
def groups():
    used = {key(*q) for rows in panels().values() for pair in rows for q in pair}
    for rows in inputs().values():
        for t, a, b, d in rows:
            used.update((key(t, a, b), key(t, a, b + d)))
    rng = random.Random(461092)
    out = {}
    for tag in SPLITS:
        batch = []
        for i in range(COUNTS[tag]):
            while True:
                t = rng.randint(66, 99)
                a, b = sorted(rng.sample(range(11, 45), 2))
                if b - a >= 10 and t - a - b >= 10 and key(t, a, b) not in used:
                    used.add(key(t, a, b))
                    break
            people = tuple(rng.sample(NAMES[tag].split(), 2))
            batch.append((people, t, (a, b) if i % 2 else (b, a)))
        out[tag] = tuple(batch)
    return out


def question(tag, t, items, order, target, other, calc, names):
    i, j = order, 1 - order
    if tag in ("map", "replicate"):
        text = (
            f"A warehouse has {t} lamps. {names[i]} requests {items[i]} lamps and {names[j]} requests {items[j]} lamps. "
            f"Only {names[target]}'s order ships. The inspector is {names[other]}."
        )
        ask = ("How many lamps ship?", "How many lamps remain?")[calc]
    elif tag == "stock":
        text = (
            f"There are {t} seats. {names[i]} wants {items[i]} tickets and {names[j]} wants {items[j]} tickets. "
            f"The clerk is {names[other]}. Only the request from {names[target]} is filled."
        )
        ask = ("How many seats are booked?", "How many seats are still free?")[calc]
    elif tag == "budget":
        text = (
            f"The buyer chooses {names[target]} as the only supplier. {names[i]} quotes {items[i]} dollars. "
            f"{names[j]} quotes {items[j]} dollars. The reviewer is {names[other]}. The buyer has {t} dollars."
        )
        ask = (
            "How many dollars does the buyer pay?",
            "How many dollars does the buyer have left?",
        )[calc]
    else:
        raise ValueError(tag)
    return f"{text} {ask} Give only the integer."


def questions(tag):
    out = []
    for family, (names, t, items) in enumerate(groups()[tag]):
        for order, target, other, calc in CELLS:
            label = ("read", "subtract")[calc] + str(target ^ order)
            prompt = question(tag, t, items, order, target, other, calc, names)
            uid = f"bind-{tag}-{family}-{order}{target}{other}{calc}"
            out.append(
                Case(
                    uid,
                    label,
                    prompt,
                    str(t - items[target] if calc else items[target]),
                )
            )
    return out


def protocol(tag):
    return digest((SYSTEM, BUDGET, questions(tag)))


def summarize(tag, record):
    qs = questions(tag)
    hits = scores(record, qs)
    answers = {r["uid"]: r["pred"].strip() if r["done"] else "" for r in record["rows"]}
    results = {
        k: {}
        for k in ("read0", "read1", "subtract0", "subtract1", "read", "subtract", "all")
    }
    flips = [0, 0]
    for i in range(COUNTS[tag]):
        family = qs[i * 16 : i * 16 + 16]
        for role, by_family in results.items():
            part = [q for q in family if role == "all" or q.domain.startswith(role)]
            by_family[i] = int(all(hits[q.uid] for q in part))
        for j in range(0, 16, 4):
            for calc in range(2):
                left, right = [answers[family[j + calc + k].uid] for k in (0, 2)]
                flips[calc] += int(left != right or not left)
    return results, flips


def jobs(seed):
    from campaign import Work
    from skills_probe import LAB
    from width_study import SEEDS

    needs = (LAB / source(seed) / "export.json",)
    if seed != SEEDS[0]:
        needs += (ROOT / str(SEEDS[0]) / "scan.json",)
    yield Work(
        f"binding-scan-{seed}",
        ROOT / str(seed) / "scan.json",
        ("./torch-run", "binding_probe.py", str(seed)),
        needs,
    )
    yield Work(
        f"binding-protect-{seed}",
        ROOT / str(seed) / "protection.json",
        ("./torch-run", "binding_protect.py", str(seed)),
        (ROOT / str(seed) / "scan.json",),
    )
    yield Work(
        "binding-eval-" + source(seed),
        ROOT / source(seed) / "complete.json",
        ("./torch-run", "binding_eval.py", source(seed)),
        (LAB / source(seed) / "export.json",),
    )
    if seed == SEEDS[0]:
        from operand_controls import OUT

        # The same direct-mode teacher handles this before its long deliberation run.
        yield Work(
            "binding-teacher",
            ROOT / "teacher/complete.json",
            ("./vllm-run", "memory_watch.py", "binding_eval.py", "teacher"),
            (OUT / "teacher/complete.json",),
        )


def edits(seed, arms):
    from campaign import Work
    from skills_probe import LAB

    folder = ROOT / str(seed)
    for arm in arms:
        calibration = folder / "calibration.json"
        if arm == "calibrate":
            yield Work(
                f"binding-calibrate-{seed}",
                calibration,
                ("./torch-run", "binding_edit.py", str(seed), arm),
                (folder / "scan.json",),
            )
            continue
        candidate = export(seed, arm)
        needs = (folder / "scan.json",)
        if arm in ("repair", "energy", "sample"):
            needs += (calibration,)
        if arm in PROTECTED:
            needs += (folder / "protection.json",)
        if arm in MARGINS + FORMS:
            needs += (folder / ("forms.json" if arm in FORMS else "margins.json"),)
        marker = LAB / candidate / "binding.json"
        yield Work(
            "build-" + candidate,
            marker,
            ("./torch-run", "binding_edit.py", str(seed), arm),
            needs,
        )
        yield Work(
            "check-" + candidate,
            ROOT / candidate / "complete.json",
            ("./torch-run", "binding_eval.py", candidate),
            (marker,),
        )
