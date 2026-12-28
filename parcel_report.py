"""Aggregate verified routing diagnostics and the stages of interactive play."""

import re
from statistics import mean

import parcel_fit as p
from followups import row
from width_study import read


def stages(records, layouts):
    first = two = closed = valid = won = 0
    available = True
    for record, (keys, mapping, target) in zip(records, layouts, strict=True):
        moves = record["moves"]
        first += int(bool(moves))
        if len(moves) != 2:
            if record["correct"] or "final" in record:
                raise ValueError("Unreached game answer")
            continue
        two += 1
        closed += int(record["done"])
        won += int(record["correct"])
        if "final" not in record:
            available = False
            continue
        expected = "".join(keys[mapping.index(c)] for c in target)
        text = record["final"]
        if (record["done"] and text == expected) != record["correct"] or (
            not record["done"] and text
        ):
            raise ValueError("Incorrect game score")
        valid += int(sorted(text) == sorted(keys))
    if not 0 <= won <= closed <= two <= first <= len(records):
        raise ValueError("Invalid game funnel")
    return [len(records), first, two, closed, valid if available else "–", won]


def separators(records, layouts):
    """Diagnostic only. Never modify the game transcript or the actual win count."""
    strict = valid = correct = 0
    for record, (keys, mapping, target) in zip(records, layouts, strict=True):
        if len(record["moves"]) != 2 or not record["done"]:
            continue
        if "final" not in record:
            return None
        text = record["final"]
        expected = "".join(keys[mapping.index(c)] for c in target)
        if (text == expected) != record["correct"]:
            raise ValueError("Strict answer mismatch")
        strict += int(record["correct"])
        # Exactly three uppercase letters, optionally separated by spaces or commas.
        if re.fullmatch(r"[A-Z](?:(?: +|, *)?[A-Z]){2}", text):
            letters = text.replace(" ", "").replace(",", "")
            valid += int(sorted(letters) == sorted(keys))
            correct += int(letters == expected)
    if not strict <= correct <= valid <= len(records):
        raise ValueError("Invalid separator counts")
    return [len(records), strict, valid, correct, correct - strict, valid - correct]


def report():
    import layer_reserve as z
    import work_repeat as r

    table, diagnostics = [], []
    for label, marker, checked, layouts in (
        ("Main", z.marker, z.checked, z.live.layouts()),
        ("Repeat", r.marker, r.checked, r.panel()[1]),
    ):
        names = (
            "teacher",
            z.t.INTACT,
            z.t.BASE,
            "order-intact-mapped",
            "delta-intact-full",
            "stream-cut-change",
            "stream-cut-common",
            p.PARENT,
            *z.trajectory.FILES,
            *p.ARMS,
        )
        for k in names:
            if not marker(k).exists():
                continue
            verified = checked(k)
            games = read(marker(k))["games"]
            counts = stages(games, layouts)
            won = verified[1] if label == "Main" else verified["wins"]
            if len(won) != counts[-1]:
                raise ValueError("Score mismatch")
            table.append(row(label, z.FILES[k], *counts))
            detail = separators(games, layouts)
            if detail is not None and counts[2]:
                diagnostics.append(row(label, z.FILES[k], *detail))
    if not table:
        return []
    lines = [
        "### At which turn does the student lose the game?",
        "",
        "Each game has three buttons with a fixed one-to-one mapping to three lamps. It takes two distinct tests to identify the mapping. The final answer must name the buttons in the requested lamp order. Each count includes games reaching that stage. Finished means that the final reply ended within budget. Valid order requires each legal letter once. A dash marks an earlier run where the final text was discarded. All scores use the original strict answer rule.",
        "",
        "| Panel | Model | Games | First test | Both tests | Finished | Valid order | Won |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
    if diagnostics:
        lines += [
            "### Did the student know the order but add separators?",
            "",
            "The prompt asks for three letters together. Strict wins remain the official measure. As a separate diagnostic we allow spaces or a comma with optional spaces between uppercase letters. Legal requires exactly one of each button. The extra correct replies failed only on separators. Wrong order counts legal replies in an incorrect order. We defined this check after inspecting the matched 2.69B file on the main panel. Only runs with complete final records appear.",
            "",
            "| Panel | Model | Games | Strict wins | Legal | Correct order | Extra correct | Wrong order |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *diagnostics,
            "",
        ]
    if not p.tasks.TEACHER.exists():
        return lines
    correct, ids, _ = p.tasks.checked()
    lines += [
        "### Can training on missing parcel assignments improve interactive play?",
        "",
        f"The [separate training task](ACTIVATIONS.md#can-a-student-transfer-a-missing-assignment-to-interactive-play) asks which three parcels occupy numbered bays after two assignments are supplied. The 120B teacher answered {correct} of 128 questions correctly within 768 tokens. It solved all four questions in {len(ids)} of 32 groups. Only those complete groups are eligible for fitting. No lamp-game observations or solutions enter the training set.",
        "",
    ]
    if not p.DONE.exists():
        return lines
    data = p.checked()
    used = len(set(p.schedule()[0]))
    effects = []
    for name in p.PANELS:
        a, b = (data["trials"][name][v] for v in ("selected", "random"))
        effects.append(
            row(
                name,
                f"{mean(a):+.3f}",
                f"{mean(b):+.3f}",
                sum(x > y for x, y in zip(a, b, strict=True)),
            )
        )
    scores = []
    for k, tests in data["scores"].items():
        label = z.FILES[k] if k != "cut" else "Cut"
        for name in p.PANELS:
            scores.append(row(label, name, *tests[name]))
    layers = lambda group: ", ".join(map(str, data["sites"][group]))
    lines.extend(
        [
            f"Training used {used} distinct groups. Selected layers were {layers('selected')}. The control used {layers('random')}. Swap the final input to each selected down projection between prompts that differ in one assignment. The score measures the drop in the correct letter's log odds against the two alternatives when the answer should change, less the absolute disruption when it should stay fixed. Higher values indicate more selective effects. Discovery also supplied the choice of layers.",
            "",
            "| Panel | Selected | Random | Groups beating random /12 |",
            "|---|---:|---:|---:|",
            *effects,
            "",
            "Each weight edit keeps the parent adapter size. The probe asks for one letter, counting a decision only if the top token over the whole vocabulary is correct. Change and Stable require both prompts in a pair. Complete needs all four. This probe supplies no evidence of an interactive win by itself.",
            "",
            "| Adapter | Panel | Correct /48 | Change /12 | Stable /12 | Complete /12 |",
            "|---|---|---:|---:|---:|---:|",
            *scores,
            "",
        ]
    )
    return lines
