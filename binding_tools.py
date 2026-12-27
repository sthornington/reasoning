"""Matched independent lookup, reading and supplied-tool controls for the 2.45B edits."""

from collections import Counter

from argument_study import ARMS, model
from dispatch_study import models as lookups
from followups import checked, comparison, row, wins
from policy_public import MODES, OUT, attention, label, verify
from width_study import SEEDS, read


def results(available):
    names = {"teacher": "120B direct"}
    candidates = [
        (name, title)
        for name, title, seed in available
        if seed is not None and name in attention(seed)
    ]
    candidates.extend(
        (name, f"{title} · {seed}") for seed in SEEDS for name, title in lookups(seed)
    )
    candidates.extend(
        (model(seed, arm), f"Argument {title.lower()} · {seed}")
        for seed in SEEDS
        for arm, title in ARMS.items()
    )
    for name, title in candidates:
        folder = OUT / label(name)
        if not (folder / "complete.json").exists():
            continue
        config = read(folder / "complete.json")
        expected = {
            "model": verify(name),
            "snapshots": {
                mode: read(OUT / "teacher" / (mode + ".json"))["digest"]
                for mode in MODES
            },
        }
        if config != expected:
            raise ValueError("Mismatched public comparison")
        names[label(name)] = title
    if len(names) == 1:
        return []
    table, diagnostic = [], []
    for mode in MODES:
        for title, records, reference in checked(OUT, mode, names):
            if reference is None or len(records) != 24:
                raise ValueError("Incomplete evidence test")
            table.append(
                row(
                    mode.title(),
                    title,
                    *[
                        "Given" if mode == "supplied" else len(wins(records, k))
                        for k in ("facts", "web")
                    ],
                    len(wins(records)),
                    len(wins(reference) & wins(records)),
                    len(wins(reference) - wins(records)),
                    len(wins(records, paired=True)),
                    *comparison(records, reference, True),
                )
            )
            if mode == "independent" and records is not reference:
                counts = Counter(r["first_action"] for r in records)
                keys = ("facts", "web", "answer", "malformed", "invalid", "cutoff")
                if sum(counts[k] for k in keys) != 24:
                    raise ValueError("Incomplete action diagnostics")
                diagnostic.append(row(title, *(counts[k] for k in keys)))
    return [
        "## Do the edits preserve research tool use?",
        "",
        "Each model uses the same [two-source MCP tasks](reports/cognition.md) and the same frozen USGS records. Independent requires the model to request an exhibit card from the facts database, look up a month, compare the measurement and cite both records. Supplied provides both records. In Staged, the controller chooses the tools and the model supplies the arguments and a final yes or no. Only the independent test measures the entire process.",
        "",
        "Card, Month and Decisions are out of 24. Kept and Miss split individual teacher successes according to whether the model also succeeded. Pairs require correct decisions under both comparisons on the same evidence. The last two columns count pairs solved only by the teacher or only by that student.",
        "",
        "| Mode | Model | Card | Month | Decisions | Kept | Miss | Pairs / 12 | Teacher only | Student only |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "The first action separates tool selection from argument correctness. Card and Month here count syntactically accepted requests, even if for the wrong record. Early answers lack the required evidence. Malformed means a recognized action word with invalid syntax or arguments. Other includes unrecognized and empty responses. Earlier teacher runs did not record this diagnostic.",
        "",
        "| Model | Card | Month | Early answer | Malformed | Other | Cut off |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *diagnostic,
        "",
    ]
