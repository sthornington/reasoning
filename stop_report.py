"""Group-level instruction compliance and paired logit changes for the stopping study."""

from statistics import mean

from argument_study import COMPOSE, STOP, initial
from followups import row
from skills_probe import LAB
from stop_map import meta
from stop_study import ROOT, scores, trials
from width_report import lost
from width_study import SEEDS, read


def plain_actions(data):
    """Partition ordinary requests without granting credit for partial commands."""
    totals = dict.fromkeys(("exact", "extra", "format", "name", "other", "cut"), 0)
    for q, r in zip(trials("fresh"), data["rows"], strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Unaligned request")
        if not q.uid.endswith("-plain"):
            continue
        words = r["text"].split()
        if not r["done"]:
            bucket = "cut"
        elif r["text"] == q.gold:
            bucket = "exact"
        elif words[:2] == q.prefix.split():
            bucket = "extra" if len(words) > 2 else "format"
        else:
            bucket = "name" if words[:1] == ["FACT"] else "other"
        totals[bucket] += 1
    return totals


def results(available):
    from condition_report import students

    available = list(available)
    for seed, name, title in students():
        if (ROOT / name / "complete.json").exists():
            fp = read(LAB / name / "export.json")["digest"]
            available.append((name, title, fp, seed))
    references = {}
    table = []
    plain = []
    measured = []
    for name, title, identity, seed in available:
        path = ROOT / name / "complete.json"
        if not path.exists():
            continue
        data = read(path)
        if data["model"] != identity:
            raise ValueError("Wrong stopping experiment")
        tests = scores(data)
        counts = plain_actions(data)
        if counts["exact"] != sum(tests["plain"].values()):
            raise ValueError("Conflicting exact command counts")
        plain.append(row(title, *counts.values()))
        references[name] = tests
        if seed is None:
            misses = ["–"] * 3
        else:
            misses = [
                lost(references[who][k], tests[k])
                if who in references and name != who
                else "–"
                for who, k in (
                    ("teacher", "switch"),
                    ("teacher", "all"),
                    (initial(seed), "all"),
                )
            ]
        table.append(
            row(
                title,
                *(
                    sum(tests[k].values())
                    for k in ("end", "more", "switch", "plain", "read", "all")
                ),
                *misses,
            )
        )
    if not table:
        return []
    for seed in SEEDS:
        file = ROOT / str(seed) / "scan.json"
        if not file.exists():
            continue
        scan = read(file)
        if scan["meta"] != meta(seed):
            raise RuntimeError("Incorrect scan")
        for key, d in scan["arms"].items():
            label = STOP.get(key, "Reverse")
            for kind, vals in (
                ("Prediction", d["predicted"]),
                ("Activation", [mean(col) for col in zip(*d["delta"], strict=True)]),
            ):
                measured.append(row(seed, kind, label, *(f"{v:+.2f}" for v in vals)))
        for name, title, fp, s in available:
            if (
                s != seed
                or not name.startswith("arg_")
                or name.split("_")[-1] not in (*STOP, *COMPOSE)
            ):
                continue
            record = read(LAB / name / "validation.json")
            if record["digest"] != fp:
                raise ValueError("Wrong weight result")
            diff = [
                [y - x for x, y in zip(a, b, strict=True)]
                for a, b in zip(
                    scan["baseline"],
                    record["boundary" if name.split("_")[-1] in COMPOSE else "scores"],
                    strict=True,
                )
            ]
            measured.append(
                row(
                    seed,
                    "Weight",
                    title.split(" ·")[0],
                    *(f"{mean(col):+.2f}" for col in zip(*diff, strict=True)),
                )
            )
    doc = [
        "### Can the model stop only when required?",
        "",
        "Each of 48 new groups changes just one format selector. End requires a lookup and name. More also requires the threshold. We reverse which format means which and require both variants. Switch requires all four. Plain uses the ordinary instructions. Read supplies two records and requires the decision, member number and attendance. All requires all six free responses. Miss columns count teacher successes lost. Lost counts complete successes lost from the mapped student.",
        "",
        "| Model | End | More | Switch | Plain | Read | All | Miss switch | Miss all | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "What happens on the 48 ordinary requests? Extra means the model wrote both the correct action and the correct name before adding fields. Spacing has exactly those two fields with different spacing. Name covers a missing or incorrect name after FACT. Other includes a different first word. Only exact commands count as successful. These are separate from the interactive research cases.",
        "",
        "| Model | Exact | Extra | Spacing | Name | Other | Cut |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *plain,
        "",
    ]
    if measured:
        doc.extend(
            [
                "The numbers below are changes in log odds of ending versus inserting a space after the correct prefix. A positive change helps End and Plain. A negative change helps More. Read measures the risk of stopping before the required measurement. Predictions use 32 training groups, activation and weight measurements use 24 other groups. Conditional stop targets opposite changes for End and More. Always stop targets earlier stopping in both. Random stop uses the conditional target on random heads in the same layers.",
                "",
                "| Seed | Stage | Intervention | End | More | Plain | Read |",
                "|---|---|---|---:|---:|---:|---:|",
                *measured,
                "",
            ]
        )
    return doc
