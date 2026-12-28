"""Score frozen evidence states separately from interactive MCP tests."""

import random
from collections import Counter
from statistics import mean

from binding import source
from dispatch_cues import summary as cue_results
from dispatch_deploy_report import results as portable
from dispatch_fit import recipe
from dispatch_probe import identity as meta
from dispatch_study import (
    ACTIONS,
    ARMS,
    COUNTS,
    ROOT,
    examples,
    models,
    outcomes,
    protocol,
    trained,
)
from infer import path_for
from loop_tasks import puzzles
from skills_probe import LAB
from teacher_report import paired_questions, repeated_changes, scores, transitions
from training_sets import sets
from width_report import grounded, lost
from width_study import ROOT as WIDTH
from width_study import SEEDS, read


def participants():
    candidates = [("teacher", "120B direct")]
    for seed in SEEDS:
        candidates.append((source(seed), f"2.45B source · {seed}"))
        candidates.extend((name, f"{title} · {seed}") for name, title in models(seed))
    for name, label in candidates:
        marker = ROOT / name / "complete.json"
        if marker.exists():
            identity = (
                path_for(name).name
                if name == "teacher"
                else read(LAB / name / "export.json")["digest"]
            )
            if read(marker) != {
                "model": identity,
                "tests": [protocol(k) for k in ("fit", "test")],
            }:
                raise ValueError("Wrong decision experiment")
            if name.startswith("lookup_"):
                _, seed, arm = name.split("_")
                if read(LAB / name / "dispatch.json") != recipe(int(seed), arm):
                    raise ValueError("Wrong evidence edit")
            yield name, label, identity


def supervision():
    path = ROOT / "teacher/supervision.json"
    if not path.exists():
        return []
    data = read(path)
    if data["protocol"] != protocol("fit") or data["model"] != path_for("teacher").name:
        raise ValueError("Wrong training task")
    hits = Counter()
    total = Counter()
    for r, q in zip(data["rows"], examples("fit"), strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Mismatched teacher examples")
        action = q.gold.split()[0]
        hits[action] += r["first"] == data["ids"][ACTIONS.index(action)]
        total[action] += 1
    return [
        "The teacher can give unreliable training guidance. In the one-token training pass its first token matched the expected action on "
        + ", ".join(f"{hits[a]}/{total[a]} {a}" for a in ACTIONS)
        + ". The two panels differ in both content and wording. This comparison cannot isolate which difference mattered.",
        "",
    ]


def summarize(changes):
    card, month = zip(*changes, strict=True)
    n = COUNTS["replicate"]
    if len(card) != n:
        raise ValueError("Wrong replication set")
    rng = random.Random(7625)
    intervals = []
    for values in (card, month):
        samples = sorted(sum(rng.choices(values, k=n)) / n for _ in range(2000))
        intervals.append(
            f"{mean(values):+.2f} ({samples[50]:+.2f} to {samples[-51]:+.2f})"
        )
    return " | ".join(intervals)


def mapping(available):
    rows = []
    for seed in SEEDS:
        path = ROOT / str(seed) / "scan.json"
        if not path.exists():
            continue
        scan = read(path)
        if scan["meta"] != meta(seed):
            raise ValueError("Different replication protocol")
        for arm, d in scan["arms"].items():
            rows.append(
                f"| Activation · {seed} | {arm} | {d['predicted']:+.2f} | {summarize(d['change'])} | – |"
            )
        for name, title, fp in available:
            if not name.startswith(f"lookup_{seed}_"):
                continue
            record = read(LAB / name / "contrast.json")
            if record["digest"] != fp:
                raise ValueError("Wrong physical edit")
            diff = [
                [b - a for a, b in zip(before, after, strict=True)]
                for before, after in zip(
                    scan["baseline"], record["scores"], strict=True
                )
            ]
            rows.append(
                f"| Weight | {title} | – | {summarize(diff)} | {record['trained']:,} |"
            )
    if not rows:
        return []
    return [
        "### Which attention heads help the model choose the next action?",
        "",
        "We select four heads in each of eight layers by the sensitivity of the average of the two tool contrasts. The second student uses the first student’s locations. Activation tests change the selected outputs by 20% in the predicted direction, reverse the change, or move it to random or weakly sensitive heads in the same layers. Predicted is the linear estimate on the training set, averaged over both tools.",
        "",
        "Card and Month measure changes in the log odds of starting that request versus answering when the request is needed, relative to the other two states. Positive values mean better separation. Parentheses give 95% bootstrap intervals across 32 new device families. These measurements do not establish successful tool use.",
        "",
        "| Intervention | Group | Predicted | Card | Month | Fitted parameters |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
        "Gain only scales the corresponding output projection columns. Learned edits fit rank-eight updates to those columns, merge them, restore the source and check the saved model after reloading. All learned arms train on the complete correct action. Mapped teacher, Random heads and Low sensitivity also use the teacher’s four first-token scores. Mapped keys uses the correct choice instead. Shuffled teacher rotates teacher scores within each correct action. Random keys and Low sensitivity keys use the same verified actions at control sites. Repeated teacher reruns the teacher. Record labels and Explicit query make the individual changes, while Explicit teacher makes both. Only the teacher receives these prompt changes.",
        "",
    ]


def retention(available):
    from argument_report import completed as argument_models

    rows, references = [], {}
    available = list(available)
    available.extend(
        (name, "Argument " + title.lower(), fp)
        for name, title, fp, _ in argument_models()
        if name.startswith("arg_")
    )
    problems = sets()["dev"]
    questions = puzzles("fresh")
    for name, title, fp in available:
        if name == "teacher":
            continue
        seed = int(name.split("_")[1])
        folder = WIDTH / name
        record = read(folder / "screen.json")
        metrics = read(folder / "fresh.json")
        tests = [
            scores(read(folder / "previous.json"), problems),
            grounded(folder / "decisions.json", "dev"),
            paired_questions(questions, scores(metrics, questions))[0],
        ]
        if record["digest"] != fp or [sum(t.values()) for t in tests] != [
            record[k] for k in ("reason", "archive", "pairs")
        ]:
            raise ValueError("Retention data mismatch")
        if name == source(seed):
            references[seed] = tests
        values = [
            v
            for a, b in zip(references[seed], tests, strict=True)
            for v in (sum(b.values()), lost(a, b))
        ]
        rows.append(
            f"| {title} | {record['parameters'] / 1e9:.3f} | {record['bytes'] / 1e9:.3f} | "
            + " | ".join(map(str, values))
            + f" | {metrics['single_ms']:.1f} | {metrics['peak_gib']:.2f} |"
        )
    if len(rows) == len(references):
        return []
    return [
        "### What does changing the lookup policy cost?",
        "",
        "Lost counts individual successes of the unedited student that the edit breaks. Routes require both variants. These are development checks, with latency for a single-token answer and peak GPU allocation during the route screen on GB10.",
        "",
        "| Model | B params | GB | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | ms | GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def comparisons(completed):
    rows = []
    for seed in SEEDS:
        names = {arm: trained(seed, arm) for arm in ARMS}
        names["source"] = source(seed)
        for first, second in (
            ("source", "gain"),
            ("source", "keys"),
            ("keys", "soft"),
            ("keyrandom", "keys"),
            ("keyweak", "keys"),
            ("random", "soft"),
            ("weak", "soft"),
            ("shuffled", "soft"),
            ("soft", "repeat"),
            ("repeat", "explicit"),
            ("keys", "explicit"),
            ("repeat", "records"),
            ("repeat", "query"),
            ("records", "explicit"),
            ("query", "explicit"),
        ):
            a, b = names[first], names[second]
            if a not in completed or b not in completed:
                continue
            label1, left = completed[a]
            label2, right = completed[b]
            if len(left) != COUNTS["test"]:
                raise ValueError("Incomplete matched comparison")
            if left == right:
                rows.append(
                    f"| {label1} → {label2} | 0 | 0 | 0.0 | No discordant cases |"
                )
            else:
                rows.append(
                    transitions(
                        left, right, {"cases": list(left)}, f"{label1} → {label2}"
                    )
                )
    if not rows:
        return []
    return [
        "### Which change accounts for the gain?",
        "",
        "Each row moves from the first model to the second. A gain requires eight correct actions on a case that the first model missed. Losses count the reverse. The change and 95% bootstrap interval are in percentage points, resampling 48 whole cases. These are exploratory comparisons on a reused test set. Equal scores do not establish equivalence.",
        "",
        "| Comparison | Gained | Lost | Change | Interval |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def repeat_report(panels):
    arms = ("keyrandom", "keys")
    if len(SEEDS) != 2 or not all(
        trained(seed, arm) in panels for seed in SEEDS for arm in arms
    ):
        return []
    specs = [[recipe(seed, arm) for arm in arms] for seed in SEEDS]
    if any(
        left["source"] != right["source"] or left["settings"] != right["settings"]
        for left, right in specs
    ) or [v["sites"] for v in specs[0]] != [v["sites"] for v in specs[1]]:
        raise ValueError("Head sets or within-seed training conditions changed")
    rows = []
    for i, label in enumerate(("Card", "Month", "Reading", "All eight")):
        matched = [
            (seed, *(panels[trained(seed, arm)][i] for arm in arms)) for seed in SEEDS
        ]
        keys = range(COUNTS["test"])
        _, gains, losses, opposite, once, tied = repeated_changes(matched, keys)
        both = sum(all(b[k] for _, _, b in matched) for k in keys)
        rows.append(
            f"| {label} | {both} | {gains} | {losses} | {opposite} | {once} | {tied} |"
        )
    return [
        "### Did the chosen attention heads help on the same cases twice?",
        "",
        "Compare the same answer-key training at selected and random heads in two 2.45B students. Both sets of head locations were chosen on the first student and reused on the second. Each row covers the same 48 test families. Both solved counts families solved by both students after training at the selected heads. A repeated gain also requires both random controls to fail. A repeated loss reverses that comparison. Opposite counts changes with different signs. One changed and neither changed count how often head selection affected success across the two runs.",
        "",
        "| Task | Both solved | Repeated gains | Repeated losses | Opposite | One changed | Neither changed |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The test presents each evidence state separately. It does not require the student to carry out a search or choose what to do after its own previous call. The two students share a model family and the same random comparison sites.",
        "",
    ]


def results():
    rows = []
    actions = []
    references = {}
    completed = {}
    panels = {}
    available = list(participants())
    for name, label, identity in available:
        for split, title in (("fit", "Training"), ("test", "New wording")):
            data = read(ROOT / name / (split + ".json"))
            if data["model"] != identity:
                raise ValueError("Model changed")
            scores = outcomes(data, split)
            if name == "teacher":
                references[split] = scores
            misses = (
                [lost(a, b) for a, b in zip(references[split], scores, strict=True)]
                if name != "teacher" and split in references
                else ["–"] * 4
            )
            counts = [sum(v.values()) for v in scores]
            rows.append(
                f"| {label} | {title} | "
                + " | ".join(
                    map(
                        str,
                        [*counts, *misses, sum(not r["done"] for r in data["rows"])],
                    )
                )
                + " |"
            )
            if split == "test":
                completed[name] = (label, scores[-1])
                panels[name] = scores
                for role, slots in (
                    ("Nothing", (0,)),
                    ("Card", (1,)),
                    ("Both", (2, 3)),
                ):
                    first = Counter(
                        r["text"].split()[0] if r["done"] and r["text"].strip() else ""
                        for i, r in enumerate(data["rows"])
                        if i % 4 in slots
                    )
                    actions.append(
                        f"| {label} | {role} | "
                        + " | ".join(str(first[k]) for k in ACTIONS)
                        + f" | {sum(v for k, v in first.items() if k not in ACTIONS)} |"
                    )
    if not rows:
        return []
    return [
        "## Can the model tell which evidence it lacks?",
        "",
        "This offline study uses fictional records and the same four action words as the public exercise. It follows the observation that the small model often answers before looking anything up. It trains on a fictional gauge registry and tests on new station names, dates, records and wording. The public tasks and their answers are excluded from training.",
        "",
        "We present each state independently. With no records the model should request a card. With only a card it should request the correct month. With both records it should compare the measurement with a threshold and cite the record number and value. Each of 48 families reverses the inequality and places the measurement on either side of the threshold. All requires all eight responses. Miss counts successes of the 120B teacher that the student loses. Cut off is out of 384 responses at a 24-token cap.",
        "",
        "| Model | Set | Card | Month | Read | All | Miss card | Miss month | Miss read | Miss all | Cut off |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *supervision(),
        *cue_results(),
        "First words on the new wording show which action the model tried, regardless of whether it supplied the right argument. Other includes unfinished answers. The first two states each have 96 prompts. The state with both records has 192.",
        "",
        "| Model | Evidence given | FACT | WEB | YES | NO | Other |",
        "|---|---|---:|---:|---:|---:|---:|",
        *actions,
        "",
        *comparisons(completed),
        *repeat_report(panels),
        *mapping(available),
        *retention(available),
        *portable(),
    ]
