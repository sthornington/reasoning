"""Cross the last FFN used for deliberation with the one used to choose a name."""

import argparse
import math
import time

import rule_rewrite as rewrite
import rule_structure as s
import writer_cross as cross
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

r = s.r
BASE, EDIT = r.BASE, s.f.BOTH
FILES = (BASE, EDIT)
NAMES = {BASE: "Starting", EDIT: "Refit"}
PANELS = {"structure": s, "rewrite": rewrite}
LABELS = {"structure": "Structure", "rewrite": "Rewrites"}
STATUS = ("right", "partner", "other", "invalid")
KINDS = {"short": "Up to 96", "matched": "Matched", "partner": "Other instruction"}
ROOT = r.ROOT / "stage"


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown crossed panel")
    return ROOT / (panel + ".json")


def job(panel):
    from campaign import Work

    bench = PANELS[panel]
    return Work(
        "rule-stage-" + panel,
        marker(panel),
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "rule_stage.py",
            panel,
        ),
        (bench.INPUTS, *(bench.marker(k, s.LONG) for k in ("teacher", *FILES))),
    )


def classify(questions, texts):
    """Retain categories, never a model's work or its proposed answer text."""
    if len(questions) % 2:
        raise ValueError("Incomplete instruction pair")
    result = []
    for i, (q, text) in enumerate(zip(questions, texts, strict=True)):
        other = questions[i ^ 1]
        if q.uid[:-1] != other.uid[:-1] or q.answer == other.answer:
            raise ValueError("Expected opposite rules under the same clues")
        guess = text.strip().casefold()
        if guess == q.answer.casefold():
            result.append("right")
        elif guess == other.answer.casefold():
            result.append("partner")
        elif guess in {name.casefold() for name in s.f.names.roles(q.prompt)}:
            result.append("other")
        else:
            result.append("invalid")
    return result


def config(panel):
    bench = PANELS[panel]
    qs = bench.questions()
    ids = bench.verified(read(bench.INPUTS))[s.LONG]
    prompts = [ids[r.live.DIRECT, q.prompt] for q in qs]
    if (
        len(qs) != 144
        or len(set(map(tuple, prompts))) != len(qs)
        or any(
            seq[-1] != 34 or len(seq) + s.LONG >= r.live.pr.CONTEXT for seq in prompts
        )
        or cross.e.w.CAP != 96
        or tuple(KINDS) != cross.LENGTHS
        or cross.t is not s.f.t
    ):
        raise ValueError("Changed deployed inputs or work budgets")
    control = [r.live.reserve.CAP, r.live.reserve.END, r.live.reserve.LIMIT]
    files, prior = {}, {}
    for k in ("teacher", *FILES):
        data, _ = bench.checked(k, s.LONG)
        v = classify(
            qs, [item["pred"] if item["done"] else "" for item in data["rows"]]
        )
        if any(
            (label == "right") != item["correct"]
            for label, item in zip(v, data["rows"], strict=True)
        ):
            raise ValueError("Disagreement with deployed answer scoring")
        prior[k] = v
        if k != "teacher":
            plan = data["plan"]
            if (
                plan["batch"] != cross.live.BATCH
                or plan["controller"] != control
                or plan["mode"] != "reserve"
                or plan["model"] != cross.t.checked(k)["sha256"]
            ):
                raise ValueError("Wrong generation policy or file")
            files[k] = plan["model"]
    return (
        {
            "version": 1,
            "panel": panel,
            "files": files,
            "prior": prior,
            "tokens": bench.TOKENS,
            "cases": bench.CASES,
            "batch": cross.live.BATCH,
            "control": control,
            "short": cross.e.w.CAP,
        },
        qs,
        prompts,
    )


def trial(cfg, qs, prompts, folder):
    start = time.monotonic()
    work, native, readers = [], {}, {}
    for k in FILES:
        with cross.server(k, cfg["files"][k], folder / (k + "-work.log")) as (
            engine,
            direct,
        ):
            paths, replies = cross.draft(engine, direct, prompts)
            work.append(paths)
            native[k] = classify(qs, replies)
        print("Generated", k, native[k].count("right"), flush=True)
    lengths = [list(map(len, v)) for v in work]
    keep = cross.counts(lengths)
    for reader in FILES:
        with cross.server(
            reader, cfg["files"][reader], folder / (reader + "-answer.log")
        ) as (_, direct):

            def score(inputs, replay=False):
                return classify(qs, cross.complete(direct, inputs, replay=replay))

            empty = cross.assemble(prompts, work[0], keep, "empty")
            scores = {"empty": score(empty, replay=True)}
            for kind in KINDS:
                scores[kind] = {}
                for writer, prefixes in zip(FILES, work, strict=True):
                    inputs = cross.assemble(prompts, prefixes, keep, kind)
                    scores[kind][writer] = score(inputs)
                print("Answered", reader, kind, flush=True)
            # Return to the original inputs after all the long prompts.
            if score(empty) != scores["empty"]:
                raise ValueError("Reader changed after work replay")
            readers[reader] = scores
    return {
        "lengths": lengths,
        "native": native,
        "readers": readers,
        "seconds": time.monotonic() - start,
    }


def validate(data):
    if (
        set(data) != {"lengths", "native", "readers", "seconds"}
        or not 0 < data["seconds"] < math.inf
        or len(cross.counts(data["lengths"])) != 72
        or set(data["native"]) != set(FILES)
        or set(data["readers"]) != set(FILES)
    ):
        raise ValueError("Invalid crossed generation")
    results = list(data["native"].values())
    for values in data["readers"].values():
        if set(values) != {"empty", *KINDS}:
            raise ValueError("Missing prefix control")
        results.append(values["empty"])
        for kind in KINDS:
            if set(values[kind]) != set(FILES):
                raise ValueError("Missing writer")
            results.extend(values[kind].values())
    if any(len(v) != 144 or set(v) - set(STATUS) for v in results):
        raise ValueError("Unexpected reply data")


def run(panel):
    target = marker(panel)
    folder = target.with_suffix("")
    folder.mkdir(exist_ok=True, parents=True)
    cfg, qs, prompts = config(panel)
    data = trial(cfg, qs, prompts, folder)
    validate(data)
    if config(panel)[0] != cfg:
        raise ValueError("Source changed during replay")
    write(target, {"config": cfg, "data": data, "digest": digest(data)})


def checked(panel):
    cfg = config(panel)[0]
    doc = read(marker(panel))
    if cfg != doc["config"] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed generation study")
    validate(doc["data"])
    return cfg["prior"], doc["data"]


def complete(values, n):
    if len(values) % n:
        raise ValueError("Broken family")
    return {
        i // n
        for i in range(0, len(values), n)
        if all(v == "right" for v in values[i : i + n])
    }


def results(teacher, control, trial):
    ref = complete(teacher, 2)
    old = complete(control, 2) & ref
    now = complete(trial, 2) & ref
    return [
        trial.count("right"),
        trial.count("partner"),
        trial.count("invalid"),
        len(complete(trial, 2)),
        len(complete(trial, 12)),
        len(ref),
        len(now),
        len(old & now),
        len(now - old),
        len(old - now),
    ]


def attribution(old, data):
    """Check the original deficit before assigning it to either stage."""
    from rule_structure_report import interval

    ref = complete(old["teacher"], 2)
    readers = data["readers"]

    def kept(values):
        return ref & complete(values, 2)

    def compare(a, b):
        return (len(a), len(b), len(a - b), len(b - a))

    live = {k: kept(old[k]) for k in FILES}
    new = {k: kept(data["native"][k]) for k in FILES}
    lost = live[BASE] - live[EDIT]
    stages = {"Original": live, "New": new}
    for kind in ("matched", "short"):
        stages[KINDS[kind]] = {k: kept(readers[k][kind][k]) for k in FILES}
    diagonal = {
        name: (*compare(v[BASE], v[EDIT]), len(lost & (v[BASE] - v[EDIT])))
        for name, v in stages.items()
    }
    gaps = [a - b for a, b, *_ in list(diagonal.values())[:3]]
    aligned = all(g > 0 for g in gaps) or all(g < 0 for g in gaps)
    effects = {}
    for kind in ("matched", "short"):
        control = kept(readers[EDIT][kind][EDIT])
        writer = kept(readers[EDIT][kind][BASE])
        reader = kept(readers[BASE][kind][EDIT])
        delta = [
            sum((i in writer) - (i in reader) for i in range(j, j + 6))
            for j in range(0, 72, 6)
        ]
        effects[kind] = {
            "arms": [
                (len(v), len(v - control), len(control - v), len((v - control) & lost))
                for v in (writer, reader)
            ],
            "net": sum(delta),
            "interval": interval(delta),
        }
    return aligned, diagonal, effects


def full_work(teacher, data):
    """Exclude every pair in which the replay shortened even one sequence."""
    lengths = cross.counts(data["lengths"])
    ref = complete(teacher, 2) & {
        i for i, n in enumerate(lengths) if n == r.live.reserve.CAP
    }
    rows = []
    for kind in ("matched", "partner"):
        outcomes = [
            complete(data["readers"][reader][kind][writer], 2) & ref
            for writer in FILES
            for reader in FILES
        ]
        first, writer, reader, both = outcomes
        rows.append(
            (
                KINDS[kind],
                len(ref),
                len(first),
                len(writer),
                len(reader),
                len(both),
                len(writer - reader),
                len(reader - writer),
            )
        )
    return rows


def report():
    rows, checks = [], []
    diagonals, effects, full = [], [], []
    for panel, label in LABELS.items():
        if not marker(panel).exists():
            continue
        old, data = checked(panel)
        aligned, diag, arms = attribution(old, data)
        for title, counts in diag.items():
            diagonals.append(row(label, title, *counts))
        for kind, item in arms.items():
            effects.append(
                row(
                    label,
                    "Yes" if aligned else "No",
                    KINDS[kind],
                    *item["arms"][0],
                    *item["arms"][1],
                    f"{item['net']:+d}",
                    item["interval"],
                )
            )
        keep = cross.counts(data["lengths"])
        teacher = old["teacher"]
        full.extend(row(label, *counts) for counts in full_work(teacher, data))
        readers = data["readers"]
        control = readers[EDIT]["empty"]
        for reader, v in readers.items():
            name = NAMES[reader]
            native = data["native"][reader]
            same = v["matched"][reader]
            checks.append(
                row(
                    label,
                    name,
                    sum(x == r.live.reserve.CAP for x in keep),
                    len(complete(old[reader], 2)),
                    len(complete(native, 2)),
                    len(complete(same, 2)),
                    len(complete(old[reader], 2) ^ complete(native, 2)),
                    len(complete(native, 2) ^ complete(same, 2)),
                )
            )
            rows.append(
                row(label, "Empty", "–", name, *results(teacher, control, v["empty"]))
            )
            for kind, title in KINDS.items():
                for writer in FILES:
                    rows.append(
                        row(
                            label,
                            title,
                            NAMES[writer],
                            name,
                            *results(
                                teacher, readers[EDIT][kind][EDIT], v[kind][writer]
                            ),
                        )
                    )
    if not rows:
        return []
    return [
        "### Which stage of generation changed the decision?",
        "",
        "The [crossed replay](ACTIVATIONS.md#does-the-final-layer-edit-damage-the-work-or-the-answer) uses the two 2.69B weight files. Each writer generates work once. For each instruction pair both writers and both prompts share the shortest available length. Full counts pairs where every sequence reached 741 tokens. Original and New count correct pairs on the two live runs. Replay gives the same file its own matched work with a fixed answer boundary. Changed counts pairs solved on only one side of each comparison.",
        "",
        "| Panel | File | Full /72 | Original | New | Replay | Changed live | Changed on replay |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *checks,
        "",
        "Restricting the comparison to pairs solved by the teacher, each file first writes and reads its own work. Repeated losses count the original starting-only successes that still distinguish the files in the same direction.",
        "",
        "| Panel | Work | Starting | Refit | Starting only | Refit only | Repeated losses |",
        "|---|---|---:|---:|---:|---:|---:|",
        *diagonals,
        "",
        "Aligned requires the same nonzero direction in the original run, the new run and the matched replay. If this check fails, the replay cannot explain the live difference. Each restoration uses the starting weights at just one stage. Gains and losses compare with the refit at both stages at the same length. Recovered counts gains among the original losses. The final columns compare restoring the writer with restoring the reader directly, with a 95% interval from 4,000 resamples of twelve families.",
        "",
        "| Panel | Aligned | Work | Writer | Gain | Loss | Recovered | Reader | Gain | Loss | Recovered | Writer minus reader | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
        "As a sensitivity check, keep only teacher pairs where all four work sequences hit the 741-token cap. No work is shortened here. Starting and Refit use one file throughout. Writer and Reader restore just that stage. The final columns compare the two restorations on individual pairs.",
        "",
        "| Panel | Work | Teacher | Starting | Writer | Reader | Refit | Writer only | Reader only |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *full,
        "",
        "The reader sees a fixed work prefix, the same closing sequence and up to 24 answer tokens. Other instruction gives the work on the opposite rule with the same clues. Partner counts naming that rule’s correct answer. Invalid counts failures to name any of the four people. Whole requires all twelve versions. Shared, gain and loss compare teacher successes to using the refit for both stages under the same work condition. These diagnostic runs reuse work in memory and do not count as standalone compression results.",
        "",
        "| Panel | Work | Writer | Reader | Right /144 | Partner | Invalid | Pairs /72 | Whole /12 | Teacher pairs | Kept | Shared | Gain | Loss |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=PANELS)
    run(parser.parse_args().panel)
