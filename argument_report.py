"""Paired, aggregate reports on tool argument choice and when to stop."""

from statistics import mean, pstdev

from argument_edit import spec
from argument_map import meta
from argument_study import (
    COMPOSE,
    COUNTS,
    ROOT,
    STOP,
    initial,
    model,
    models,
    panel,
    protocol,
    scores,
)
from followups import row
from infer import path_for
from skills_probe import LAB
from teacher_report import paired
from width_report import lost
from width_study import SEEDS, read


def completed():
    candidates = [("teacher", "120B direct", None)]
    for seed in SEEDS:
        candidates.extend(
            (name, f"{title} · {seed}", seed) for name, title in models(seed)
        )
    for name, label, seed in candidates:
        path = ROOT / name / "complete.json"
        if not path.exists():
            continue
        identity = (
            path_for(name).name
            if seed is None
            else read(LAB / name / "export.json")["digest"]
        )
        if read(path) != {
            "model": identity,
            "panels": [protocol(x) for x in ("fit", "test")],
        }:
            raise ValueError("Modified argument task")
        if name.startswith("arg_") and read(LAB / name / "argument.json") != spec(
            seed, name.split("_")[-1]
        ):
            raise ValueError("Changed physical argument edit")
        yield name, label, identity, seed


def parts(data, split, kind, mode):
    # Parsing is diagnostic only. Extra fields always fail the actual trial.
    idx = {"solo": (0, 1), "choice": (2, 3, 4, 5)}[kind]
    totals = [0] * 6
    width = 8 if mode == "free" else 6
    qs = panel(split)
    if len(data[mode]) != width * COUNTS[split]:
        raise ValueError("Missing trial")
    for i, r in enumerate(data[mode]):
        if i % width not in idx:
            continue
        q = qs[i // width * 8 + i % width]
        if q.uid != r["uid"]:
            raise ValueError("Unpaired trial")
        target = q.gold.split()[1]
        words = r["text"].split()
        if not r["done"]:
            k = 5
        elif mode == "free" and words[:1] != ["FACT"]:
            k = 4
        else:
            args = words[1:] if mode == "free" else words
            if not args:
                k = 3
            elif args[0] != target:
                k = 2
            elif len(args) > 1:
                k = 1
            else:
                k = 0
        totals[k] += 1
    return totals


def name_choices(data, split):
    scores(data, split)
    verb, month, decision, other = 0, 0, 0, 0
    hit, aided = set(), set()
    for j, q in enumerate(panel(split)):
        if j % 8 not in range(2, 6):
            continue
        r = data["free"][j]
        forced = data["prefix"][j // 8 * 6 + j % 8]
        if forced["done"] and forced["text"] == q.gold.split()[1]:
            aided.add(q.uid)
        if r["done"] and r["text"] == q.gold:
            hit.add(q.uid)
        first = r["text"].split()[:1] if r["done"] else []
        if first == ["FACT"]:
            verb += 1
        elif first == ["WEB"]:
            month += 1
        elif first in (["YES"], ["NO"]):
            decision += 1
        else:
            other += 1
    return (
        verb,
        month,
        decision,
        other,
        len(hit),
        len(aided),
        len(aided - hit),
        len(hit - aided),
    )


def command_breakdown(available):
    from argument_map import guide

    rows = []
    intro = []
    for name, title, fp, _ in available:
        data = read(ROOT / name / "test.json")
        if data["model"] != fp:
            raise ValueError("Wrong argument model")
        rows.append(row(title, *name_choices(data, "test")))
        if name == "teacher":
            values = [r["difference"] for r in guide()["rows"]]
            signed = [v * (1, -1, -1, 1)[i % 4] for i, v in enumerate(values)]
            grouped = [mean(signed[i : i + 4]) for i in range(0, len(signed), 4)]
            intro = [
                f"On the separate training prompts, once FACT was supplied the 120B teacher favored the correct name in {sum(v > 0 for v in signed)} of {len(signed)} comparisons. Its mean signed log odds across {len(grouped)} groups was {mean(grouped):.2f} with standard deviation {pstdev(grouped):.2f}. The transfer uses these conditional preferences. A constant target tests how much the individual differences matter.",
                "",
            ]
    return [
        "### Where does the first request fail?",
        "",
        "Each of 160 two-name prompts requires a catalog lookup. The first four columns classify the start of the free response, regardless of whether the argument was right. Early counts a YES or NO before any record was supplied. The last four columns compare exact success on the same questions with and without FACT supplied. The supplied version isolates name selection and stopping.",
        "",
        "| Model | FACT | WEB | Early | Other or cut | Free | Supplied | Supplied only | Free only |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *intro,
    ]


def mapping(available):
    rows = []
    for seed in SEEDS:
        path = ROOT / str(seed) / "scan.json"
        if not path.exists():
            continue
        scan = read(path)
        if scan["meta"] != meta(seed):
            raise ValueError("Unmatched argument mapping")
        for key, d in scan["arms"].items():
            copy, choose = zip(*d["delta"], strict=True)
            rows.append(
                row(
                    seed,
                    "Activation",
                    key,
                    *(f"{v:+.2f}" for v in [*d["predicted"], mean(copy), mean(choose)]),
                )
            )
        for name, title, fp, s in available:
            if not name.startswith("arg_") or s != seed or name.split("_")[-1] in STOP:
                continue
            v = read(LAB / name / "validation.json")
            if fp != v["digest"]:
                raise ValueError("Mismatched export")
            delta = [
                [b - a for a, b in zip(x, y, strict=True)]
                for x, y in zip(scan["baseline"], v["scores"], strict=True)
            ]
            rows.append(
                row(
                    seed,
                    "Weight",
                    title.split(" ·")[0],
                    "–",
                    "–",
                    *(f"{mean(v):+.2f}" for v in zip(*delta, strict=True)),
                )
            )
    if not rows:
        return []
    return [
        "### Does the name preference follow the requested position?",
        "",
        "After supplying FACT, measure the change in the log odds of the two names when first becomes second. Reverse their order and average signed half differences. Copy uses the same contrast with just one name present. Predicted changes use the 32 training groups. Measured changes use 24 new groups. Only free responses test a complete request.",
        "",
        "| Seed | Test | Target | Copy predicted | Choice predicted | Copy measured | Choice measured |",
        "|---|---|---|---:|---:|---:|---:|",
        *rows,
        "",
        "Each fit changes 32 head gains with a common length of 0.5 and penalizes changes to copying. Teacher targets are the teacher’s relative name preferences on individual groups. Controls replace these with their mean, rotate the assignment by one group or move the edit to random or weak heads on the same layers. Reverse changes the sign of the teacher fit. Each saved weight edit is checked against its own measured contrasts after reload.",
        "",
    ]


def composition(available, baseline):
    from math import sqrt

    from stop_study import ROOT as BOUNDARY
    from stop_study import scores as boundary

    def changes(a, b):
        if a.keys() != b.keys():
            raise ValueError("Unmatched composition groups")
        before = {k for k, v in a.items() if v}
        after = {k for k, v in b.items() if v}
        return f"{len(after - before)} / {len(before - after)}"

    rows = []
    for name, title, _, seed in available:
        arm = name.split("_")[-1]
        if not name.startswith("arg_") or arm not in COMPOSE:
            continue
        stop = model(seed, "stop")
        single = model(seed, COMPOSE[arm])
        meta = spec(seed, arm)
        overlap = {(i, h) for i, h, _ in spec(seed, "stop")["edit"]} & {
            (i, h) for i, h, _ in meta["edit"]
        }

        def vector(entries):
            return {(i, h): delta for i, h, delta in entries}

        v = vector(meta["edit"])
        target = vector(spec(seed, "teacher")["edit"])
        if v.keys() != target.keys():
            raise ValueError("Mismatched name-edit heads")
        distance = sqrt(sum((v[k] - target[k]) ** 2 for k in target))
        a, b = (boundary(read(BOUNDARY / n / "complete.json")) for n in (stop, name))
        rows.append(
            row(
                title,
                len(overlap),
                f"{distance:.3f}",
                *(
                    changes(baseline[stop][k], baseline[name][k])
                    for k in (
                        "free_solo",
                        "free_choice",
                        "prefix_choice",
                        "month",
                        "all",
                    )
                ),
                changes(baseline[single]["all"], baseline[name]["all"]),
                *(changes(a[k], b[k]) for k in ("plain", "switch", "read")),
            )
        )
    out = [
        "### Can the student combine name selection with stopping?",
        "",
        "We apply each frozen name edit to a fresh copy of the model with the stopping edit. The name edits were fitted independently on its parent. At shared heads the second gain multiplies the saved weights from the first edit. Both sets of measured contrasts must reproduce after loading the standalone file. The overlap count is out of 32 heads. Distance is the length of the difference between the added gains and the individual teacher fit.",
        "",
        "Cells with two counts show groups gained / lost relative to the stopping edit alone. Solo through All cover 40 groups. All versus name instead compares with the corresponding name edit alone. Plain, Switch and Read use 48 separate groups testing command boundaries. This combination was motivated by development results and needs independent verification.",
        "",
    ]
    if not rows:
        return [*out, "The paired weight comparisons are pending.", ""]
    return [
        *out,
        "| Model | Overlap | Distance | Solo | Choice | Prefix choice | Month | All | All versus name | Plain | Switch | Read |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def results():
    from stop_report import results as stopping

    rows, errors, comparison = [], [], []
    available = list(completed())
    baseline = {}
    for name, title, identity, seed in available:
        data = read(ROOT / name / "test.json")
        if data["model"] != identity:
            raise ValueError("Wrong model")
        tests = scores(data, "test")
        baseline[name] = tests
        cols = (
            "verb",
            "free_solo",
            "prefix_solo",
            "free_choice",
            "prefix_choice",
            "month",
            "all",
        )
        missed = [
            lost(baseline["teacher"][k], tests[k])
            if "teacher" in baseline and name != "teacher"
            else "–"
            for k in ("free_solo", "free_choice", "all")
        ]
        rows.append(row(title, *(sum(tests[k].values()) for k in cols), *missed))
        for kind in ("solo", "choice"):
            for mode in ("free", "prefix"):
                errors.append(
                    row(
                        title,
                        kind.title(),
                        mode.title(),
                        *parts(data, "test", kind, mode),
                    )
                )
        if name.startswith("arg_"):
            for k in ("free_choice", "prefix_choice", "all"):
                left = baseline[initial(seed)][k]
                g, l, d, lo, hi = paired(left, tests[k], {"name pairs": list(left)})
                comparison.append(
                    row(
                        title,
                        k.replace("_", " "),
                        g,
                        l,
                        f"{d:+.1f}",
                        f"{lo:+.1f} to {hi:+.1f}" if g + l else "No changes",
                    )
                )
    if not rows:
        return []
    doc = [
        "## Does the model choose the right name and stop?",
        "",
        "On 40 new name pairs the model requests a registration and then uses its date. Solo asks about one member at a time. Choice lists both names, swaps their order and asks for the first or second member. Each swap of the requested position changes one token. Free requires the entire command. Prefix gives the model the word FACT and asks it to finish. The two month trials supply a registration and require the next lookup.",
        "",
        "Each count requires success on all variants of that type. Verb requires starting with FACT on all six name trials. All requires all eight complete free requests. Miss counts groups solved by the teacher and lost by the student. These are separate offline prompts. The independent MCP exercise tests an actual sequence of calls.",
        "",
        "| Model | Verb | Solo | Solo prefix | Choice | Choice prefix | Month | All | Miss solo | Miss choice | Miss all |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The following breakdown uses individual prompts, 80 for Solo and 160 for Choice. Extra means the command and name were correct but the model supplied additional fields. These requests still fail. The breakdown splits on whitespace. The group scores above require exact text.",
        "",
        "| Model | Task | Mode | Right fields | Extra | Wrong name | Missing name | Wrong verb | Cut off |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *errors,
        "",
        *command_breakdown(available),
        *mapping(available),
        *composition(available, baseline),
        *stopping(available),
    ]
    if comparison:
        doc.extend(
            [
                "Changes relative to the mapped student count whole groups. Intervals use paired bootstrap resampling of 40 name pairs.",
                "",
                "| Edit | Trial | Gained | Lost | Change in points | 95% interval |",
                "|---|---|---:|---:|---:|---:|",
                *comparison,
                "",
            ]
        )
    return doc
