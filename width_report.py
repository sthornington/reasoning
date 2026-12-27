"""Summaries for the local queue and its compression, confirmation and fresh test panels."""

from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
from statistics import mean

from block_interaction import results as interaction_results
from challenge import challenge
from conditional_swap import ARMS as MIXES
from conditional_swap import MAP, SCAN, VERIFY, sources
from conditional_swap import TITLES as MIX_TITLES
from conditional_swap import model as mix
from conditional_width import ARMS as CONDITIONAL
from conditional_width import SIZE
from extended_study import OUT as EXTENDED
from extended_study import gated, models, tag
from inquiry import ROOT as IQ
from inquiry import cases
from loop_tasks import puzzles
from redistribute import LARGER
from redistribute import name as protected
from rolling_study import ROLES, WAVES
from rolling_tasks import KINDS, panel
from route_report import routes
from route_transfer import ROOT as ROUTES
from route_transfer import SPLITS
from skills_probe import digest
from subtraction import EVAL as HIKING_SPLITS
from subtraction import ROOT as SUB
from subtraction import tasks
from subtraction_report import PROTECTED, hiking_families
from subtraction_report import results as subtraction
from teacher_report import by_family, paired_questions, scores, transitions
from training_sets import sets
from width_study import DAMPING, METHODS, ROOT, SEEDS, WIDTHS, label, parent, read

TITLES = {
    "context": "Context",
    "random": "Random",
    "energy": "Energy",
    "shuffled": "Shuffled",
    "conditional": "Conditional",
    "permuted": "Permuted",
}
RECOVERY = {"": "", "_soft": " + distillation", "_keys": " + keys"}


def list_models():
    for seed in SEEDS:
        yield parent(seed), f"Parent · {seed}", seed
        for arm in LARGER:
            yield protected(seed, arm), f"{PROTECTED[arm]} · {seed}", seed
        for arm in MIXES:
            yield mix(seed, arm), f"Transfer {MIX_TITLES[arm].lower()} · {seed}", seed
        yield f"sum_{seed}_ordinary", f"Ordinary correction · {seed}", seed
        for width in WIDTHS:
            for method in METHODS + (CONDITIONAL if width == SIZE else ()):
                for suffix in RECOVERY if method in ("context", "energy") else ("",):
                    yield (
                        label(seed, width, method) + suffix,
                        f"{TITLES[method]}{RECOVERY[suffix]} · {width} · {seed}",
                        seed,
                    )


def lost(a, b):
    if a.keys() != b.keys():
        raise ValueError("Incomparable populations")
    return sum(int(hit and not b[k]) for k, hit in a.items())


@lru_cache(maxsize=2)
def archive_key(split):
    rows = cases(split)
    return digest([asdict(r) for r in rows]), {r.uid for r in rows}


def grounded(path, split):
    d = read(path)
    expected, keys = archive_key(split)
    result = {r["uid"]: int(r["grounded"]) for r in d["rows"]}
    if d["digest"] != expected or result.keys() != keys or len(d["rows"]) != len(keys):
        raise ValueError("Unexpected archive results")
    return result


def development():
    questions = puzzles("fresh")
    earlier = sets()["dev"]
    rows = []
    for name, title, seed in list_models():
        path = ROOT / name
        if not (path / "screen.json").is_file():
            continue
        info = read(path / "screen.json")
        routes_data = read(path / "fresh.json")
        tests = [
            paired_questions(questions, scores(routes_data, questions))[0],
            scores(read(path / "previous.json"), earlier),
            grounded(path / "decisions.json", "dev"),
        ]
        if [sum(t.values()) for t in tests] != [
            info[k] for k in ("pairs", "reason", "archive")
        ]:
            raise ValueError("Summary mismatch")
        if name == parent(seed):
            reference = tests
        elif not (ROOT / parent(seed) / "screen.json").is_file():
            continue
        vals = []
        for a, b in zip(reference, tests, strict=True):
            vals.extend([sum(b.values()), lost(a, b)])
        rows.append(
            f"| {title} | {info['parameters'] / 1e9:.3f} | {info['bytes'] / 1e9:.3f} | "
            + " | ".join(map(str, vals))
            + f" | {routes_data['single_ms']:.1f} | {routes_data['peak_gib']:.2f} |"
        )
    return rows


def conditional_results():
    doc = [
        "## Which channels add information beyond the ones already kept?",
        "",
        "The 5,120-channel pilot fixes 3,840 channels in every layer using the energy ranking. Conditional fills the remaining 1,280 places by predicting how much each candidate alone would reduce squared output error after refitting the retained weights. Permuted shuffles those predictions among candidates. Energy keeps going down the original ranking. All use the same reconstruction. Individually useful channels may duplicate each other when selected together.",
        "",
        "Overlap measures how many retained channels also appear in the energy model. Hiking requires all four answers in a family. Lost and gained compare with the 3.22B parent. Missed counts successes of the 120B teacher that the export loses. These are reused development cases. The other capability scores and actual file sizes appear above.",
        "",
    ]
    if not (SUB / "teacher/complete.json").exists():
        return doc + ["Waiting for the teacher reference.", ""]
    from infer import path_for

    def verified(name, identity):
        if read(SUB / name / "complete.json") != {"budget": 12, "identity": identity}:
            raise ValueError("Unmatched arithmetic evaluation")
        return hiking_families(SUB / name)[0]

    teacher = verified("teacher", path_for("teacher").name)
    lines, comparisons = [], []
    for seed in SEEDS:
        if not (SUB / parent(seed) / "complete.json").exists():
            continue
        base = read(ROOT / parent(seed) / "screen.json")
        original = verified(parent(seed), base["digest"])
        checked = {}
        budget = None
        for method in (*CONDITIONAL, "energy", "context"):
            name = label(seed, SIZE, method)
            if not (SUB / name / "complete.json").exists():
                continue
            record = read(ROOT / name / "export.json")
            info = read(ROOT / name / "screen.json")
            if budget is None:
                budget = info["parameters"], info["bytes"]
            if (
                budget != (info["parameters"], info["bytes"])
                or any(
                    record[k] != info[k]
                    for k in ("digest", "parameters", "bytes", "width")
                )
                or (
                    record["parent"],
                    record["width"],
                    record["method"],
                    record["damping"],
                    record["seed"],
                )
                != (base["digest"], SIZE, method, DAMPING, seed)
            ):
                raise ValueError("Width comparison changed")
            hits = verified(name, info["digest"])
            _, exact, single = hiking_families(SUB / name)
            checked[method] = hits
            lines.append(
                f"| {TITLES[method]} · {seed} | {record['overlap']:.1%} | {sum(hits.values())} | {lost(original, hits)} | {lost(hits, original)} | {lost(teacher, hits)} | {exact} | {single} |"
            )
        if "conditional" in checked:
            test = checked["conditional"]
            parts = {s: [k for k in test if k[0] == s] for s in HIKING_SPLITS}
            earlier = sets()["dev"]

            def reasoning(method, seed=seed, earlier=earlier):
                data = read(ROOT / label(seed, SIZE, method) / "previous.json")
                return scores(data, earlier)

            for arm, control in checked.items():
                if arm != "conditional":
                    comparisons.append(
                        transitions(
                            control,
                            test,
                            parts,
                            f"Hiking vs {TITLES[arm]} · {seed}",
                        )
                    )
                    comparisons.append(
                        transitions(
                            reasoning(arm),
                            reasoning("conditional"),
                            by_family(earlier),
                            f"Reasoning vs {TITLES[arm]} · {seed}",
                        )
                    )
    if not lines:
        return doc + ["Waiting for matched exports.", ""]
    doc += [
        f"The teacher solved {sum(teacher.values())} of {len(teacher)} families. The last two columns concern the 384 questions that require subtracting both days’ distances. Exact counts correct answers. One day counts answers that match subtracting just one day. This pattern alone cannot identify the calculation the model performed.",
        "",
        "| Model | Overlap | Hiking / 192 | Lost | Gained | Missed | Exact | One day |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]
    if comparisons:
        doc += [
            "Paired changes favor Conditional when positive. Intervals use 5,000 resamples of hiking families by change in distance or earlier reasoning questions by domain. These intervals cover sampling variability within the benchmark. They do not account for trying multiple edits.",
            "",
            "| Comparison | Gained | Lost | Net points | 95% interval |",
            "|---|---:|---:|---:|---:|",
            *comparisons,
            "",
        ]
    return doc


def mixed_results():
    import random

    def interval(values):
        if len(values) != 48:
            raise ValueError("Missing replication cases")
        rng = random.Random(151983)
        draws = sorted(sum(rng.choices(values, k=48)) / 48 for _ in range(2000))
        return f"{mean(values):+.2f} ({draws[50]:+.2f} to {draws[-51]:+.2f})"

    lines, checks, differences = [], [], []
    for seed in SEEDS:
        path = SCAN / str(seed) / "complete.json"
        if not path.exists():
            continue
        record = read(path)
        info = [read(ROOT / x / "screen.json") for x in sources(seed)]
        if (
            record["parents"] != [x["digest"] for x in info]
            or record["map"] != digest(tasks(MAP))
            or record["replicate"] != digest(tasks(VERIFY))
            or record["seed"] != seed
        ):
            raise ValueError("Changed inputs to transfer")
        reference = hiking_families(SUB / sources(seed)[1])[0]
        lines.append(
            f"| All 26 · {seed} | All | {interval(record['gap'])} | {interval(record['gap'])} |"
        )
        for control in ("late", "random"):
            deltas = []
            for k in ("insert", "remove"):
                paired = zip(
                    record["groups"]["top"][k],
                    record["groups"][control][k],
                    strict=True,
                )
                deltas.append(interval([x - y for x, y in paired]))
            differences.append(
                f"| Selected minus {MIX_TITLES[control].lower()} · {seed} | {deltas[0]} | {deltas[1]} |"
            )
        for arm in MIXES:
            values = record["groups"][arm]
            sites = record["selected"][arm]
            shown = ", ".join(map(str, sites)) if arm != "rest" else "Complement"
            name = f"{MIX_TITLES[arm]} · {seed}"
            lines.append(
                f"| {name} | {shown} | {interval(values['insert'])} | {interval(values['remove'])} |"
            )
            folder = SUB / mix(seed, arm)
            if not (folder / "complete.json").exists():
                continue
            export = read(ROOT / mix(seed, arm) / "screen.json")
            if (
                read(folder / "complete.json")
                != {"budget": 12, "identity": record["outputs"][arm]}
                or export["digest"] != record["outputs"][arm]
                or any(export[k] != info[0][k] for k in ("bytes", "parameters"))
            ):
                raise ValueError("Transfer changed model or budget")
            hits, exact, single = hiking_families(folder)
            checks.append(
                f"| {name} | {sum(hits.values())} | {lost(reference, hits)} | {lost(hits, reference)} | {exact} | {single} | {export['reason']} | {export['archive']} | {export['pairs']} |"
            )
    if not lines:
        return []
    out = [
        "## Where does the change in arithmetic come from?",
        "",
        "The two exports have the same size. On 32 new shop problems we replace one feed-forward output in Energy with the output from Conditional on the same input. We select the six largest improvements in sensitivity to a sale of ten extra notebooks. We subtract the response to the same change when the question asks about the earlier day. The first seed fixes the choices.",
        "",
        "On 48 other families, insertion measures the effect of transferring the indicated feed-forward weights into Energy. Removal measures how much Conditional loses in the reverse exchange. Each number is a change in the logit margin between possible tens digits. The interval resamples families 2,000 times. We check that the transferred weights give exactly the same measured contrasts as substituting activations, then restore both original model fingerprints.",
        "",
        "| Blocks | Indices | Insertion (95%) | Removal (95%) |",
        "|---|---|---:|---:|",
        *lines,
        "",
        "These differences compare groups of equal size within each family. The intervals describe these fixed groups and do not include variation across different random selections.",
        "",
        "| Paired comparison | Insertion (95%) | Removal (95%) |",
        "|---|---:|---:|",
        *differences,
        "",
    ]
    if not checks:
        return out + ["Free responses from the reloaded exports are pending.", ""]
    return out + [
        "Free responses use the reloaded weights with no activation substitution. Lost and gained count changes from Conditional on the earlier hiking families. The complement row is also the result of replacing just the selected six blocks in Conditional with those from Energy.",
        "",
        "| Transfer | Hiking / 192 | Lost | Gained | Exact / 384 | One day / 384 | Reason / 283 | Archive / 120 | Routes / 320 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *checks,
        "",
    ]


def confirmation():
    series = []
    questions = {s: puzzles(s) for s in SPLITS}
    hard = challenge()
    teacher = [
        routes(ROUTES / "teacher", questions)[0]
        if all((ROUTES / "teacher" / f"{s}.json").exists() for s in SPLITS)
        else None,
        paired_questions(hard, scores(read(IQ / "teacher-pairs.json"), hard))[0]
        if (IQ / "teacher-pairs.json").exists()
        else None,
        grounded(IQ / "teacher-confirm.json", "confirm")
        if (IQ / "teacher-confirm.json").exists()
        else None,
    ]
    for name, title, seed in list_models():
        folder = ROOT / name
        if not (folder / "validated.json").is_file():
            continue
        if (
            read(folder / "validated.json")["digest"]
            != read(folder / "screen.json")["digest"]
        ):
            raise RuntimeError("Reload mismatch")
        stable, _, _ = routes(folder, questions)
        exact, _ = paired_questions(hard, scores(read(folder / "challenge.json"), hard))
        decisions = grounded(folder / "confirm.json", "confirm")
        results = [stable, exact, decisions]
        if name == parent(seed):
            reference = results
        elif not (ROOT / parent(seed) / "validated.json").is_file():
            continue
        vals = []
        for a, b, t in zip(reference, results, teacher, strict=True):
            vals.extend([sum(b.values()), lost(a, b), lost(t, b) if t else "–"])
        series.append("| " + title + " | " + " | ".join(map(str, vals)) + " |")
    if series and all(teacher):
        series.insert(
            0,
            "| 120B direct | "
            + " | ".join(f"{sum(t.values())} | – | –" for t in teacher)
            + " |",
        )
    return series


def longer():
    hard = challenge()
    teacher = (
        paired_questions(hard, scores(read(IQ / "deliberate-pairs.json"), hard))[0]
        if (IQ / "deliberate-pairs.json").exists()
        else None
    )
    names = {name: title for name, title, _ in list_models()}
    lines = []
    for name, repeat in models():
        f = EXTENDED / tag(name, repeat) / "result.json"
        if not f.exists():
            continue
        data = read(f)
        labelled = scores(data, hard)
        counts = []
        for limit in (128, 384, 768):
            pairs, _ = paired_questions(hard, gated(data["rows"], limit))
            counts.append(sum(pairs.values()))
        if labelled != gated(data["rows"], 768):
            raise ValueError("Unexpected completion")
        counts.extend(
            [
                lost(teacher, pairs) if teacher else "—",
                sum(not r["done"] for r in data["rows"]),
                round(data["seconds"]),
            ]
        )
        lines.append(
            "| "
            + names.get(name, name)
            + (" with replay" if repeat else "")
            + " | "
            + " | ".join(map(str, counts))
            + " |"
        )
    return lines


def waves():
    lines = []
    for f in sorted(WAVES.glob("*/plan.json"), key=lambda f: int(f.parent.name))[-12:]:
        spec = read(f)
        questions = panel(spec["index"], "eval", spec["levels"])
        teacher = None
        for role in ROLES:
            file = f.parent / (role + ".json")
            if not file.exists():
                continue
            data = read(file)
            if data["protocol"] != digest(spec) or data["role"] != role:
                raise ValueError("Changed panel")
            perf, parts = paired_questions(questions, scores(data, questions))
            if role == "teacher":
                teacher = perf
            counts = [sum(perf[k] for k in parts[kind]) for kind in KINDS]
            counts.extend(
                [
                    sum(perf.values()),
                    lost(teacher, perf) if teacher else "—",
                    data["fit_size"],
                ]
            )
            levels = "/".join(str(spec["levels"][k]) for k in KINDS)
            lines.append(
                f"| {spec['index']} · {levels} | {role} | "
                + " | ".join(map(str, counts))
                + " |"
            )
    return lines


def progress(current):
    from check_queue import STATE

    lines = []
    if STATE.is_file():
        check = read(STATE)
        stamp = datetime.fromisoformat(check["checked"]).strftime("%b %d at %H:%M %Z")
        lines.extend(
            [
                f"The last ten-minute check ran on {stamp}. It found {len(check['review'])} items for review. The latest experiment output at that check was {check['age_minutes']} minutes old.",
                "",
            ]
        )
    if current == "relay-teacher":
        from relay_report import teacher_progress

        lines += teacher_progress()
    if current.startswith("policy-budget-"):
        from policy_budget import OUT, panel

        progress_file = OUT / current.removeprefix("policy-budget-") / "progress.json"
        if progress_file.exists():
            trial = read(progress_file)
            n = len(trial["rows"])
            lines += [
                f"The [longer reasoning comparison](reports/policy.md#do-more-reasoning-tokens-help) has saved {n} of {len(panel())} responses for this model in {trial['seconds']/60:.1f} minutes of generation.",
                "",
            ]
    if current != "commands-teacher":
        return lines
    from dispatch_cues import FORMS, HOME
    from dispatch_study import COUNTS
    from policy_budget import OUT as LONG
    from policy_budget import panel
    from policy_cross import CROSS, projects
    from tool_names import ROOT as COMMANDS
    from tool_names import TOOLS

    def saved(folder, temporary):
        for f in ("complete.json", temporary, "complete.json"):
            try:
                return len(read(folder / f)["rows"])
            except FileNotFoundError:
                continue
        return 0

    commands = sum(
        (COMMANDS / "teacher" / f"{a}_{b}" / f"{mode}.json").is_file()
        for a, b in TOOLS
        for mode in ("independent", "supplied")
    )
    # Only whole prompt variants are written to disk in the cue study.
    variants = sum((HOME / f"{form}.json").is_file() for form in FORMS)
    lines.extend(
        [
            "### Work sharing the current 120B teacher load",
            "",
            "These counts show saved work. The queue validates the combined job when its worker exits. The first two comparisons also appear in [Tool decisions](reports/binding.md#do-the-edits-preserve-research-tool-use).",
            "",
            "| Comparison | Unit | Saved | Planned |",
            "|---|---|---:|---:|",
            f"| Tool command names | Sets of 24 questions | {commands} | {2 * len(TOOLS)} |",
            f"| Teacher prompt changes | Sets of {8 * COUNTS['fit']} actions | {variants} | {len(FORMS)} |",
            f"| Wording, layout and choice order | Responses | {saved(CROSS / 'teacher', 'partial.json')} | {len(projects())} |",
            f"| Longer reasoning budget | Responses | {saved(LONG / 'teacher', 'progress.json')} | {len(panel())} |",
            "",
        ]
    )
    return lines


def results():
    doc = ["# Dense compression and the research queue", ""]
    file = ROOT / "queue.json"
    if file.exists():
        state = read(file)
        stamp = datetime.fromisoformat(state["time"]).strftime("%b %d at %H:%M %Z")
        current = state["current"] or state["status"]
        doc += [
            f"At dispatch on {stamp}, **{current}** was {state['status']}. The last dispatch had {state['complete']} completed steps, {state['eligible']} eligible including the current step, and {state['waiting']} waiting on prerequisites or retry. The GPU is shared serially with [routing experiments](reports/loop.md). Steps include preparation, fitting and evaluation. The next batch of five fresh tests replaces the preceding batch after it finishes.",
            "",
        ]
        doc += progress(current)
        if state["failed"]:
            doc += [
                f"{len(state['failed'])} steps require review after two attempts.",
                "",
            ]
    doc += [
        "## Does narrowing preserve previous successes?",
        "",
        "Keep the trained routing model at one pass and physically remove feed-forward channels. For each target width compare four rankings with the same ridge reconstruction. Context reserves a quarter of the channels for the largest differences between decision-changing and decision-preserving activation changes. Energy uses mean square activity times output weight energy. Shuffled permutes the context scores before selection. Random chooses channels uniformly. All three matrices get smaller.",
        "",
        "Each row requires an exported checkpoint, a separate reload and a parameter fingerprint check. Lost counts previously correct answers that became wrong against the corresponding parent. Other gains do not cancel them. Latency is the median of ten warm one-token queries. Memory is peak allocated GPU memory during the batched routing test.",
        "",
        "| Model and seed | Params B | GB | Routes / 320 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | ms | GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *development(),
        "",
        "Recovery uses the same 1,920 examples, batch order and query/value adapter rank. Keys use exact targets. Distillation puts half the loss on the same targets and half on the full output distribution of the 3.22B parent at temperature two. This isolates self-distillation during compression.",
        "",
    ]
    doc += (
        conditional_results()
        + mixed_results()
        + interaction_results(grounded)
        + subtraction(grounded)
    )
    tests = confirmation()
    if tests:
        doc += [
            "## Independent checks",
            "",
            "Stable routes require both starts solved under both phrasings in one token each. Hard pairs use direct answers with a 12-token cap. Archive cases require a grounded decision. Lost counts successes of the corresponding one-pass parent. Missed counts successes of the direct 120B teacher. The teacher struggled with the optional archive search command, so retaining its successes alone is a weak tool test.",
            "",
            "| Model | Stable / 320 | Lost | Missed | Hard / 256 | Lost | Missed | Archive / "
            + str(len(cases("confirm")))
            + " | Lost | Missed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *tests,
            "",
        ]
    extended = longer()
    if extended:
        doc += [
            "## Reasoning with more tokens",
            "",
            "The shorter columns censor a single greedy run by the time its answer ended. Only the full run is timed. Each column counts pairs out of 256. Misses count lost 120B successes at 768 tokens.",
            "",
            "| Model | 128 | 384 | 768 | Misses | Unfinished / 512 | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *extended,
            "",
        ]
    doc += [
        "## Fresh comparisons with the 120B teacher",
        "",
        "Each round draws new balance, ordering, grid and evidence pairs. Both variants must be right. The target size and seed rotate. Prior development scores select the candidate with the highest worst relative score across the three tasks. Only the teacher’s previous results set the next difficulty. All models have the same 768-token limit, with all evidence supplied. Tool use is checked separately in the archive.",
        "",
        "Original is the 3.22B parent. Student is the selected smaller checkpoint. Distilled uses a fresh set of completed teacher answers. Key uses exactly the same prompts with independent correct answers. The last column counts training examples. The tests are disjoint from training. Scores at different levels should be interpreted separately.",
        "",
    ]
    panels = waves()
    if panels:
        doc += [
            "| Round · levels | Model | Balance / 16 | Order / 16 | Grid / 16 | Evidence / 16 | All / 64 | Missed | Fit |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *panels,
        ]
    else:
        doc += ["The first round depends on the recovery screens at width 5,120."]
    return "\n".join(doc) + "\n"
