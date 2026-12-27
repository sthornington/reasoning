"""Summaries for the local queue and its compression, confirmation and fresh test panels."""

from dataclasses import asdict
from datetime import datetime
from functools import lru_cache

from challenge import challenge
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
from subtraction_report import PROTECTED
from subtraction_report import results as subtraction
from teacher_report import paired_questions, scores
from training_sets import sets
from width_study import METHODS, ROOT, SEEDS, WIDTHS, label, parent, read

TITLES = {
    "context": "Context",
    "random": "Random",
    "energy": "Energy",
    "shuffled": "Shuffled",
}
RECOVERY = {"": "", "_soft": " + distillation", "_keys": " + keys"}


def list_models():
    for seed in SEEDS:
        yield parent(seed), f"Parent · {seed}", seed
        for arm in LARGER:
            yield protected(seed, arm), f"{PROTECTED[arm]} · {seed}", seed
        yield f"sum_{seed}_ordinary", f"Ordinary correction · {seed}", seed
        for width in WIDTHS:
            for method in METHODS:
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
    doc += subtraction(grounded)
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
