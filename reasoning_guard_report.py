"""Only aggregate outcomes for the unassisted, paired reasoning panel."""

import re
from statistics import mean

from followups import row
from reasoning_guard import (
    ANCESTORS,
    MODES,
    ROOT,
    expected_id,
    models,
    questions,
    validate,
)
from width_study import SEEDS, read

TITLES = {
    "balance": "Arithmetic",
    "order": "Ordering",
    "grid": "Coordinates",
    "evidence": "Corrections",
    "logic": "Logic",
    "riddle": "Riddles",
    "rule": "Grid rule",
    "game": "Switch game",
}


def shaped(q, answer):
    """Loose syntax only. The exact-match scorer remains authoritative."""
    text = answer.strip().casefold()
    if q.domain == "logic":
        names = q.prompt.split(" holds a key.")[0].removeprefix("One of ")
        return text in names.casefold().split(", ")
    if q.domain == "order":
        clues = q.prompt.split(" Who has rank")[0]
        return text in {x.casefold() for x in re.findall(r"\b[A-Z]\b", clues)}
    patterns = {
        "balance": r"-?[0-9]+",
        "grid": r"-?[0-9]+",
        "riddle": "[a-z]{3}",
        "evidence": "[ab]",
        "rule": "[0-9]{3}/[0-9]{3}/[0-9]{3}",
    }
    return bool(re.fullmatch(patterns[q.domain], text))


def errors(data):
    qs = {q.uid: q for q in questions()}
    seen = valid = hit = tokens = 0
    for r in data["rows"]:
        tokens += r["length"]
        seen += r["done"]
        valid += r["done"] and shaped(qs[r["uid"]], r["pred"])
        hit += r["correct"]
    if not hit <= valid <= seen <= len(qs):
        raise ValueError("Inconsistent answer shapes")
    return hit, valid - hit, seen - valid, len(qs) - seen, tokens


def final_answers(data):
    hit, wrong, other, cut, tokens = errors(data)
    empty = sum(r["done"] and not r["pred"].strip() for r in data["rows"])
    if empty > other:
        raise ValueError("Empty answer cannot be well formed")
    return hit, wrong, other - empty, empty, cut, tokens


def outcomes(record, identity, mode):
    items, pairs, groups = validate(record, identity, mode)
    for k in groups:
        hits = {q.uid for q in questions() if q.domain == k and items[q.uid]}
        complete = {key for key in groups[k] if pairs[key]}
        cut = sum(not r["done"] for r in record["rows"] if r["domain"] == k)
        yield k, hits, complete, cut
    games = record["games"]
    success = {g["uid"] for g in games if g["correct"]}
    yield "game", success, success, sum(not g["done"] for g in games)


def by_mode(data):
    rows = []
    only_long = {}
    for (name, title), panels in data.items():
        if not all(mode in panels for mode in MODES):
            continue
        for k, label in TITLES.items():
            before, n = panels["direct"][k]
            after, m = panels["deliberating"][k]
            if name == "teacher":
                only_long[k] = after - before
            target = only_long[k]
            rows.append(
                row(
                    label,
                    title,
                    len(before),
                    len(after),
                    len(before & after),
                    len(after - before),
                    len(before - after),
                    n,
                    m,
                    len(target),
                    len(before & target) if name != "teacher" else "–",
                    len(after & target) if name != "teacher" else "–",
                )
            )
    if not rows:
        return []
    return [
        "### Which reasoning successes depend on the response mode?",
        "",
        "Each count is a complete pair or a game. Kept, Gained and Lost compare the same model at the two limits. Token counts are means per question across all responses, including unfinished ones. The game records omit lengths. The last three columns focus on units that the teacher solved only with deliberation. They count how many such units the student solves directly or with deliberation. The change in mode also changes the prompt, so it cannot isolate the effect of more tokens.",
        "",
        "| Capability | Model | Direct | Long | Kept | Gained | Lost | Direct tokens | Long tokens | Teacher gains | Recovered direct | Recovered long |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def ancestry(paired):
    """Pair by case ID. A missing checkpoint must never change the comparator."""
    series = [
        "teacher",
        "student",
        "core",
        "from_nemotron",
        "iq_program_1917",
        "loop_repeat_1917",
        "narrow_1917_5120_conditional",
        "compact_1917_joint",
        "stepfit_1917_weakpermuted",
    ]
    labels = {
        "teacher": "120B teacher",
        **ANCESTORS,
        "loop_repeat_1917": "3.22B loop training",
        "compact_1917_joint": "2.45B transplant",
        "stepfit_1917_weakpermuted": "2.45B relabeled route fit",
    }
    data = {name: group for (name, _), group in paired.items()}
    if "student" not in data:
        return []
    rows = []
    for mode in MODES:
        complete = {}
        for i, name in enumerate(series):
            if mode not in data.get(name, {}):
                continue
            groups = data[name][mode]
            hits = {
                (k, uid) for k, (s, _) in groups.items() if k != "game" for uid in s
            }
            complete[name] = hits
            prev = complete.get(series[i - 1]) if i > 1 else None
            teacher = complete["teacher"]
            rows.append(
                row(
                    labels[name],
                    mode,
                    len(hits),
                    len(teacher & hits),
                    len(teacher - hits),
                    len(prev - hits) if prev is not None else "–",
                    len(hits - prev) if prev is not None else "–",
                    len(groups["game"][0]),
                )
            )
    return [
        "### Where does reasoning change along the compression path?",
        "",
        "The unedited model has 3.43B text parameters. The first 3.22B export combines narrowing and training. The next three steps train on answers, search actions and repeated layers. All are evaluated in ordinary single-pass mode. The 2.45B body then receives an attention transplant and the relabeled route edit. Each student uses the same input token sequences. Multiple changes can occur at a step, so these comparisons locate a loss without establishing its cause.",
        "",
        "Kept and Missed refer to complete question pairs solved by the teacher in the same mode. Lost and Gained compare each student with its immediate predecessor. A dash means that comparison is unavailable. Games are scored separately.",
        "",
        "| Checkpoint | Mode | Pairs /112 | Kept | Missed | Lost | Gained | Games /24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def results():
    out = [
        "## Does the edit preserve unaided thinking?",
        "",
        "This independent check uses 224 new prompts in 112 pairs and 24 interactive games. Each comparison uses the same per-response limit for the 120B teacher and each student. Direct allows 24 tokens and deliberating allows 768. We withhold tools and references. These examples are reserved for evaluation.",
        "",
        "Each row except the game has 32 questions and 16 pairs. A small change reverses the answer, and the pair counts only if both are correct. Grid rule uses new 3 by 3 grids and three demonstrations of a square symmetry. It is a synthetic test. In the switch game the model must test two different buttons and operate all three lamps in order. Every game counts as one unit. Cut counts unfinished replies or games. Losses count the teacher’s individual answers and complete units missed by the student on identical cases in the same mode.",
        "",
    ]
    candidates = [
        ("teacher", "120B"),
        *ANCESTORS.items(),
        *((n, f"{t} · {seed}") for seed in SEEDS for n, t in models(seed).items()),
    ]
    paired = {}
    games = []
    formats = []
    for mode in MODES:
        refs = {}
        rows = []
        for name, title in candidates:
            path = ROOT / name / (mode + ".json")
            if not path.is_file():
                continue
            if name in ANCESTORS and not (path.parent / "complete.json").is_file():
                continue
            identity = expected_id(name)
            data = read(path)
            by_kind = paired.setdefault((name, title), {}).setdefault(mode, {})
            for k, hits, complete, cut in outcomes(data, identity, mode):
                if k == "game":
                    lengths = "–"
                    games.append(
                        row(
                            title,
                            mode,
                            *(
                                sum(len(g["moves"]) >= i for g in data["games"])
                                for i in (1, 2)
                            ),
                            sum(
                                g["done"] and len(g["moves"]) == 2
                                for g in data["games"]
                            ),
                            len(complete),
                            cut,
                        )
                    )
                else:
                    lengths = f"{mean(r['length'] for r in data['rows'] if r['domain'] == k):.1f}"
                by_kind[k] = (complete, lengths)
                if name == "teacher":
                    refs[k] = hits, complete
                    lost = miss = unique = "–"
                else:
                    a, b = refs[k]
                    lost, miss, unique = (
                        len(a - hits),
                        len(b - complete),
                        len(complete - b),
                    )
                rows.append(
                    f"| {TITLES[k]} | {title} | {len(hits)} | {len(complete)} | {lost} | {miss} | {unique} | {cut} |"
                )
            formats.append(row(title, mode, *final_answers(data)))
        if rows:
            out.extend(
                [
                    f"### {mode.title()} reasoning",
                    "",
                    "| Capability | Model | Correct | Units | Answers lost | Units lost | Student only units | Cut |",
                    "|---|---|---:|---:|---:|---:|---:|---:|",
                    *rows,
                    "",
                ]
            )
        else:
            out.extend([f"{mode.title()} comparisons await the teacher run.", ""])
    if games:
        out.extend(
            [
                "### Where does the switch game break down?",
                "",
                "On 24 hidden layouts, the model chooses its first test and receives feedback. Its second test must use another button. Each pair of distinct tests determines the entire mapping. Finished counts games with both tests and a completed final response. Correct requires the exact control sequence. A wrong or misformatted response fails that check.",
                "",
                "| Model | Mode | First test | Two tests | Finished | Correct | Cut |",
                "|---|---|---:|---:|---:|---:|---:|",
                *games,
                "",
            ]
        )
    if formats:
        out.extend(
            [
                "### Did the model give the wrong answer or miss the format?",
                "",
                "These five outcomes divide the 224 individual replies. A plausible shape means an integer, a listed choice or name, three letters or three slash-separated digit triples, ignoring case and surrounding whitespace. Other form counts nonempty replies. Empty means generation ended but no final answer survived extraction. This can include a missing closing delimiter. Cut counts unfinished answers. Tokens include unfinished responses. Tokenizers and the treatment of end tokens differ across models, so use counts to compare modes within a model.",
                "",
                "| Model | Mode | Correct | Wrong in expected form | Other form | Empty | Cut | Tokens |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *formats,
                "",
            ]
        )
    return out + ancestry(paired) + first_transition() + by_mode(paired)


def transition(before, after):
    earlier = {r["uid"]: r for r in before["rows"]}
    later = {r["uid"]: r for r in after["rows"]}
    if (
        len(earlier) != len(before["rows"])
        or len(later) != len(after["rows"])
        or earlier.keys() != later.keys()
    ):
        raise ValueError("Mismatched transfer questions")
    gained = {i for i, r in later.items() if r["correct"] and not earlier[i]["correct"]}
    lost = {i for i, r in earlier.items() if r["correct"] and not later[i]["correct"]}
    return (
        len(gained),
        sum(not earlier[i]["done"] for i in gained),
        len(lost),
        sum(not later[i]["done"] for i in lost),
    )


def first_transition():
    from condition_report import interval

    rows = []
    for a, b in [("student", "core"), ("student", "wide"), ("wide", "core")]:
        if not all((ROOT / n / "complete.json").is_file() for n in (a, b)):
            continue
        for mode in MODES:
            x, y = [read(ROOT / n / (mode + ".json")) for n in (a, b)]
            _, before, _ = validate(x, expected_id(a), mode)
            _, after, _ = validate(y, expected_id(b), mode)
            delta = [100 * (int(after[i]) - int(before[i])) for i in before]
            rows.append(
                row(
                    ANCESTORS[a],
                    ANCESTORS[b],
                    mode,
                    *transition(x, y),
                    sum(after[i] and not before[i] for i in before),
                    sum(before[i] and not after[i] for i in before),
                    f"{mean(delta):+.2f}",
                    interval(delta),
                )
            )
    if not rows:
        return []
    return [
        "### Did the first export solve questions the original could not finish?",
        "",
        "Compare the same 224 questions before and after each change. Of the newly correct replies, Prior cut counts those that previously ran out of tokens. Of the lost replies, New cut counts timeouts after the change. The last four columns use all 112 pairs. The net change in percentage points has an exploratory 95% interval from 2,000 resamples of whole pairs. Finishing a different subset changes accuracy among finished replies.",
        "",
        "| Before | After | Mode | New right | Prior cut | Lost | New cut | Pairs gained | Pairs lost | Net pp | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
    ]
