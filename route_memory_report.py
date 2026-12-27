"""Paired transfer, token cost and earlier-answer accuracy for the short native field."""

from statistics import mean

from condition_report import interval
from depth_fit import ARMS, FINAL, sample_name
from followups import row
from infer import path_for
from relay_report import depth_scores
from relay_study import check, path
from route_memory import MODELS, cases, marker
from route_memory import check as verify_memory
from width_study import SEEDS, read


def group(rows):
    blocks = {}
    for ((i, n, j), extra, _, _), r in zip(cases(), rows, strict=True):
        blocks.setdefault((n, extra), {})[i, j] = r
    result = {}
    for key, block in sorted(blocks.items()):
        if set(block) != {(i, j) for i in range(24) for j in range(3)}:
            raise ValueError("Missing or repeated starting point")
        hit = {k for k, r in block.items() if r["right"]}
        all3 = {i for i in range(24) if all((i, j) in hit for j in range(3))}
        valid = sum(r["valid"] for r in block.values())
        full = sum(r["earlier"] and r["right"] for r in block.values())
        checkpoints = sum(r["earlier"] for r in block.values())
        result[key] = (
            hit,
            all3,
            valid,
            checkpoints,
            full,
            mean(r["tokens"] for r in block.values()),
            sum(r["cut"] for r in block.values()),
        )
    return result


def compare(x, y):
    left, right = x[0], y[0]
    delta = [
        100 * sum(((i, j) in left) - ((i, j) in right) for j in range(3)) / 3
        for i in range(24)
    ]
    return (
        len(left - right),
        len(right - left),
        len(x[1] - y[1]),
        len(y[1] - x[1]),
        f"{mean(delta):+.2f}",
        interval(delta),
    )


def report():
    out = [
        "### Can two generated letters carry a longer calculation?",
        "",
        "During training, the teacher’s answers at earlier stops provide zero, one or two letters before the final response. The other fits rotate these letters across starting points or replace them with a constant. The prompts, final targets and number of training tokens match across these three fits. The answers come from separate teacher queries. We do not have access to the teacher’s internal algorithm.",
        "",
        "During the free test the student generates its own working tokens, closing delimiter, response prefix, final letter and end token in one pass with a 24-token limit. No length or intermediate result is supplied. A seventh table must have no effect. The teacher comparison uses the six-table questions only. Step five is unseen in training. Earlier direct tests supply the delimiter and prefix instead.",
        "",
    ]
    scores, paired, probes = [], [], []
    teacher_file = path("teacher", FINAL, "deliberating")
    teacher = {}
    if teacher_file.is_file():
        teacher = depth_scores(
            check(read(teacher_file), path_for("teacher").name, FINAL, "deliberating"),
            FINAL,
        )
    titles = {"base": "Starting model", **ARMS}
    for seed in SEEDS:
        data = {}
        for arm in MODELS:
            f = marker(seed, arm)
            if not f.is_file():
                continue
            record = read(f)
            data[arm] = group(verify_memory(record, seed, arm))
            hits, first, second, early, late = zip(*record["probe"], strict=True)
            delta = [b - a for a, b in zip(first, second, strict=True)]
            probes.append(
                row(
                    seed,
                    titles[arm],
                    sum(hits),
                    f"{mean(first):+.3f}",
                    f"{mean(second):+.3f}",
                    f"{mean(delta):+.3f}",
                    interval(delta),
                    int(sum(early)),
                    int(sum(late)),
                )
            )
            direct = depth_scores(
                check(
                    read(path(sample_name(seed, arm, "plain"), FINAL, "direct")),
                    record["meta"]["model"],
                    FINAL,
                    "direct",
                ),
                FINAL,
            )
            for (step, extra), value in data[arm].items():
                hit, sets, valid, earlier, full, tokens, cuts = value
                lost = len(teacher[step][1] - sets) if not extra and teacher else "–"
                scores.append(
                    row(
                        seed,
                        titles[arm],
                        step,
                        7 if extra else 6,
                        valid,
                        earlier if step > 2 else "–",
                        full if step > 2 else "–",
                        len(hit),
                        len(sets),
                        lost,
                        cuts,
                        f"{tokens:.1f}",
                    )
                )
                if not extra:
                    paired.append(
                        row(
                            seed,
                            titles[arm],
                            "Own direct",
                            step,
                            6,
                            *compare(value, direct[step]),
                        )
                    )
                else:
                    paired.append(
                        row(
                            seed,
                            titles[arm],
                            "Own six tables",
                            step,
                            7,
                            *compare(value, data[arm][step, False]),
                        )
                    )
        if "carry" in data:
            for other in MODELS:
                if other == "carry" or other not in data:
                    continue
                for (step, extra), value in data["carry"].items():
                    paired.append(
                        row(
                            seed,
                            titles["carry"],
                            titles[other],
                            step,
                            7 if extra else 6,
                            *compare(value, data[other][step, extra]),
                        )
                    )
    if not scores:
        return out + ["The reloaded model comparison is pending.", ""]
    return out + [
        "Valid requires the native response format and a single final letter. Earlier counts answers with exactly the correct earlier letters. Both also requires a correct final answer. Right counts correct final answers even when earlier letters are wrong. All requires three right final answers on the same set. Lost counts complete sets missed against the deliberating teacher. Tokens includes the end token.",
        "",
        "| Seed | Fit | Steps | Tables | Valid | Earlier | Both | Right /72 | All /24 | Lost | Cut | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
        "Compare X against Y. Gains and losses count individual answers and complete sets separately. Net change in final answers uses 2,000 bootstrap samples of whole sets.",
        "",
        "| Seed | X | Y | Steps | Tables | Gained | Lost | Sets gained | Sets lost | Net pp | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *paired,
        "",
        "In a separate intervention, supply the correct earlier letters on 48 six-step queries. Right counts next-token choices under this assistance. Change one earlier letter at a time to its value on another route and measure the shift in final logit margin toward that route. The difference compares the fourth-step shift to the second-step shift. Switches count reversals of a previously positive margin over 96 comparisons. These assisted results do not enter the free test.",
        "",
        "| Seed | Fit | Right /48 | Step 2 shift | Step 4 shift | Difference | 95% interval | Step 2 switches | Step 4 switches |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *probes,
        "",
    ]
