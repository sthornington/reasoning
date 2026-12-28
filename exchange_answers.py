"""Match changes in premise response to 768-token decisions on the very same pairs."""

import argparse
from functools import lru_cache

import layer_reserve as z
import projection_exchange as x
import projection_gain as plain
import stream_balance as s
from inquiry import write
from skills_probe import digest
from width_study import read

live = z.live
ROOT = x.t.ROOT / "answers-at-exchange"
INPUTS = ROOT / "inputs.json"


def arms(n):
    base, fit, _ = x.sources(n)
    return [base, x.keys(n)[0], plain.key(n), *x.keys(n)[1:], fit]


FILES = ("teacher", z.t.INTACT, *arms(24), *arms(14))


@lru_cache(maxsize=1)
def cases():
    seed, count, _ = x.PANELS["repeat"]
    cases = s.fresh(seed)
    result = [q for i in range(0, 128, 16) for q in cases[i : i + 2 * count]]
    if (
        len(result) != 64
        or len({q.uid for q in result}) != 64
        or len({q.prompt for q in result}) != 64
    ):
        raise ValueError("Not the 32 replication pairs")
    for a, b in zip(result[::2], result[1::2], strict=True):
        if (
            a.uid[:-1] != b.uid[:-1]
            or a.domain != b.domain
            or a.answer.casefold() == b.answer.casefold()
        ):
            raise ValueError("Unpaired questions")
    return result


def validate_tokens(seq):
    if digest(seq) != x.PANELS["repeat"][2]:
        raise ValueError("Different from the activation scan")
    return dict(zip([(live.DIRECT, q.prompt) for q in cases()], seq, strict=True))


def inputs():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    seq = live.pr.tokenize(tok, [(live.DIRECT, q.prompt) for q in cases()])[
        "deliberating"
    ]
    validate_tokens(seq)
    write(INPUTS, seq)


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown deployment")
    return ROOT / (k + ".json")


def spec(k):
    marker(k)
    prompts = validate_tokens(read(INPUTS))
    req = live.pr.prompts(cases(), [])
    return {
        **z.spec(k),
        "cases": digest(cases()),
        "layouts": digest((live.GAME, [])),
        "inputs": digest((req, [prompts[p] for p in req])),
        "exchange": x.PANELS["repeat"][2],
    }


def summarize(doc, cfg):
    hits, pairs, groups = live.check_panel(doc, cfg, cases(), [])
    if set(groups) != set(s.s.lessons.KINDS) or any(
        len(g) != 8 for g in groups.values()
    ):
        raise ValueError("Missing reasoning family")
    wins = [pairs[q.uid.rsplit("-", 1)[0]] for q in cases()[::2]]
    if len(wins) != 32 or sum(wins) != sum(pairs.values()):
        raise ValueError("Incomplete comparison")
    return sum(hits.values()), wins


def checked(k):
    return summarize(read(marker(k)), spec(k))


def cross(reference, prior, after, before, edited):
    """Partition each teacher success by previous correctness and internal error sign."""
    parts = [[0, 0, 0, 0], [0, 0, 0, 0]]
    for solved, old, new, a, b in zip(
        reference, prior, after, before, edited, strict=True
    ):
        if solved:
            counts = parts[int(b >= a)]
            counts[int(bool(old)) * 2] += 1
            counts[int(bool(old)) * 2 + 1] += int(old != new)
    return parts


def run(k):
    prompts = validate_tokens(read(INPUTS))
    kwargs = {}
    if k in x.t.FILES:
        kwargs["model_path"] = x.t.path(k)
    elif k == z.t.INTACT:
        kwargs["model_path"] = x.t.b.o.path(x.t.b.SOURCE)
    live.run_plan(marker(k), spec(k), panel_inputs=(cases(), [], prompts), **kwargs)
    checked(k)


def jobs():
    from campaign import Work

    yield Work(
        "exchange-answer-inputs",
        INPUTS,
        ("./torch-run", "exchange_answers.py", "inputs"),
        (live.INPUTS,),
    )
    for k in FILES:
        deps = [INPUTS]
        if k == "teacher":
            cmd = ("./vllm-run", "memory_watch.py")
        else:
            cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
            deps.append(marker("teacher"))
            if k in x.t.FILES:
                n, _ = x.t.role(k)
                deps.extend([x.marker(n), marker(z.t.INTACT)])
                if k == plain.key(n):
                    deps.append(plain.marker(n))
                if k != arms(n)[0]:
                    deps.append(marker(arms(n)[0]))
        yield Work(
            "exchange-answer-" + k,
            marker(k),
            (*cmd, "exchange_answers.py", k),
            tuple(deps),
        )


def ratio(numer, denom):
    return f"{numer}/{denom}" if denom else "–"


def report():
    from followups import row

    if not marker("teacher").exists():
        return []
    reference = checked("teacher")[1]
    totals, linked, detail = [], [], []
    for k in FILES:
        if not marker(k).exists():
            continue
        answer_count, now = checked(k)
        doc = read(marker(k))
        label = z.FILES[k]
        ncorrect = sum(a and b for a, b in zip(reference, now, strict=True))
        baseline = k
        if k in x.t.FILES:
            n, _ = x.t.role(k)
            baseline = arms(n)[0]
        prior = checked(baseline)[1] if baseline != k else now
        hits = sum(old and ok for old, ok in zip(prior, reference, strict=True))
        gains = sum(
            not old and v and ok
            for old, v, ok in zip(prior, now, reference, strict=True)
        )
        lost = sum(
            old and not v and ok
            for old, v, ok in zip(prior, now, reference, strict=True)
        )
        if ncorrect != hits + gains - lost:
            raise ValueError("Incorrect behavioral comparison")
        seconds = sum(time for time, _ in doc["calls"])
        buffers = sum(doc["buffers"].values())
        totals.append(
            row(
                label,
                answer_count,
                sum(now),
                ncorrect,
                sum(reference) - ncorrect,
                gains,
                lost,
                f"{buffers:,.1f}" if buffers else "–",
                f"{seconds:.1f}",
            )
        )
        for domain in s.s.lessons.KINDS:
            keep = [i for i, q in enumerate(cases()[::2]) if q.domain == domain]
            detail.append(
                row(
                    label,
                    domain,
                    sum(reference[i] for i in keep),
                    sum(now[i] for i in keep),
                    sum(reference[i] and now[i] for i in keep),
                    sum(reference[i] and prior[i] and not now[i] for i in keep),
                )
            )
        if k == baseline:
            continue
        x.checked(x.keys(n)[0])
        files = read(x.marker(n))["results"]["files"]
        before = files[baseline]["losses"]
        after = (plain.checked(n) if k == plain.key(n) else files[k])["losses"]
        parts = cross(reference, prior, now, before, after)
        for kind, (misses, won, prior_hits, dropped) in zip(
            ("Lower", "Equal or higher"), parts, strict=True
        ):
            linked.append(
                row(
                    label,
                    kind,
                    misses + prior_hits,
                    ratio(won, misses),
                    ratio(dropped, prior_hits),
                )
            )
        if (sum(v[1] for v in parts), sum(v[3] for v in parts)) != (gains, lost):
            raise ValueError("Inconsistent pair assignments")
    out = [
        "### Does a better response to the premise predict which answers survive?",
        "",
        "The [decision test](ACTIVATIONS.md#does-a-better-response-to-the-premise-predict-which-answers-survive) uses the exact 32 replication pairs from the exchange experiment. Each question allows 768 tokens. All students reserve space for a final answer and see the same question tokens as in the activation test. The 120B teacher uses its own template and stopping rule. No model sees a partner's activations during answer generation. Games and tools have separate evaluations.",
        "",
        "Kept and Missed refer to the same teacher successes. Gained and Lost compare these with the local cut of the same width. The teacher and intact student serve as references. Timing covers the 64 questions with model loading excluded. Runtime buffers are recorded only for local student files.",
        "",
        "| File | Singles /64 | Pairs /32 | Kept | Missed | Gained | Lost | Buffers MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "| File | Skill | Teacher /8 | Solved /8 | Kept | Lost |",
        "|---|---|---:|---:|---:|---:|",
        *detail,
        "",
    ]
    if linked:
        out += [
            "The last table separates the teacher successes by whether an edit reduced the squared error of that pair's internal response. Gains are divided by the cut's misses in that group. Losses are divided by its successes. A dash means there were no eligible pairs. Check those denominators before comparing rates.",
            "",
            "| File | Error versus cut | Teacher pairs | Gains / misses | Losses / hits |",
            "|---|---|---:|---:|---:|",
            *linked,
            "",
        ]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=(*FILES, "inputs"))
    role = cli.parse_args().role
    if role == "inputs":
        inputs()
    else:
        run(role)
