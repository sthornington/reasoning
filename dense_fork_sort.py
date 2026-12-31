"""Organize widths using the causal response during a new six-statement task."""

import itertools
import random
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import dense_rule_fork as f
import dense_rule_fork_report as report
import dense_width_slot as width
from binding_portable import checksum
from skills_probe import digest
from width_study import read

g, c, p, s = f.g, f.c, f.p, width.s
ROOT = f.ROOT / "sort"
INPUTS = ROOT / "six.json"
RESULT = ROOT / "causal.json"
SEED = 19568747
STRONG, LOW, SILENCE, RANDOM = MIXED = ("contrast", "quiet", "silence", "random")
SLICED = "sliced"
ARMS = (*MIXED, SLICED)


@lru_cache(maxsize=1)
def questions():
    # A new calibration family. Include no prompts, activations or predictions
    # from four- or five-statement evaluation families in the selection.
    rng = random.Random(SEED)
    pool = [x for n in (1, 2, 3) for x in itertools.combinations(range(4), n)]
    seen, output = set(), []
    for _ in range(50000):
        clauses = tuple((x, bool(rng.randrange(2))) for x in rng.sample(pool, 6))
        scores = g.g.counts(clauses)
        if scores.count(2) != 1 or scores.count(4) != 1:
            continue
        key = g.identity(clauses)
        if key in seen:
            continue
        i = len(seen)
        seen.add(key)
        names = tuple(rng.sample(g.t.gen.NAMES, 4))
        for j, form in enumerate((clauses, g.negate(clauses))):
            scores = g.g.counts(form)
            for need, number in ((2, "two"), (4, "four")):
                head = f"One of {', '.join(names)} holds a key. Exactly {number} of these six statements must be true."
                body = "".join(
                    f" The holder is {'not ' if negative else ''}one of [{', '.join(names[k] for k in members)}]."
                    for members, negative in form
                )
                output.append(
                    g.Question(
                        f"fit-{i}-{j}-{need}",
                        "six",
                        head + body,
                        names[scores.index(need)],
                        names,
                        scores,
                        need,
                    )
                )
        if len(seen) == 56:
            break
    if len(output) != 224 or len({x.prompt for x in output}) != 224:
        raise ValueError("Insufficient calibration structures")
    f.r.check_groups(output)
    return output


def input_config():
    return {
        "draw": digest(questions()),
        "seed": SEED,
        "program": [
            checksum(Path(x.__file__)) for x in (g, g.g, g.t.f.h.repeat, g.live.pr)
        ],
    }


def inputs(file=INPUTS):
    ids = c.load(file, input_config())
    f.paired(ids)
    if len(set(map(tuple, ids))) != f.N or any(
        not 2 <= len(x) < 768 or x[-1] != 34 for x in ids
    ):
        raise ValueError("Invalid input")
    return ids


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not INPUTS.exists():
        qs = questions()
        ps = g.live.pr.prompts(qs, [])
        token = g.t.f.h.repeat.tokenize((qs, []))
        if token["digest"] != digest((ps, token["ids"])):
            raise ValueError("Tokenization drift")
        table = dict(zip(ps, token["ids"], strict=True))
        ids = [table[g.live.DIRECT, q.prompt] for q in qs]
        c.save(INPUTS, input_config(), ids, inputs)
    print("Verified six-statement calibration", len(inputs()), flush=True)


def buckets():
    adapted = sorted(width.f.SITES)
    plain = sorted(set(range(26)) - set(adapted))
    if len(adapted) != 16 or len(plain) != 10:
        raise ValueError("Adapter changed")
    return [adapted[i : i + 4] for i in range(0, 16, 4)] + [plain[:5], plain[5:]]


def choose(scores, zero):
    if len(scores) != 26 or len(zero) != 26:
        raise ValueError("Incomplete ranking")
    result = {arm: [] for arm in ARMS}
    rng = random.Random(SEED + 1)
    for group in buckets():
        selected = max(group, key=lambda i: scores[i])
        result[STRONG].append(selected)
        result[LOW].append(
            min((i for i in group if i != selected), key=lambda i: abs(scores[i]))
        )
        result[SILENCE].append(max(group, key=lambda i: zero[i]))
        result[RANDOM].append(rng.choice(group))
    return {k: sorted(v) for k, v in result.items()}


def measure(data):
    halves = []
    for gset in (range(28), range(28, 56)):
        _, forks, clean, eligible = report.population(data, gset)
        if not eligible:
            raise ValueError("No stable calibration forks")
        effects = [report.effect(data, eligible, 2 * i + 1) for i in range(26)]
        halves.append(
            {
                "forks": len(forks),
                "clean": len(clean),
                "eligible": len(eligible),
                "groups": len(effects[0][0]),
                "scores": [report.fmean(x[0]) for x in effects],
                "zero": [x[2] for x in effects],
            }
        )
    plans = choose(halves[0]["scores"], halves[0]["zero"])
    return {"halves": halves, "plans": plans}


def config():
    return {
        "inputs": read(INPUTS)["digest"],
        "files": s.files(s.WIDE)[1],
        "engine": f.built(f.SITE),
        "native": p.built(),
        "program": [checksum(Path(x)) for x in (__file__, report.__file__)],
        "strata": buckets(),
    }


def checked(file=RESULT):
    inputs()
    info = c.load(file, config())
    f.validate(f.SITE, info["rows"], info["reference"])
    if info["selection"] != measure(info["rows"]):
        raise ValueError("Recalculated placements changed")
    return info["selection"]


def run():
    if RESULT.exists():
        return checked()
    ids = inputs()
    cfg = config()
    files = s.verify(s.WIDE)
    payload = f.r.encode(ids)
    # Check autonomous paths in two orders, independently of the instrumented run.
    order = list(range(224))
    random.Random(SEED + 2).shuffle(order)
    mixed = []
    for j, i in enumerate(order):
        if j % 12 == 0:
            mixed.append(f"1 {min(12, 224 - j)}")
        mixed.append(" ".join(map(str, [i, len(ids[i]), *ids[i]])))

    def one(args, requests, key):
        log = ROOT / (key + ".log")
        with log.open("w") as err:
            result = subprocess.check_output(
                list(map(str, args)), env=p.env(), input=requests, text=True, stderr=err
            )
        if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
            raise ValueError("Unexpected placement")
        return result

    lines = iter(
        one(
            [p.EXE, *files], payload + "\n".join(mixed) + "\n", "independent"
        ).splitlines()
    )
    if next(lines) != "READY":
        raise ValueError("Missing startup")
    original = [f.response(lines) for _ in ids]
    for i in order:
        y, delta = p.prediction(next(lines))
        if delta or original[i] != [y.text, y.tokens, y.done, y.state]:
            raise ValueError("Order-dependent calibration")
    if list(lines) != ["VERIFIED"]:
        raise ValueError("Unverified originals")
    print("Independent calibration paths verified", flush=True)
    rows = f.decode(f.SITE, one([f.paths(f.SITE)[0], *files, -1], payload, "measure"))
    f.validate(f.SITE, rows, original)
    results = measure(rows)
    s.verify(s.WIDE)
    c.save(
        RESULT,
        cfg,
        {"reference": original, "rows": rows, "selection": results},
        checked,
    )
    print(
        "Verified causal rankings",
        [h["eligible"] for h in results["halves"]],
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "fork-sort-inputs",
        INPUTS,
        ("./torch-run", "dense_fork_sort.py", "prepare"),
        (p.READY,),
    )
    yield Work(
        "fork-sort-rank",
        RESULT,
        (*g.c.d.job().command[:-2], "dense_fork_sort.py", "run"),
        (INPUTS, f.paths(f.SITE)[1], p.READY),
    )


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
