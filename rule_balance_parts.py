"""Separate multiplying, accumulating withdrawals, and combining the two results."""

import re
import sys
from functools import lru_cache

import rule_budget_panel as panel
import rule_product_alone as products
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import Case, digest
from width_study import read

h, t = panel.h, panel.t
live = h.live
ROOT = panel.ROOT / "parts"
INPUTS = ROOT / "tokens.json"
N = 16
SEED = 5610928
PARTS = ("full", "product", "sum", "both")
PIN = "9bd51e92da23a7985ff152ee11b49de73af6bce930da9506364ff25fdad0064f"
TASKS = "5cb6351d39618dee2de2f0a7dfff1e79ebfae5a303cbaed96ef1f4db22de35e6"
TEACHER = panel.TEACHER
WIDE = panel.PARENT
HALF, SMALL = t.groups.STUDIES
BASES = (WIDE, HALF.PARENT, t.handoff.HALF[1], t.contrast.ARMS[0], SMALL.PARENT)
REPAIRS = (t.math_guard.PARENT, *t.math_guard.ARMS)
ROLES = (
    TEACHER,
    *BASES[:2],
    *REPAIRS,
    *t.calc.ARMS,
    *BASES[2:],
    *HALF.ARMS[2:],
    *SMALL.ARMS[2:],
)


def values(q):
    a, b, *cost, last = map(int, re.findall(r"[0-9]+", q.prompt))
    if (
        q.domain != "balance"
        or len(cost) != 4
        or a * b - sum(cost) - last != int(q.answer)
    ):
        raise ValueError("Unexpected calculation")
    return a, b, cost, last


def variants(pair, i):
    left, right = pair
    a, b, cost, last = values(left)
    if values(right) != (a, b, cost, last + 1) or last % 10 == 9:
        raise ValueError("Expected one changed digit")
    start = f"A box held {a} trays, each containing {b} screws."
    total = f"A box held {a * b} screws."
    steps = "Earlier withdrawals were " + ", ".join(map(str, cost)) + "."
    combined = f"Earlier withdrawals totaled {sum(cost)}."
    rows = []
    for kind in PARTS:
        prompt = start if kind in ("full", "sum") else total
        prompt += " " + (steps if kind in ("full", "product") else combined)
        for j, q in enumerate(pair):
            question = (
                prompt
                + f" After taking out {last + j} more, how many remain? Give just the integer."
            )
            if kind == "full" and question != q.prompt:
                raise ValueError("Changed original question")
            rows.append(Case(f"parts-{kind}-{i}-{j}", kind, question, q.answer))
    return rows


@lru_cache(maxsize=1)
def cases():
    used = set()
    for pair in (*products.q.examples(), *products.pairs()[1]):
        used.update(products.keys(*pair))
    for group in (
        products.d.ex.cases(),
        panel.panel()[0],
        h.panel()[0],
        h.previous.panel()[0],
        h.repeat.panel()[0],
    ):
        for q in group:
            if q.domain == "balance":
                a, b, *_ = values(q)
                used.add(tuple(sorted((a, b))))
    result = []
    for seed in range(SEED, SEED + 12):
        tasks = [
            q
            for q in live.panel(seed, "eval", dict.fromkeys(live.KINDS, 4))
            if q.domain == "balance"
        ]
        for a, z in zip(tasks[::2], tasks[1::2], strict=True):
            x, y, _, last = values(a)
            key = tuple(sorted((x, y)))
            if key in used or last % 10 == 9:
                continue
            result.extend(variants((a, z), len(result) // 8))
            used.add(key)
            if len(result) == 8 * N:
                if len({q.prompt for q in result}) != 8 * N:
                    raise ValueError("Repeated intervention")
                return tuple(result)
    raise ValueError("Missing fresh histories")


def validate(tokens):
    prompts = live.pr.prompts(cases(), [])
    ids = tokens["ids"]
    if (
        digest(cases()) != TASKS
        or digest((prompts, ids)) != PIN
        or tokens["digest"] != PIN
    ):
        raise ValueError("Changed arithmetic requests")
    bank = dict(zip(prompts, ids, strict=True))
    for a, b in zip(cases()[::2], cases()[1::2], strict=True):
        x, y = [bank[live.DIRECT, q.prompt] for q in (a, b)]
        if [v - u for u, v in zip(x, y, strict=True) if v != u] != [1]:
            raise ValueError("Expected one token contrast")
    return bank


def prepare():
    tokens = h.repeat.tokenize((cases(), []))
    bank = validate(tokens)
    used = {tuple(ids) for ids in read(panel.INPUTS)["ids"]}
    for step in h.fit.lessons.checked(True):
        for group in step:
            used.update(tuple(p) for p, _ in group)
    if used & {tuple(ids) for ids in bank.values()}:
        raise ValueError("Question overlapped the earlier draw or training")
    ROOT.mkdir(parents=True, exist_ok=True)
    write(INPUTS, tokens)
    print("Verified", N, "sets of four paired calculations", flush=True)


def marker(role):
    if role not in ROLES:
        raise ValueError("Unknown balance trial")
    return ROOT / (role + ".json")


def jobs():
    from campaign import Work

    yield Work(
        "rule-balance-parts-tokens",
        INPUTS,
        ("./torch-run", "rule_balance_parts.py", "prepare"),
        (panel.INPUTS, h.fit.lessons.DONE),
    )
    for role in ROLES:
        req = [INPUTS, panel.marker(TEACHER)]
        if role == TEACHER:
            prefix = ("./vllm-run", "memory_watch.py")
        else:
            prefix = t.job(role, "fresh").command[:-3]
            req.extend((marker(TEACHER), t.family(role)[0].DONE))
            if role != WIDE:
                req.append(marker(WIDE))
            if role in t.math_guard.ARMS:
                req.extend((marker(t.math_guard.PARENT), products.marker(role)))
        yield Work(
            "rule-balance-parts-" + role,
            marker(role),
            (*prefix, "rule_balance_parts.py", role),
            tuple(req),
        )


def plan(role):
    marker(role)
    cfg = panel.plan(role)
    return {
        **cfg,
        "role": TEACHER if role == TEACHER else "parts-" + role,
        "cases": TASKS,
        "inputs": PIN,
        "layouts": digest((live.GAME, [])),
        "seed": SEED,
    }


def checked(role, path=None):
    doc = read(path or marker(role))
    cfg = plan(role)
    live.verify_panel_inputs(cfg, (cases(), [], validate(read(INPUTS))))
    _, pairs, groups = live.check_panel(doc, cfg, cases(), [])
    if set(groups) != set(PARTS) or len(pairs) != 4 * N or doc["games"]:
        raise ValueError("Malformed paired study")
    hits = {key: {i for i in range(N) if pairs[f"parts-{key}-{i}"]} for key in PARTS}
    return hits, doc


def run(role):
    cfg = plan(role)
    opts = {}
    if role != TEACHER:
        study, _ = t.family(role)
        model = (
            t.anchor.m.layer_trial.file_info(t.anchor.MODEL)[0]
            if role == WIDE
            else study.model(role)
        )
        adapter = study.path(role)
        opts = {
            "model_path": model,
            "adapter": adapter,
            "executable": h.m.layer_trial.runtime.SERVER,
        }
    tmp = marker(role).with_suffix(".pending.json")
    live.run_plan(tmp, cfg, panel_inputs=(cases(), [], validate(read(INPUTS))), **opts)
    hits, _ = checked(role, tmp)
    if role != TEACHER and (
        checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]
    ):
        raise ValueError("Changed deployment")
    tmp.replace(marker(role))
    print(
        "Verified paired arithmetic",
        role,
        {k: len(v) for k, v in hits.items()},
        flush=True,
    )


def compare(hits, reference):
    a, b, c, d = (hits[k] for k in PARTS)
    if any(not v <= set(range(N)) for v in (a, b, c, d, reference)):
        raise ValueError("Unknown case")
    return [
        len(a),
        len(a & reference),
        len(reference - a),
        len(a - reference),
        len(b),
        len(c),
        len(d),
        len(d - (a | b | c)),
        len(a & b & c & d),
    ]


OUTCOMES = ("exact", "offset", "flat", "other", "format", "unfinished")


def classify(left, right):
    """Diagnostic only. Keep the original strict scoring for complete pairs."""
    if not left["done"] or not right["done"]:
        return "unfinished"
    a, b = (r["pred"].strip() for r in (left, right))
    if not all(re.fullmatch(r"0|-?[1-9][0-9]*", s) for s in (a, b)):
        return "format"
    if left["correct"] and right["correct"]:
        return "exact"
    if int(a) - int(b) == 1:
        return "offset"
    return "flat" if a == b else "other"


def outcomes(doc, hits):
    groups = {k: {name: set() for name in OUTCOMES} for k in PARTS}
    rows = doc["rows"]
    for j, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        i, part = divmod(j, len(PARTS))
        key = PARTS[part]
        if (a["uid"], b["uid"]) != (f"parts-{key}-{i}-0", f"parts-{key}-{i}-1"):
            raise ValueError("Expected paired withdrawals in order")
        groups[key][classify(a, b)].add(i)
    if len(rows) != 8 * N or any(groups[k]["exact"] != hits[k] for k in PARTS):
        raise ValueError("Outcome counts disagree with verified pairs")
    return groups


def transfer(before, current):
    """Pair the same histories in both versions of each multiplication condition."""
    universe = set(range(N))
    for hits in (before, current):
        if set(hits) != set(PARTS) or any(not v <= universe for v in hits.values()):
            raise ValueError("Unmatched inventory histories")
    changes = []
    for keys in (("full",), ("full", "sum"), ("product", "both")):
        old, now = (set.intersection(*(v[k] for k in keys)) for v in (before, current))
        changes.extend([len(now), len(now - old), len(old - now)])
    missed = universe - before["full"]
    p, s = missed & before["product"], missed & before["sum"]
    bins = (p - s, s - p, p & s, missed - p - s)
    rescued = [(len(b), len(b & current["full"])) for b in bins]
    if sum(x for _, x in rescued) != changes[1]:
        raise ValueError("Unassigned recovery")
    return changes, rescued


def repair_rows(records):
    if not records:
        return []
    reference = records[t.math_guard.PARENT]
    changes, recoveries = [], []
    for role, hits in records.items():
        stats, rescued = transfer(reference, hits)
        changes.append(row(role, *stats))
        recoveries.append(
            row(role, *(f"{passed}/{n}" if n else "–" for n, passed in rescued))
        )
    return [
        "### Did product gains transfer to complete inventory decisions?",
        "",
        "The [transfer test](ACTIVATIONS.md#does-a-multiplication-repair-transfer-to-multistep-calculations) compares each edit to paired-high on the same 16 histories. Full requires the original calculation. Multiply requires success on both Full and Sum. Supplied requires success on both Product and Both. Each success requires two exact final answers. Gains and losses compare the same histories.",
        "",
        "| File | Full | Gained | Lost | Multiply | Gained | Lost | Supplied | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
        "Each fraction counts unaided recoveries among High's Full misses. The columns identify which single hints helped High on those histories. A dash indicates no such histories.",
        "",
        "| File | Product only | Sum only | Either | Neither |",
        "|---|---:|---:|---:|---:|",
        *recoveries,
        "",
    ]


def report():
    if not marker(TEACHER).is_file():
        return []
    counts = []
    switches = []
    differences = []
    rescues = []
    costs = []
    repairs = {}
    for role in ROLES:
        if not marker(role).is_file():
            continue
        hits, doc = checked(role)
        if role == TEACHER:
            teacher = hits
        if role in REPAIRS:
            repairs[role] = hits
        counts.append(row(role, *compare(hits, teacher["full"])))
        groups = outcomes(doc, hits)
        for key, bins in groups.items():
            differences.append(row(role, key, *(len(bins[k]) for k in OUTCOMES)))
        offset = groups["full"]["offset"]
        product = offset & hits["product"]
        summed = offset & hits["sum"]
        rescues.append(
            row(
                role,
                len(offset),
                len(product - summed),
                len(summed - product),
                len(product & summed),
                len(offset - (product | summed)),
                len(offset & hits["both"]),
            )
        )
        for x, y in (
            ("full", "product"),
            ("full", "sum"),
            ("product", "both"),
            ("sum", "both"),
        ):
            a, b = hits[x], hits[y]
            target = teacher[y]
            switches.append(
                row(
                    role,
                    x,
                    y,
                    len(a),
                    len(b),
                    len(b - a),
                    len(a - b),
                    len(target),
                    len(b & target),
                    len(target - b),
                )
            )
        tokens = sum(r["length"] for r in doc["rows"])
        elapsed = sum(dt for dt, _ in doc["calls"])
        buffers = sum(doc["buffers"].values())
        costs.append(
            row(role, tokens, f"{elapsed:.2f}", f"{buffers:,.2f}" if buffers else "–")
        )
    return [
        "### Which part of the calculation depends on the missing weights?",
        "",
        "The [arithmetic controls](ACTIVATIONS.md#does-supplying-the-product-or-summing-the-withdrawals-restore-the-balance) reuse 16 new histories four ways. Each pass requires both sides of a one-unit change. Full gives neither intermediate result. Product gives the starting quantity directly. Sum combines the earlier withdrawals. Both makes both changes. Only both counts histories rescued exclusively in that condition. All requires eight correct answers for the same history.",
        "",
        "Teacher overlap in the first table refers to Full alone. Only Full measures unaided performance on the original task. Simplifying a prompt also changes its wording and token positions.",
        "",
        "| File | Full | Teacher kept | Missed | Added | Product | Sum | Both | Only both | All |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *counts,
        "",
        "Each row changes one part of the calculation. The last three columns compare with the teacher on the destination wording.",
        "",
        "| File | From | To | Prior | Now | Gained | Lost | Teacher | Kept | Missed |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *switches,
        "",
        "Offset means two wrong integers with the right one-unit decrease. Flat repeats the same integer. Other covers every other change between two integers. Unfinished takes priority if either response failed to finish. Format requires two finished responses with at least one answer outside standard integer notation. Only Exact earns credit.",
        "",
        "| File | Wording | Exact | Offset | Flat | Other | Format | Unfinished |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *differences,
        "",
        "Of the Full pairs with a common offset, which became exactly correct? The middle four columns compare the two single hints on the same histories. The final column separately measures performance with both hints.",
        "",
        "| File | Offset | Product alone helped | Sum alone helped | Either helped | Neither helped | Correct with both |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rescues,
        "",
        "All files have up to 768 tokens per answer. Students reserve room for a final answer. Times cover generation on all 128 questions. The 120B teacher uses a different engine.",
        "",
        "| File | Tokens | Seconds | Server buffers in MiB |",
        "|---|---:|---:|---:|",
        *costs,
        "",
        *repair_rows(repairs),
    ]


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else run(sys.argv[1])
