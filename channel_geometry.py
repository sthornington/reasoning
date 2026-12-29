"""Separate directional fidelity from shrinkage after a physical channel cut."""

import math
import random

import capacity_live as live
import channel_consensus as repair
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

s, j, m = repair.slots, repair.j, repair.m
DONE = j.ROOT / "response-geometry.json"
PANELS = {"fresh": live.fresh, "repeat": live.repeat}
SIZES = {"premise": 32, "fresh": 56, "repeat": 56}


def keys(n):
    return (s.key(n, "anchor"), *(repair.key(n, method) for method in repair.METHODS))


def job():
    from campaign import Work

    return Work(
        "channel-geometry",
        DONE,
        ("./torch-run", "channel_geometry.py"),
        (*(repair.done(n) for n in s.SIZES), *(b.INPUTS for b in PANELS.values())),
    )


def questions(panel):
    bench = PANELS[panel]
    lookup = bench.validate(read(bench.INPUTS)) if panel == "fresh" else bench.cached()
    qs = bench.panel()[0]
    tokens = [lookup[bench.live.DIRECT, q.prompt] for q in qs]
    pairs = [q.uid[:-2] for q in qs[::2]]
    if (
        len(qs) != 2 * SIZES[panel]
        or len(set(map(tuple, tokens))) != len(tokens)
        or len(set(pairs)) != SIZES[panel]
        or any(
            q.uid[:-2] != pairs[i // 2] or q.answer == qs[i ^ 1].answer
            for i, q in enumerate(qs)
        )
    ):
        raise ValueError("Mismatched reasoning inputs")
    return tokens, pairs


def config():
    files, references, parents = {}, {}, set()
    for n in s.SIZES:
        cfg, _, base, energy = repair.config(n)
        parents.add(cfg["parent"])
        docs = {s.key(n, "anchor"): base, **repair.checked(n)["files"]}
        for k in keys(n):
            files[k] = docs[k]["sha256"]
            references[k] = docs[k]["losses"]
        if n == 24:
            ref = energy
        elif energy != ref:
            raise ValueError("Different intact responses")
    if len(parents) != 1 or len(set(files.values())) != 8:
        raise ValueError("Different parent or repeated edit")
    cases = {name: questions(name) for name in PANELS}
    if len({tuple(q) for seqs, _ in cases.values() for q in seqs}) != 224:
        raise ValueError("Repeated prompt")
    return (
        {
            "version": 1,
            "parent": parents.pop(),
            "files": files,
            "reference": digest((ref, references)),
            "panel": m.x.PANELS["repeat"][2],
            "cases": digest(cases),
        },
        ref,
        references,
        cases,
    )


def inputs(tok, seqs):
    import torch

    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v, device="cuda") for v in seqs],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    return ids, (
        torch.arange(len(ids), device=ids.device),
        ids.new_tensor([len(v) - 1 for v in seqs]),
    )


def geometry(ref, response):
    if ref.ndim != 2 or ref.shape != response.shape or not len(ref):
        raise ValueError("Unmatched activations")
    x, y = ref.double(), response.double()
    return list(
        map(
            list,
            zip(
                x.square().sum(1).tolist(),
                y.square().sum(1).tolist(),
                (x * y).sum(1).tolist(),
                (x - y).square().sum(1).tolist(),
                strict=True,
            ),
        )
    )


def decompose(v):
    xx, yy, xy, error = v
    if not all(map(math.isfinite, v)) or min(xx, yy) <= 0 or error < 0:
        raise ValueError("Invalid response energy")
    ratio = math.sqrt(yy / xx)
    cosine = xy / math.sqrt(xx * yy)
    if abs(cosine) > 1 + 1e-10 or not math.isclose(
        1 + ratio**2 - 2 * ratio * cosine, error / xx, rel_tol=1e-10, abs_tol=1e-10
    ):
        raise ValueError("Wrong response distance")
    return ratio, cosine


def effect(before, after):
    if before[0] != after[0]:
        raise ValueError("Intact model changed")
    a, b = decompose(before)
    x, y = decompose(after)
    size = (a - x) * (a + x - b - y)
    direction = (a + x) * (y - b)
    delta = (before[-1] - after[-1]) / before[0]
    if not math.isclose(size + direction, delta, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Decomposition disagrees with direct distance")
    return size, direction, delta, x - a, y - b


def experiment(gg, engine, cfg, energy, previous, cases):
    import torch

    batches = {
        "premise": m.x.panels(engine.tok, "cuda")["repeat"],
        **{k: inputs(engine.tok, seqs) for k, (seqs, _) in cases.items()},
    }
    body = j.t.core.backbone_of(engine)

    def baseline():
        return {k: m.x.forward(body, v) for k, v in batches.items()}

    intact = baseline()
    target = {k: m.x.differences(v) for k, v in intact.items()}
    if target["premise"].square().sum(1).tolist() != energy:
        raise ValueError("Wrong intact model")
    data = {}
    for k in cfg["files"]:
        with j.t.rollback(engine):
            for layer, matrices in zip(body.layers, m.decode(gg, k), strict=True):
                j.t.core.assign(layer, matrices)
            trial = baseline()
        if m.x.losses(trial["premise"], target["premise"]) != previous[k]:
            raise ValueError("Earlier distance failed replay")
        data[k] = {
            name: geometry(target[name], m.x.differences(v))
            for name, v in trial.items()
        }
        if not all(
            torch.equal(value, intact[name]) for name, value in baseline().items()
        ):
            raise ValueError("Activation rollback failed")
        print("Checked", k, flush=True)
    return data


def validate(cfg, data, energy, previous):
    if set(data) != set(cfg["files"]):
        raise ValueError("Missing deployment")
    for n in s.SIZES:
        control = data[keys(n)[0]]
        for k in keys(n):
            if set(data[k]) != set(SIZES):
                raise ValueError("Missing panel")
            for panel, size in SIZES.items():
                values = data[k][panel]
                if len(values) != size:
                    raise ValueError("Incomplete comparison")
                for i, v in enumerate(values):
                    effect(control[panel][i], v)
                    if v[0] != data[keys(24)[0]][panel][i][0]:
                        raise ValueError("Different intact comparison")
                    if panel == "premise" and not (
                        math.isclose(v[0], energy[i], rel_tol=1e-5)
                        and math.isclose(v[-1], previous[k][i], rel_tol=1e-5)
                    ):
                        raise ValueError("Prior activation panel changed")


def checked():
    cfg, energy, previous, cases = config()
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed response geometry")
    validate(cfg, doc["data"], energy, previous)
    return doc["data"], cases


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, energy, previous, cases = config()

    def verify():
        if m.checksum(j.b.o.path(j.b.SOURCE)) != cfg["parent"] or any(
            m.checksum(m.path(k)) != sha for k, sha in cfg["files"].items()
        ):
            raise ValueError("Changed model")

    verify()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(gg, engine, cfg, energy, previous, cases)
    verify()
    if config()[0] != cfg:
        raise ValueError("Changed panel or file")
    validate(cfg, data, energy, previous)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def summarize(base, trial):
    if not base or len(base) != len(trial):
        raise ValueError("Missing paired comparison")
    effects = [effect(a, b) for a, b in zip(base, trial, strict=True)]
    total = sum(v[-1] for v in base)

    def pct(index):
        return (
            100
            * sum(v[0] * d[index] for v, d in zip(base, effects, strict=True))
            / total
        )

    size, cosine = decompose(list(map(sum, zip(*trial, strict=True))))
    return [
        f"{size:.3f}",
        f"{cosine:.3f}",
        f"{pct(0):+.2f}",
        f"{pct(1):+.2f}",
        f"{pct(2):+.2f}",
        sum(v[2] > 0 for v in effects),
        sum(v[2] > 0 and v[3] < 0 and v[4] <= 0 for v in effects),
        sum(v[2] > 0 and v[4] < 0 for v in effects),
    ]


def intervals(panel, before, after, samples=4000):
    """Pairwise bootstrap within each of the original task strata."""
    size = SIZES[panel]
    width = 4 if panel == "premise" else 8
    if len(before) != size or len(after) != size or samples < 40:
        raise ValueError("Wrong bootstrap layout")
    terms = []
    for a, b in zip(before, after, strict=True):
        scale, direction, *_ = effect(a, b)
        terms.append((a[-1], a[0] * scale, a[0] * direction))
    rng = random.Random(732153)
    groups = [terms[i : i + width] for i in range(0, size, width)]
    trials = []
    for _ in range(samples):
        values = [v for group in groups for v in rng.choices(group, k=width)]
        total, scale, direction = map(sum, zip(*values, strict=True))
        trials.append(
            tuple(
                100 * v / total
                for v in (scale, direction, scale - direction, scale + direction)
            )
        )
    bounds = []
    for values in zip(*trials, strict=True):
        ordered = sorted(values)
        lo = samples // 40
        bounds.append(f"{ordered[lo]:+.2f} to {ordered[-lo - 1]:+.2f}")
    return bounds


def decisions(before, after, pair_ids, teacher, control, trial):
    all_pairs = set(pair_ids)
    if not (teacher | control | trial) <= all_pairs or len(pair_ids) != len(all_pairs):
        raise ValueError("Unaligned live outcomes")
    effects = {u: effect(a, b) for u, a, b in zip(pair_ids, before, after, strict=True)}
    improved = {u for u, v in effects.items() if v[2] > 0}
    aligned = {u for u, v in effects.items() if v[4] > 0}
    gained, lost = (trial - control) & teacher, (control - trial) & teacher
    return [
        len(teacher),
        len(control & teacher),
        len(trial & teacher),
        len(gained),
        len(gained & improved),
        len(gained & aligned),
        len(lost),
        len(lost & improved),
        len(lost & aligned),
    ]


def report():
    if not DONE.exists():
        return []
    import reconstruction_report as rec

    data, cases = checked()
    rows, links, bounds = [], [], []
    for panel in SIZES:
        if panel in PANELS:
            bench = PANELS[panel]
            reference = rec.get(bench, panel, "teacher")["pairs"]
        for n in s.SIZES:
            base, *edits = keys(n)
            before = data[base][panel]
            for k in edits:
                bounds.append(
                    row(
                        panel.capitalize(),
                        m.ALL[k],
                        *intervals(panel, before, data[k][panel]),
                    )
                )
            for k in (base, *edits):
                trial = data[k][panel]
                rows.append(
                    row(
                        panel.capitalize(),
                        m.ALL[k],
                        len(trial),
                        *summarize(before, trial),
                    )
                )
            if panel not in PANELS or not live.marker(base, panel).exists():
                continue
            control = live.checked(base, panel)[0]["pairs"]
            for k in edits:
                if live.marker(k, panel).exists():
                    result = live.checked(k, panel)[0]["pairs"]
                    links.append(
                        row(
                            panel.capitalize(),
                            m.ALL[k],
                            *decisions(
                                before,
                                data[k][panel],
                                cases[panel][1],
                                reference,
                                control,
                                result,
                            ),
                        )
                    )
    lines = [
        "### Does a smaller error mean better alignment with a changed premise?",
        "",
        "The [direction test](ACTIVATIONS.md#does-a-smaller-activation-error-reflect-a-better-response-to-evidence) measures the change in final hidden activations between paired questions before generation. Size and cosine pool the response vectors across pairs and use the intact 3.22B parent as reference. Premise reproduces the original distances. Fresh and Repeat use the frozen deliberation prompts from two separate reasoning panels.",
        "",
        "The next three columns split the reduction in squared error against the sorted file into contributions from size and direction. Values are percentage points of baseline squared error. Positive values mean lower error. The split uses each pair separately. Lower counts pairs with less error. Shrink counts those with a smaller response and no better cosine among those pairs. Worse angle counts lower-error pairs whose cosine fell.",
        "",
        "| Panel | File | Pairs | Size | Cosine | Size effect | Direction effect | Total | Lower | Shrink | Worse angle |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Descriptive 95% intervals use 4,000 paired resamples within each task and difficulty group. Size minus direction tests which component contributed more. The predeclared comparison concerns the rotated scales at 2.39B. Other rows provide context. Intervals do not adjust for multiple comparisons.",
        "",
        "| Panel | File | Size effect | Direction effect | Size minus direction | Total |",
        "|---|---|---|---|---|---|",
        *bounds,
        "",
    ]
    if links:
        lines += [
            "For completed evaluations at 768 tokens, compare only the pairs where the 120B teacher solved both questions. Each change is relative to the sorted file of the same width. Lower counts gains or losses with lower activation error. Aligned counts those with higher cosine. These are associations on repeated questions.",
            "",
            "| Panel | File | Teacher | Before | After | Gained | Lower | Aligned | Lost | Lower | Aligned |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *links,
            "",
        ]
    return lines


if __name__ == "__main__":
    run()
