"""Cross-score changes in exported student predictions against both teachers."""

import argparse
import gc
import json
import math
import random

import writer_teacher as y
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

d, w, t = y.d, y.w, y.t
SEED = 648732
FRESH = "654b4720ecbcd085df645d649f32ccbd5ac6733a4ed4a4ebe87242aff501a832"
TOKENS = "3b392f4b73ceb8444eeabbd0aeafb5219738cac9f9892a2c39d994bc4224fbab"
PAIRS = 64
REPLAY = 2 * w.HOLD
TEACHERS = {"14B": "dense", "8B": y.ROLE}


def files(n):
    return {"14B": [w.keys(n)[0], *d.keys(n)], "8B": y.keys(n)}


def marker(n):
    return t.marker(n).with_name(f"writer-effect-{n}.json")


def job(n):
    from campaign import Work

    return Work(
        f"writer-effect-{n}",
        marker(n),
        ("./torch-run", "writer_effect.py", str(n)),
        (d.marker(n), y.marker(n)),
    )


def fresh():
    qs = [q.prompt for q in w.bal.fresh(SEED)]
    exclude = set(
        w.questions() + d.fresh() + [q.prompt for q in w.p.s.live.questions()]
    )
    if len(set(qs) - exclude) != 2 * PAIRS or digest(qs) != FRESH:
        raise ValueError("Repeated or changed questions")
    return qs


def prompts(tok):
    live = w.p.s.live
    extra = live.pr.tokenize(tok, [(live.DIRECT, q) for q in fresh()])["deliberating"]
    if digest(extra) != TOKENS:
        raise ValueError("Changed fresh evaluation inputs")
    return d.prompts(tok)[w.FIT :] + extra


def config(n):
    paired = files(n)
    y.checked(paired["8B"][0])
    original = read(d.marker(n))
    counterpart = read(y.marker(n))
    return {
        "version": 1,
        "width": n,
        "seed": SEED,
        "fresh": digest(fresh()),
        "tokens": TOKENS,
        "receipts": [doc["digest"] for doc in (original, counterpart)],
        "cut": original["config"]["cut"],
        "hashes": {
            w.pg.base(n): original["config"]["cut"],
            paired["14B"][0]: original["config"]["reference"],
            **{
                k: v["sha256"]
                for doc in (original, counterpart)
                for k, v in doc["data"]["edits"].items()
            },
        },
    }


def moments(true, wrong, pred, swapped):
    """One observation per pair. Sum positions and tokens, average directions."""
    if (
        not true.shape == wrong.shape == pred.shape == swapped.shape
        or len(true) % 2
        or true.ndim != 3
    ):
        raise ValueError("Unmatched response arrays")
    target = true.sqrt() - wrong.sqrt()
    observed = pred.sqrt() - swapped.sqrt()
    return [
        v.flatten(1).sum(1).reshape(-1, 2).mean(1).tolist()
        for v in (target.square(), observed.square(), target * observed)
    ]


def scores(parts):
    target, observed, cross = map(sum, parts)
    if (
        target <= 0
        or observed < 0
        or abs(cross) > math.sqrt(target * observed) * (1 + 1e-5)
    ):
        raise ValueError("Invalid response moments")
    gain = cross / target
    magnitude = math.sqrt(observed / target)
    return gain, magnitude, math.sqrt(max(0, 1 + observed / target - 2 * gain))


def compare(ref, fit, draws=2000):
    """Positive differences favor the response fit on each measure."""
    if len(ref[0]) != PAIRS or ref[0] != fit[0]:
        raise ValueError("Different response targets")
    a, b = scores(ref), scores(fit)
    rng = random.Random(SEED)
    changes = []
    for _ in range(draws):
        ids = [i // 8 * 8 + rng.randrange(8) for i in range(PAIRS)]
        x, z = (scores([[v[i] for i in ids] for v in parts]) for parts in (ref, fit))
        changes.append((z[0] - x[0], x[2] - z[2]))
    result = []
    for i, val in enumerate((b[0] - a[0], a[2] - b[2])):
        boot = sorted(c[i] for c in changes)
        result.extend(
            [
                f"{val:+.4f}",
                f"{boot[int(0.025 * draws) - 1]:+.4f} to {boot[int(0.975 * draws) - 1]:+.4f}",
            ]
        )
    return result


def references(n):
    a = read(d.marker(n))["data"]
    b = read(y.marker(n))["data"]
    return {
        label: {
            w.pg.base(n): data["baseline"],
            **({w.keys(n)[0]: a["original"]} if label == "14B" else {}),
            **{k: v["saved"] for k, v in data["edits"].items()},
        }
        for label, data in (("14B", a), ("8B", b))
    }


def measure(pred, swapped, targets, checks, k):
    result = {}
    for label, target in targets.items():
        true, wrong = target["guide"], target["partner"]
        if k in checks[label]:
            trial = w.distances(*(v[:REPLAY] for v in (true, wrong, pred, swapped)))
            if trial != checks[label][k]:
                raise ValueError("Failed previous panel replay")
        result[label] = moments(*(v[REPLAY:] for v in (true, wrong, pred, swapped)))
    return result


def verify(doc, cfg):
    data = doc["data"]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(data) != set(cfg["hashes"])
    ):
        raise ValueError("Different files")
    return validate_moments(data)


def validate_moments(data):
    ref = next(iter(data.values()))
    for results in data.values():
        if set(results) != set(TEACHERS):
            raise ValueError("Missing reference")
        for label, parts in results.items():
            if (
                len(parts) != 3
                or any(len(v) != PAIRS or not all(map(math.isfinite, v)) for v in parts)
                or parts[0] != ref[label][0]
                or min(parts[0]) <= 0
                or min(parts[1]) < 0
                or any(
                    abs(c) > (a * b) ** 0.5 * (1 + 1e-5)
                    for a, b, c in zip(*parts, strict=True)
                )
            ):
                raise ValueError("Invalid matched moments")
            scores(parts)
    return data


def evaluate_files(n, cfg, checks, encode):
    import torch

    import card_focus

    torch.set_num_threads(2)
    base = w.pg.base(n)
    drops = t.checked(base)["drop"]
    data = {}

    def evaluate(engine, k):
        pred = w.distributions(engine, qs, work)
        swapped = w.distributions(engine, qs, work, True)
        return measure(pred, swapped, targets, checks, k)

    with torch.no_grad():
        qs, work = w.contexts(n, cfg, drops, encode=encode)
        if digest(work[:REPLAY]) != read(y.marker(n))["data"]["held_work"]:
            raise ValueError("Changed held-out work")
        gc.collect()
        torch.cuda.empty_cache()
        targets = {
            label: w.targets(qs, work, encode=encode, control=False, guide=role)
            for label, role in TEACHERS.items()
        }
        with (
            card_focus.deployed(t.b.SOURCE) as (engine, g),
            w.decoded(engine, g, t.path(base), drops, True),
        ):
            data[base] = evaluate(engine, base)
            for k, sha in cfg["hashes"].items():
                if k == base:
                    continue
                if w.checksum(t.path(k)) != sha:
                    raise ValueError("Changed file")
                with w.decoded(engine, g, t.path(k), drops, False):
                    data[k] = evaluate(engine, k)
                print("Cross-scored", k, flush=True)
            if evaluate(engine, base) != data[base]:
                raise ValueError("Changed predictions after rollback")
    if any(w.checksum(t.path(k)) != sha for k, sha in cfg["hashes"].items()):
        raise ValueError("Changed file after test")
    return data


def run(n):
    cfg = config(n)
    data = evaluate_files(n, cfg, references(n), prompts)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(json.loads(json.dumps(doc)), config(n))
    write(marker(n), doc)
    verify(read(marker(n)), cfg)


def retained(teacher, student):
    return [len(student & teacher), len(teacher - student)]


def overlaps(teacher, first, second):
    """Count the same gained and lost cases for two interventions."""
    a, b = first
    c, h = second
    return [
        len(teacher & ids)
        for ids in (
            (b - a) & (h - c),
            (a - b) & (c - h),
            ((a - b) & (h - c)) | ((b - a) & (c - h)),
        )
    ]


def deployment():
    import gate_trial as gate
    import layer_reserve as z

    scores, changes, shared = [], [], []
    if not z.marker("teacher").exists():
        return []
    ref = z.checked("teacher")
    tools = (
        gate.checked("teacher", "direct")[0]
        if gate.marker("teacher", "direct").exists()
        else None
    )
    for n, label in t.WIDTHS.items():
        base = w.pg.base(n)
        variants = files(n)
        done = {}
        for k in (base, *variants["14B"], *variants["8B"]):
            out = []
            if z.marker(k).exists():
                done[k] = z.checked(k)
                pairs, wins, _, seconds, mib = done[k]
                out = [
                    len(pairs),
                    *retained(ref[0], pairs),
                    len(wins & ref[1]),
                    f"{mib:,.1f}",
                    f"{seconds:.1f}",
                ]
            stats = []
            if tools and gate.marker(k, "direct").exists():
                run = gate.checked(k, "direct")[0]
                for metric in ("minimal", "reading"):
                    stats.extend(retained(tools[metric], run[metric]))
            if stats or out:
                scores.append(
                    row(t.FILES[k], *(out or ["–"] * 6), *(stats or ["–"] * 4))
                )
        for i, control in (
            (0, "Ordinary"),
            (2, "Flat"),
            (3, "Reversed"),
            (None, "Original cut"),
        ):
            contrasts = []
            for train, group in variants.items():
                a, b = base if i is None else group[i], group[1]
                if a in done and b in done:
                    changes.append(
                        row(
                            label,
                            train,
                            control,
                            *t.teacher_counts(ref[:3], done[a], done[b]),
                        )
                    )
                    contrasts.append((done[a][0], done[b][0]))
            if len(contrasts) == 2:
                shared.append(row(label, control, *overlaps(ref[0], *contrasts)))
    if not scores:
        return []
    lines = [
        "The independent reference is the 120B model. The main panel gives each student its own work budget. The independent catalog allows 24 tokens per turn. Kept and lost refer to the exact successes of that reference. A dash means pending.",
        "",
        "| Export | Solved /112 | Kept /95 | Lost | Games kept /24 | GPU MiB | Seconds | Tools kept /20 | Lost | Reading kept /15 | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
    ]
    if changes:
        lines += [
            "These comparisons count gains and losses on reference successes when switching to positive training. Intervals resample pairs within skill.",
            "",
            "| Width | Training teacher | Compared with | Gains | Losses | Net | 95% interval | Game gains | Game losses |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
            *changes,
            "",
        ]
    if shared:
        lines += [
            "An improvement repeats when positive training gains the very same 120B success over the named control under both teachers. Opposite counts gains with one teacher and losses with the other.",
            "",
            "| Width | Compared with | Gained twice | Lost twice | Opposite |",
            "|---|---|---:|---:|---:|",
            *shared,
            "",
        ]
    return lines


def replication():
    import work_repeat as r

    if not r.marker("teacher").exists():
        return []
    teacher = r.checked("teacher")
    ref = (teacher["pairs"], teacher["wins"], teacher["groups"])
    table, changes = [], []
    for n, width in t.WIDTHS.items():
        base = w.pg.base(n)
        arms = files(n)
        done = {}
        for k in (base, *arms["14B"], *arms["8B"]):
            if not r.marker(k).exists():
                continue
            record = r.checked(k)
            done[k] = (record["pairs"], record["wins"])
            table.append(
                row(
                    t.FILES[k],
                    len(record["pairs"]),
                    *retained(ref[0], record["pairs"]),
                    len(ref[1] & record["wins"]),
                    f"{record['buffers']:,.1f}",
                    f"{record['seconds']:.1f}",
                )
            )
        for name, (plain, positive, flat, reverse) in arms.items():
            for other in (base, plain, flat, reverse):
                if positive in done and other in done:
                    changes.append(
                        row(
                            width,
                            name,
                            t.FILES[other],
                            *t.teacher_counts(ref, done[other], done[positive]),
                        )
                    )
    if not table:
        return []
    lines = [
        "A separate set of 56 pairs and 12 games uses the same deployment rules. Each pair requires two correct answers. These questions were held out of writer training and have also been used to evaluate earlier interventions.",
        "",
        "| File | Solved /56 | Kept /48 | Lost | Games kept /12 | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
    if changes:
        lines += [
            "Changes on the second set count the 120B successes gained and lost by positive training against each available control.",
            "",
            "| Width | Teacher | Compared with | Gains | Losses | Net | 95% interval | Game gains | Game losses |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
            *changes,
            "",
        ]
    return lines


def development():
    rows = []
    for n, width in t.WIDTHS.items():
        if not y.marker(n).exists():
            continue
        y.checked(y.keys(n)[0])
        d.checked(d.keys(n)[0])
        for label, values in references(n).items():
            keys = [w.pg.base(n), *files(n)[label]]
            for i, panel in enumerate(("First", "Second")):
                group = [d.section(values[k], i) for k in keys]
                actual, reverse = group[2], group[4]
                wins, losses, _, low, high = d.sensitivity(reverse, actual)
                rows.append(
                    row(
                        width,
                        label,
                        panel,
                        *(f"{w.average(v)[1]:.5f}" for v in group),
                        f"{wins} / {losses}",
                        *w.compare(reverse, actual)[2:],
                        f"{low:+.4f} to {high:+.4f}",
                    )
                )
    if not rows:
        return []
    return [
        "### Does changing teachers reverse the result on the earlier panels?",
        "",
        "Each development panel has 16 pairs. The first five scores measure response error against the teacher used for training. Lower is better. Wins and losses compare actual against reversed training by pair. Positive gains favor actual training over reversed. We resample pairs for the 95% interval and omit one pair at a time for the final range. The 64 additional pairs above are the primary test.",
        "",
        "| Width | Teacher | Panel | Cut | Ordinary | Actual | Zero | Reversed | Wins / losses | Gain | 95% interval | Omit one |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():

    title = [
        "### Does the writer procedure transfer to another teacher?",
        "",
        "The [teacher swap](ACTIVATIONS.md#does-the-writer-procedure-transfer-to-another-teacher) changes supervision between 14B and 8B while holding training questions, student work and fit budget fixed. Both teachers belong to the same family. Both widths come from one 3B checkpoint.",
        "",
        "On 64 additional pairs we change the premise while keeping the student's work identical. Projection measures how much of the teacher's change the student reproduces along the same direction. Magnitude includes changes in other directions. A perfect match has projection and magnitude one and error zero. Ignoring the question has projection and magnitude zero and error one.",
        "",
    ]
    values, tests = [], []
    for n, label in t.WIDTHS.items():
        if not marker(n).exists():
            continue
        data = verify(read(marker(n)), config(n))
        for k, res in data.items():
            values.append(
                row(
                    t.FILES[k],
                    *(f"{x:.4f}" for name in TEACHERS for x in scores(res[name])),
                )
            )
        for name, group in files(n).items():
            for j, control in ((0, "Ordinary"), (2, "Flat"), (3, "Reversed")):
                tests.append(
                    row(
                        label,
                        name,
                        control,
                        *compare(data[group[j]][name], data[group[1]][name]),
                    )
                )
    if values:
        title += [
            "| Export | 14B projection | Magnitude | Error | 8B projection | Magnitude | Error |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *values,
            "",
            "Positive differences favor training on the response over the named control under its own teacher. Paired 95% intervals resample whole pairs by skill and difficulty.",
            "",
            "| Width | Teacher | Compared with | Projection gain | 95% interval | Error reduction | 95% interval |",
            "|---|---|---|---:|---:|---:|---:|",
            *tests,
            "",
        ]
    else:
        title += ["Scoring against both teachers is pending.", ""]
    return title + development() + deployment() + replication()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=t.WIDTHS)
    run(parser.parse_args().n)
