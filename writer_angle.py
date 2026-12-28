"""Fit the direction of the response to a premise separately from its amplitude."""

import argparse
import gc
import json
import random
from functools import partial

import writer_effect as e
import writer_error as err
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

w, t, d = e.w, e.t, e.d
SEED = 648733
TOKENS = "a1381b1e752f534961dc687a0e46a41f52feb48e50ae9f99db7a63f6d4c65512"
FRESH = "34576f1b74e18190acd1c5ffec4335f20246a4127ebbc72149d7491d5c650f8f"
LABELS = {"14B": ("angle", "against"), "8B": ("eightangle", "eightagainst")}


def keys(n, teacher):
    return [f"track-{n}-{k}" for k in LABELS[teacher]]


def marker(n, teacher):
    if teacher not in (*LABELS, "both"):
        raise ValueError("Unknown supervision")
    return t.marker(n).with_name(f"writer-angle-{n}-{teacher}.json")


def fresh():
    exclude = set(
        w.questions()
        + d.fresh()
        + e.fresh()
        + [q.prompt for q in w.p.s.live.questions()]
    )
    cases = [q.prompt for q in w.bal.fresh(SEED)]
    if len(set(cases) - exclude) != 2 * e.PAIRS or digest(cases) != FRESH:
        raise ValueError("Changed angle panel")
    return cases


def prompts(tok):
    live = w.p.s.live
    extra = live.pr.tokenize(tok, [(live.DIRECT, q) for q in fresh()])["deliberating"]
    if digest(extra) != TOKENS:
        raise ValueError("New tokenization")
    return d.prompts(tok)[w.FIT :] + extra


def config(n, teacher):
    source = e.config(n)
    return {
        **d.config(n),
        "angle_version": 1,
        "guide": list(w.MODELS[e.TEACHERS[teacher]]),
        "teacher": teacher,
        "angle_arms": keys(n, teacher),
        "references": source["receipts"],
    }


def direction(x, y, sign):
    if x.shape != y.shape or sign not in (1, -1):
        raise ValueError("Unmatched responses")
    return (
        ((x / x.norm().clamp_min(1e-12)) - (sign * y / y.norm().clamp_min(1e-12)))
        .square()
        .sum()
    )


def loss(logits, true, wrong, sign):
    import torch

    if true.shape != wrong.shape or logits.shape != (2 * len(true), *true.shape[1:]):
        raise ValueError("Unmatched logits")
    a, b = logits.log_softmax(-1).chunk(2)
    ordinary = torch.nn.functional.kl_div(a, true, reduction="none").sum(-1).mean()
    x = (a * 0.5).exp() - (b * 0.5).exp()
    y = true.sqrt() - wrong.sqrt()
    return ordinary + d.COEF * direction(x, y, sign)


def objective(engine, qs, work, target, start, *, other, sign):
    swap = [qs[i ^ 1] for i in range(len(qs))]
    batch = w.prepare(qs + swap, work + work, False, target.device)
    return loss(
        w.logits(engine, batch),
        target,
        other[start : start + len(qs)].to(target.device),
        sign,
    )


def verify(n, teacher, doc, cfg):
    data = w.verify(n, doc, cfg, files_expected=keys(n, teacher), hold=e.REPLAY)
    reference = read(e.y.marker(n))["data"]
    if (
        data["lengths"] != reference["lengths"]
        or data["held_work"] != reference["held_work"]
        or data["baseline"] != e.references(n)[teacher][w.pg.base(n)]
        or {x["sha256"] for x in data["edits"].values()}
        & set(e.config(n)["hashes"].values())
    ):
        raise ValueError("Different baseline or duplicate edit")
    return data


def checked(key):
    n, arm = t.role(key)
    teacher = next(name for name, ids in LABELS.items() if arm in ids)
    cfg = config(n, teacher)
    data = verify(n, teacher, read(marker(n, teacher)), cfg)
    return {**cfg, **data["edits"][key]}


def run(n, teacher):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(n, teacher)
    drops = t.checked(w.pg.base(n))["drop"]
    with torch.no_grad():
        qs, work = w.contexts(n, cfg, drops, encode=d.prompts)
        held = digest(work[w.FIT :])
        if held != read(e.y.marker(n))["data"]["held_work"]:
            raise ValueError("Replay changed")
        gc.collect()
        torch.cuda.empty_cache()
        targets = w.targets(
            qs, work, encode=d.prompts, control=False, guide=e.TEACHERS[teacher]
        )
    funcs = {
        k: partial(objective, other=targets["partner"][: w.FIT], sign=sign)
        for k, sign in zip(keys(n, teacher), (1, -1), strict=True)
    }
    with card_focus.deployed(t.b.SOURCE) as (engine, g):
        data = w.experiment(
            engine, g, n, cfg, qs, work, targets, drops, objectives=funcs
        )
    if w.checksum(t.path(w.pg.base(n))) != cfg["cut"]:
        raise ValueError("Parent changed")
    data.update(lengths=list(map(len, work)), held_work=held)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(n, teacher, json.loads(json.dumps(doc)), config(n, teacher))
    write(marker(n, teacher), doc)
    checked(keys(n, teacher)[0])


def setup(n):
    source = e.config(n)
    book = e.references(n)
    hashes = dict(source["hashes"])
    for label in LABELS:
        for k in keys(n, label):
            edit = checked(k)
            hashes[k] = edit["sha256"]
            book[label][k] = edit["saved"]
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicate student")
    return {
        **source,
        "fresh": digest(fresh()),
        "seed": SEED,
        "tokens": TOKENS,
        "hashes": hashes,
        "angle_protocol": 1,
    }, book


def evaluate(n):
    cfg, book = setup(n)
    data = e.evaluate_files(n, cfg, book, prompts)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    e.verify(json.loads(json.dumps(doc)), setup(n)[0])
    write(marker(n, "both"), doc)
    e.verify(read(marker(n, "both")), cfg)


def jobs(n):
    from campaign import Work

    for name in (*LABELS, "both"):
        requires = (
            tuple(marker(n, label) for label in LABELS)
            if name == "both"
            else (e.marker(n),)
        )
        yield Work(
            f"writer-angle-{n}-{name}",
            marker(n, name),
            ("./torch-run", "writer_angle.py", str(n), name),
            requires,
        )


def compare(a, b, draws=2000):
    if a[0] != b[0] or len(a[0]) != e.PAIRS:
        raise ValueError("Unmatched teachers")

    def delta(ids):
        def stats(x):
            sub = [[v[i] for i in ids] for v in x]
            return err.split(sub)[1], e.scores(sub)[2]

        ca, ea = stats(a)
        cb, eb = stats(b)
        return ca - cb, eb - ea

    rng = random.Random(SEED)
    ids = list(range(e.PAIRS))
    samples = [
        delta([i // 8 * 8 + rng.randrange(8) for i in ids]) for _ in range(draws)
    ]
    fields = []
    for j, point in enumerate(delta(ids)):
        scores = sorted(sample[j] for sample in samples)
        fields.extend(
            (
                f"{point:+.5f}",
                f"{scores[int(0.025 * draws) - 1]:+.5f} to {scores[int(0.975 * draws) - 1]:+.5f}",
            )
        )
    return fields


def autonomous():
    import writer_unaided as ua

    table = []
    for n in t.WIDTHS:
        for panel, bench in ua.PANELS.items():
            for teacher in LABELS:
                group = keys(n, teacher)
                if not any(bench.marker(k).exists() for k in group):
                    continue
                ref = ua.unpack(ua.checked("teacher", panel))
                for k in group:
                    if not bench.marker(k).exists():
                        continue
                    student = ua.unpack(
                        ua.summary(read(bench.marker(k)), bench.spec(k), panel)
                    )
                    for control in [w.pg.base(n), e.files(n)[teacher][1], group[1]]:
                        if control == k or not bench.marker(control).exists():
                            continue
                        origin = ua.unpack(
                            ua.summary(
                                read(bench.marker(control)), bench.spec(control), panel
                            )
                        )
                        for tag in ("All pairs", "Games"):
                            table.append(
                                row(
                                    panel.capitalize(),
                                    t.FILES[k],
                                    t.FILES[control],
                                    tag,
                                    *ua.compare(ref[tag], origin[tag], student[tag]),
                                )
                            )
    if not table:
        return []
    return [
        "### Do the direction fits improve autonomous reasoning?",
        "",
        "The two panels use separate questions and games. Teacher counts 120B successes. Kept and missed partition those successes. Gains and losses count individual teacher successes that change compared with the indicated control.",
        "",
        "| Panel | Student file | Control | Task | Teacher | Student | Kept | Missed | Gained | Lost |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


def report():
    scores = []
    tests = []
    for n, width in t.WIDTHS.items():
        if not marker(n, "both").exists():
            continue
        data = e.verify(read(marker(n, "both")), setup(n)[0])
        for teacher in LABELS:
            positive = keys(n, teacher)[0]
            for k in (*e.files(n)[teacher], *keys(n, teacher)):
                v = data[k][teacher]
                scores.append(
                    row(t.FILES[k], teacher, *(f"{x:.5f}" for x in err.split(v)))
                )
                if k != positive:
                    tests.append(
                        row(
                            width,
                            teacher,
                            t.FILES[k],
                            *compare(data[positive][teacher], v),
                        )
                    )
    if not scores:
        return []
    return [
        "### Can training on direction change the angle of the response?",
        "",
        "We [normalize the teacher and student changes](ACTIVATIONS.md#can-training-on-direction-change-the-angle-of-the-response) during training and then compare their responses on 64 separate premise pairs. The last two error components add to the squared error. Every file is reloaded and compared with both teachers on the two earlier development panels where a reference exists.",
        "",
        "| Export | Teacher | Projection | Cosine | Along | Perpendicular | Squared error |",
        "|---|---|---:|---:|---:|---:|---:|",
        *scores,
        "",
        "Positive contrasts favor training with the teacher direction over the indicated control. The 95% intervals use paired resampling within skill and difficulty.",
        "",
        "| Width | Teacher | Control | Cosine gain | 95% interval | Error reduction | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|",
        *tests,
        "",
    ] + autonomous()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=t.WIDTHS)
    parser.add_argument("teacher", choices=(*LABELS, "both"))
    args = parser.parse_args()
    if args.teacher == "both":
        evaluate(args.n)
    else:
        run(args.n, args.teacher)
