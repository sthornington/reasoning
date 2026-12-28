"""Distill next-token distributions at the compressed writer's own work positions."""

import argparse
import gc
import json
import math
import random
from contextlib import contextmanager

import packed_gain as pg
import paired_stream as p
import stream_balance as bal
import trajectory_cut as t
from binding_portable import checksum
from download import MODELS
from followups import row
from infer import Student
from inquiry import write
from skills_probe import digest
from width_study import read

CASES = "8b05bcc9831bbd6f5ef6fa7ff8121c1ba05998eca7e537ed490a2e9e819a4b55"
TOKENS = "ca494291744c057fd56bcb13bcdb65ed8044deb0d0e423b6ce658b50d4045467"
VOCAB = "542c4068e7538c93fa2f99836105344e8b9b73d9dfdc0ab883c5bb1014c7b11d"
FIT = 128
HOLD = 32
CAP = 96
POINTS = 8
SEED = 632014
LR = 0.006
BOUND = 0.08
PASSES = 2
BATCH = 8
ARMS = {"guide": "14B", "partner": "14B, other premise", "self": "3B"}


def keys(n):
    return [f"track-{n}-{k}" for k in ARMS]


def marker(n):
    return t.marker(n).with_name(f"writer-{n}.json")


def job(n):
    from campaign import Work

    return Work(
        f"writer-distill-{n}",
        marker(n),
        ("./torch-run", "writer_distill.py", str(n)),
        (t.marker(n),),
    )


def questions():
    import work_repeat as r

    train = [q for pair in p.panels()[0] for q, _, _ in pair]
    check = [q.prompt for i, q in enumerate(bal.fresh(SEED)) if i % 16 < 4]
    qs = train + check
    excluded = {q.prompt for q in (*r.panel()[0], *r.live.fresh(), *r.live.questions())}
    if (
        len(train) != FIT
        or len(check) != HOLD
        or len(set(qs) - excluded) != FIT + HOLD
        or digest(qs) != CASES
    ):
        raise ValueError("Repeated or changed question")
    return qs


def prompts(tok):
    if digest(sorted(tok.get_vocab().items())) != VOCAB or tok.pad_token_id != 11:
        raise ValueError("Different vocabulary")
    live = p.s.live
    ids = live.pr.tokenize(tok, [(live.DIRECT, q) for q in questions()])["deliberating"]
    if digest(ids) != TOKENS:
        raise ValueError("Different prompts")
    return ids


def config(n):
    src = t.checked(pg.base(n))
    return {
        **t.spec(n),
        "writer": 1,
        "cut": src["sha256"],
        "cases": digest(questions()),
        "inputs": TOKENS,
        "vocab": VOCAB,
        "seed": SEED,
        "work": CAP,
        "points": POINTS,
        "lr": LR,
        "bound": BOUND,
        "passes": PASSES,
        "batch": BATCH,
        "teachers": [list(MODELS[k]) for k in ("student", "dense")],
    }


def work_prefix(ids):
    end = next((i for i, v in enumerate(ids) if v in (2, 35)), len(ids))
    if len(ids) > CAP or (end == len(ids) and end < CAP):
        raise ValueError("Incomplete generation")
    return ids[:end]


def generate(engine, qs):
    import torch

    result = []
    for i in range(0, len(qs), 32):
        batch = qs[i : i + 32]
        width = max(map(len, batch))
        ids = torch.tensor([[11] * (width - len(x)) + x for x in batch], device="cuda")
        mask = torch.tensor(
            [[0] * (width - len(x)) + [1] * len(x) for x in batch], device="cuda"
        )
        seq = engine.model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=CAP,
            do_sample=False,
            pad_token_id=11,
        )
        if not torch.equal(seq[:, :width], ids):
            raise ValueError("Changed input")
        result.extend(work_prefix(z) for z in seq[:, width:].tolist())
        print("Writer contexts", len(result), flush=True)
    return result


def prepare(qs, work, swap, device):
    """Hold generated tokens fixed for the counterfactual donor."""
    import torch

    if len(qs) != len(work) or len(work) % 2 or not work:
        raise ValueError("Unpaired context")
    rows, indices = [], []
    for i, tail in enumerate(work):
        prompt = qs[i ^ int(swap)]
        if prompt[-1] != 34 or 2 in tail or 35 in tail or len(tail) > CAP:
            raise ValueError("Wrong work boundary")
        rows.append(torch.tensor(prompt + tail, device=device))
        indices.append(
            [len(prompt) - 1 + j * len(tail) // (POINTS - 1) for j in range(POINTS)]
        )
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=11)
    return ids, (
        torch.arange(len(work), device=device)[:, None],
        torch.tensor(indices, device=device),
    )


def logits(engine, batch):
    ids, where = batch
    hidden = t.core.backbone_of(engine)(
        input_ids=ids, use_cache=False
    ).last_hidden_state
    return engine.model.lm_head(hidden[where]).float()


def distributions(engine, qs, work, swap=False):
    import torch

    chunks = []
    for i in range(0, len(qs), BATCH):
        batch = prepare(qs[i : i + BATCH], work[i : i + BATCH], swap, "cuda")
        chunks.append(logits(engine, batch).softmax(-1).cpu())
    result = torch.cat(chunks)
    if result.shape != (len(qs), POINTS, 131072) or not torch.isfinite(result).all():
        raise ValueError("Invalid teacher distribution")
    return result


def targets(qs, work, *, encode=prompts, control=True, guide="dense"):
    import torch

    result = {}
    for role, key in ((guide, "guide"), ("student", "self")):
        if not control and role == "student":
            continue
        teacher = Student(role=role, direct=True)
        if encode(teacher.tok) != qs:
            raise ValueError("Unmatched teacher inputs")
        result[key] = distributions(teacher, qs, work)
        if key == "guide":
            result["partner"] = distributions(teacher, qs, work, True)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        print("Scored work", role, flush=True)
    return result


@contextmanager
def intervention(engine, delta):
    """Train one multiplier on each down-projection output channel."""
    layers = t.core.layers_of(engine)
    if len(layers) != len(delta):
        raise ValueError("Wrong depth")
    handles = []

    def apply(i):
        def scale(module, args, out):
            return (out.float() * (1 + delta[i])).to(out.dtype)

        return scale

    try:
        for i, l in enumerate(layers):
            handles.append(l.mlp.down_proj.register_forward_hook(apply(i)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def train(engine, qs, work, probs, device="cuda", *, objective=None):
    import torch

    if (
        len(qs) != len(work)
        or len(qs) != len(probs)
        or len(qs) % BATCH
        or any(x.requires_grad for x in engine.model.parameters())
    ):
        raise ValueError("Different training budget or unfrozen base")
    layers = t.core.layers_of(engine)
    delta = torch.zeros(
        len(layers),
        layers[0].mlp.down_proj.out_features,
        device=device,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([delta], lr=LR)
    rng = random.Random(SEED)
    losses = []
    with intervention(engine, delta):
        for _ in range(PASSES):
            order = list(range(0, len(qs), BATCH))
            rng.shuffle(order)
            for i in order:
                optimizer.zero_grad(set_to_none=True)
                a, b = qs[i : i + BATCH], work[i : i + BATCH]
                target = probs[i : i + BATCH].to(device)
                if objective is None:
                    logp = logits(engine, prepare(a, b, False, device)).log_softmax(-1)
                    loss = torch.nn.functional.kl_div(logp, target, reduction="sum") / (
                        POINTS * BATCH
                    )
                else:
                    loss = objective(engine, a, b, target, i)
                loss.backward()
                if not torch.isfinite(loss) or not torch.isfinite(delta.grad).all():
                    raise ValueError("Invalid distillation gradient")
                optimizer.step()
                with torch.no_grad():
                    delta.clamp_(-BOUND, BOUND)
                losses.append(loss.item())
    return delta.detach().cpu(), losses


def distances(true, wrong, pred, swapped):
    """Compare distribution changes under a question swap with the work fixed."""
    import torch

    if (
        not true.shape == wrong.shape == pred.shape == swapped.shape
        or true.ndim != 3
        or len(true) % 2
    ):
        raise ValueError("Unpaired probabilities")
    change = true.sqrt() - wrong.sqrt()
    observed = pred.sqrt() - swapped.sqrt()
    error = (change - observed).square().flatten(1).sum(1)
    total = change.square().flatten(1).sum(1)
    kl = (
        torch.nn.functional.kl_div(pred.clamp_min(1e-38).log(), true, reduction="none")
        .sum(-1)
        .mean(1)
    )
    return [v.reshape(-1, 2).mean(1).tolist() for v in (kl, error, total)]


def evaluate(engine, qs, work, targets):
    pred = distributions(engine, qs[FIT:], work[FIT:])
    swapped = distributions(engine, qs[FIT:], work[FIT:], True)
    return distances(targets["guide"][FIT:], targets["partner"][FIT:], pred, swapped)


@contextmanager
def decoded(engine, g, path, drops, original, *, edited_down=None):
    """Read packed FFNs, checking unchanged projections against the original cut."""
    import torch

    import bit_tensors

    if edited_down is not None and (not original or edited_down not in range(t.b.f.N)):
        raise ValueError("Single-output replay requires the intact parent")
    book = {v.name: v for v in g.GGUFReader(str(path)).tensors}
    with t.rollback(engine) as base:
        for i, layer in enumerate(t.core.layers_of(engine)):
            weights = [bit_tensors.decode(book[k], "cuda") for k in t.b.f.o.names(i)]
            expected = t.gather(base[i], drops[i], t.b.BLOCK) if original else base[i]
            if any(
                not torch.equal(weights[j], expected[j])
                for j in range(3 if original and i != edited_down else 2)
            ):
                raise ValueError("Different stored cut")
            t.core.assign(layer, weights)
        yield


def contexts(n, cfg, drops, *, encode=prompts):
    import card_focus

    with card_focus.deployed(t.b.SOURCE) as (engine, g):
        qs = encode(engine.tok)
        src = t.path(pg.base(n))
        if checksum(src) != cfg["cut"]:
            raise ValueError("Different source")
        with decoded(engine, g, src, drops, True):
            work = generate(engine, qs)
    return qs, work


def experiment(engine, g, n, cfg, qs, work, targets, drops, *, objectives=None):
    import torch

    src = t.path(pg.base(n))
    results = {}
    with decoded(engine, g, src, drops, True):
        with torch.no_grad():
            before = evaluate(engine, qs, work, targets)
        jobs = (
            [(k, arm, None) for k, arm in zip(keys(n), ARMS, strict=True)]
            if objectives is None
            else [(k, "guide", f) for k, f in objectives.items()]
        )
        for key, arm, objective in jobs:
            delta, losses = train(
                engine, qs[:FIT], work[:FIT], targets[arm][:FIT], objective=objective
            )
            gains = [(1 + v[:, None]).expand(-1, n) for v in delta]
            with torch.no_grad():
                with intervention(engine, delta.to("cuda")):
                    live = evaluate(engine, qs, work, targets)
                sha, counts = pg.export(g, src, key, gains, cfg)
                with decoded(engine, g, t.path(key), drops, False):
                    saved = evaluate(engine, qs, work, targets)
                if (
                    checksum(t.path(key)) != sha
                    or evaluate(engine, qs, work, targets) != before
                ):
                    raise ValueError("Reload or rollback failed")
            results[key] = {
                "sha256": sha,
                "counts": counts,
                "losses": losses,
                "live": live,
                "saved": saved,
                "magnitude": float(delta.abs().mean()),
            }
            print(key, "held-out divergence", sum(saved[0]) / len(saved[0]), flush=True)
    return {"baseline": before, "edits": results}


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(n)
    drops = t.checked(pg.base(n))["drop"]
    with torch.no_grad():
        qs, work = contexts(n, cfg, drops)
        gc.collect()
        torch.cuda.empty_cache()
        targets_by_arm = targets(qs, work)
    with card_focus.deployed(t.b.SOURCE) as (engine, g):
        data = experiment(engine, g, n, cfg, qs, work, targets_by_arm, drops)
    data["lengths"] = [len(x) for x in work]
    del work, targets_by_arm
    if checksum(t.path(pg.base(n))) != cfg["cut"]:
        raise ValueError("Changed parent")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(n, json.loads(json.dumps(doc)), config(n))
    write(marker(n), doc)
    checked(keys(n)[0])


def verify(n, doc, cfg, *, files_expected=None, hold=HOLD):
    data = doc["data"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(data["edits"])
        != set(keys(n) if files_expected is None else files_expected)
        or len(data["lengths"]) != FIT + hold
        or any(type(v) is not int or not 0 <= v <= CAP for v in data["lengths"])
    ):
        raise ValueError("Different writer experiment")
    files = {cfg["cut"]}
    trials = [data["baseline"]]
    for k, v in data["edits"].items():
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or v["sha256"] in files
            or len(v["counts"]) != t.b.f.N
            or not all(0 < j <= n * t.b.f.HIDDEN for j in v["counts"])
            or not 0 < v["magnitude"] <= BOUND + 1e-6
            or len(v["losses"]) != PASSES * FIT // BATCH
            or not all(0 <= j < math.inf for j in v["losses"])
        ):
            raise ValueError("Invalid fitted file")
        files.add(v["sha256"])
        trials.extend((v["live"], v["saved"]))
    for result in trials:
        if (
            len(result) != 3
            or result[2] != data["baseline"][2]
            or min(result[2]) <= 0
            or any(
                len(v) != hold // 2 or not all(0 <= x < math.inf for x in v)
                for v in result
            )
        ):
            raise ValueError("Invalid held-out result")
    return data


def checked(k):
    n, arm = t.role(k)
    if arm not in ARMS:
        raise ValueError("Wrong intervention")
    cfg = config(n)
    return {**cfg, **verify(n, read(marker(n)), cfg)["edits"][k]}


def average(result):
    return sum(result[0]) / len(result[0]), math.sqrt(sum(result[1]) / sum(result[2]))


def compare(left, right):
    """Resample both members of each pair together, by skill and difficulty."""
    if left[2] != right[2] or len(left[2]) != HOLD // 2:
        raise ValueError("Different questions")
    rng = random.Random(SEED)
    diffs = []
    for _ in range(2000):
        indices = [j // 2 * 2 + rng.randrange(2) for j in range(HOLD // 2)]
        a, b = (
            average([[z[i] for i in indices] for z in values])
            for values in (left, right)
        )
        diffs.append([u - v for u, v in zip(a, b, strict=True)])
    output = []
    for j, (a, b) in enumerate(zip(average(left), average(right), strict=True)):
        boot = sorted(x[j] for x in diffs)
        output.extend([f"{a - b:+.4f}", f"{boot[49]:+.4f} to {boot[1949]:+.4f}"])
    return output


def report():
    import gate_trial as gate
    import layer_reserve as z
    import work_repeat as r

    metrics, tests, costs, gains, tools = [], [], [], [], []
    for n in t.WIDTHS:
        if not marker(n).exists():
            continue
        doc = read(marker(n))
        data = verify(n, doc, config(n))
        ref = pg.base(n)
        lead = data["edits"][keys(n)[0]]["saved"]
        for k in (ref, *keys(n)):
            label = t.FILES[k]
            edit = data["edits"].get(k)
            trial = edit["saved"] if edit else data["baseline"]
            kl, err = average(trial)
            metrics.append(
                row(
                    label,
                    f"{doc['config']['bytes']:,}",
                    f"{sum(edit['counts']):,}" if edit else 0,
                    f"{100 * edit['magnitude']:.3f}%" if edit else "–",
                    *(
                        [f"{v:.4f}" for v in average(edit["live"])]
                        if edit
                        else ["–", "–"]
                    ),
                    f"{kl:.4f}",
                    f"{err:.4f}",
                )
            )
            if k != keys(n)[0]:
                tests.append(row(label, *compare(trial, lead)))
            a = z.checked(k) if z.marker(k).exists() else None
            tool = (
                gate.checked(k, "direct")[0]
                if gate.marker(k, "direct").exists()
                else None
            )
            if a or tool:
                costs.append(
                    row(
                        label,
                        *(
                            [
                                len(a[0]),
                                len(a[0] & z.checked("teacher")[0]),
                                len(a[1]),
                                f"{a[4]:,.1f}",
                                f"{a[3]:.1f}",
                            ]
                            if a
                            else ["–"] * 5
                        ),
                        *(
                            [len(tool["minimal"]), len(tool["reading"])]
                            if tool
                            else ["–", "–"]
                        ),
                    )
                )
            for mode, budget in gate.t.MODE.items():
                if not all(gate.marker(key, mode).exists() for key in ("teacher", k)):
                    continue
                teacher, student = (
                    gate.checked(key, mode)[0] for key in ("teacher", k)
                )
                tools.append(
                    row(
                        label,
                        budget,
                        len(student["first"]),
                        *(
                            value
                            for metric in ("minimal", "reading")
                            for value in (
                                len(student[metric]),
                                len(teacher[metric] & student[metric]),
                                len(teacher[metric] - student[metric]),
                            )
                        ),
                    )
                )
        guide, partner, small = keys(n)
        for title, done, get in (
            ("Main", z.marker, z.checked),
            ("Repeat", r.marker, r.checked),
        ):
            records = {}
            for key in ("teacher", ref, guide, partner, small):
                if done(key).exists():
                    v = get(key)
                    records[key] = (
                        v[:3]
                        if title == "Main"
                        else [v[x] for x in ("pairs", "wins", "groups")]
                    )
            for target, control in (
                (guide, ref),
                (guide, partner),
                (guide, small),
                (partner, ref),
                (small, ref),
            ):
                if {"teacher", target, control} <= records.keys():
                    changes = t.teacher_counts(
                        records["teacher"], records[control], records[target]
                    )
                    gains.append(
                        row(title, t.FILES[target], t.FILES[control], *changes)
                    )
    lines = [
        "### Can a larger teacher repair the compressed writer?",
        "",
        "The [writer experiment](ACTIVATIONS.md#can-a-larger-teacher-repair-the-compressed-writer) asks the 14B model what should come next during work generated by the compressed file. The other-premise control gives it the paired question and the same partial work. The third fit uses the native 3B teacher. All three change only existing down-projection scales. The 120B teacher supplies the independent behavioral reference.",
        "",
    ]
    if not metrics:
        return lines + ["The first export and its checks are pending.", ""]
    lines += [
        "On 16 new pairs we measure mean next-token divergence from 14B in nats and error in the response to a changed premise. Lower is better. Live applies a gain to each output row in memory. Reload uses decoded weights from the standalone file. Mean edit gives the average absolute change in the fitted multiplier. These tests replay the original cut's work.",
        "",
        "| File | Bytes | Scales changed | Mean edit | Live KL | Live error | Reload KL | Reload error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *metrics,
        "",
        "Positive reductions favor the aligned 14B fit over each reference. Intervals use 2,000 paired draws within skill and difficulty with only two pairs per stratum.",
        "",
        "| Reference | KL reduction | Descriptive 95% interval | Response error reduction | Descriptive 95% interval |",
        "|---|---:|---:|---:|---:|",
        *tests,
        "",
    ]
    if costs:
        lines += [
            "Autonomous answers require both members of a pair. Main-panel GPU buffers and batched seconds cover reasoning and games. Independent tool use and the reading control allow 24 tokens per turn. A dash indicates a pending result.",
            "",
            "| File | Pairs /112 | Teacher kept /95 | Games /24 | GPU MiB | Seconds | Tools /120 | Read /24 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    if tools:
        lines += [
            "The tool panel requires minimal complete actions. First measures a correct initial action. Kept and lost refer to successes by the 120B model with the same budget per turn. Reading supplies the evidence directly.",
            "",
            "| File | Budget | First /120 | Tools /120 | Kept | Lost | Read /24 | Kept | Lost |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *tools,
            "",
        ]
    if gains:
        lines += [
            "Teacher successes gained or lost against the indicated reference. The interval resamples teacher successes within skill.",
            "",
            "| Panel | File | Reference | Gained | Lost | Net | 95% interval | Games gained | Lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
            *gains,
            "",
        ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=t.WIDTHS)
    run(parser.parse_args().n)
