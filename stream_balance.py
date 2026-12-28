"""Increase the weight of changes within a pair without increasing deployed rank."""

import argparse
import math
from statistics import mean

import paired_stream as p
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

s, d, native = p.s, p.d, p.native
CAP = 8.0
SEED = 531436
BLOCK = 8


def marker(folded):
    return (native.STREAM_DONE if folded else p.DONE).with_name("balance.json")


def files(folded):
    return native.BALANCE if folded else p.f.BALANCE


def path(key):
    return native.path(key) if key in native.BALANCE else p.f.path(key)


def source(folded):
    return "stream-fold-both" if folded else "stream-cut-both"


def fresh(seed=SEED):
    import work_repeat

    held = {q for panel in p.panels() for pair in panel for q, _, _ in pair}
    held.update(q.prompt for q in (*s.live.fresh(), *work_repeat.panel()[0]))
    tasks = []
    for index, level in enumerate((4, 6)):
        pool = s.lessons.panel(
            seed + index, "eval", dict.fromkeys(s.lessons.KINDS, level)
        )
        for domain in s.lessons.KINDS:
            tasks.extend([q for q in pool if q.domain == domain][:16])
    if len(tasks) != 128 or len({q.prompt for q in tasks} - held) != 128:
        raise ValueError("Overlapping validation set")
    for a, b in zip(tasks[::2], tasks[1::2], strict=True):
        if a.domain != b.domain or a.uid[:-1] != b.uid[:-1] or a.answer == b.answer:
            raise ValueError("Broken evaluation pair")
    return tasks


def config(folded):
    return {
        **p.config(folded=folded),
        "arms": list(files(folded)),
        "unweighted": p.checked(folded=folded)["edits"][source(folded)],
        "cap": CAP,
        "fresh": digest(fresh()),
        "group": BLOCK,
        "balance": 1,
    }


def direct(tok, device, *, seed=SEED):
    import torch

    cases = fresh(seed)
    prompts = s.live.pr.tokenize(tok, [(s.lessons.DIRECT, q.prompt) for q in cases])[
        "direct"
    ]
    answers = [
        tok.encode(" " + q.answer, add_special_tokens=False) + [tok.eos_token_id]
        for q in cases
    ]
    rows, choices = [], []
    for i in range(0, len(answers), 2):
        a, b = answers[i : i + 2]
        split = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if split is None:
            raise ValueError("Indistinguishable answer")
        for j, (x, y) in enumerate(((a, b), (b, a))):
            rows.append(prompts[i + j] + x[:split])
            choices.append([x[split], y[split]])
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x, device=device) for x in rows],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    pos = ids.new_tensor([len(x) - 1 for x in prompts + rows])
    return (
        ids,
        (torch.arange(len(rows), device=device).repeat(2), pos),
        ids.new_tensor(choices),
    )


def emphasis(error):
    common, change = p.split_error(error.float())
    return float((common.norm() / change.norm().clamp_min(1e-9)).clamp(1, CAP))


def weighted(inputs, error, scale, arm):
    if arm not in ("weighted", "rotated") or not 1 <= scale <= CAP:
        raise ValueError("Unknown paired treatment")
    a, b = p.split_error(inputs.float())
    c, e = p.split_error(error.float())
    if len(a) != len(c) or len(c) % (2 * BLOCK):
        raise ValueError("Bad pairing")
    if arm == "rotated":
        e = e.reshape(-1, BLOCK, 2, e.shape[1]).roll(1, dims=1).reshape_as(e)
    return a + scale * b, c + scale * e


def balanced_solver(scales):
    def solve(i, x, y, arm):
        u, v = weighted(x, y, scales[i], arm)
        return p.solve(u, v, "both")

    return solve


def prompt_scores(states, scores, target, baseline):
    n = len(scores)

    def error(observed):
        return p.gap([x[:n] for x in observed], [y[:n] for y in target])

    ratios = error(states) / error(baseline)
    return [*ratios.tolist(), *p.metrics(scores)]


def measure(engine, payload, targets, base):
    states, scores, _ = p.run_layers(engine, payload)
    return prompt_scores(states, scores, targets, base)


def check_tokens(a, b):
    import torch

    for label, (ids, points, choices) in a.items():
        x, positions, q = b[label]
        if not all(
            torch.equal(u, v)
            for u, v in zip((ids, *points, choices), (x, *positions, q), strict=True)
        ):
            raise ValueError("Unmatched tokenization")


def run(folded):
    import torch

    cfg = config(folded)
    dest = marker(folded)
    torch.set_num_threads(2)
    with torch.no_grad(), s.card_focus.deployed(p.f.MODELS["intact"]) as (wide, g):
        samples = p.encode(wide)
        samples["direct"] = direct(wide.tok, "cuda")
        desired = p.run_layers(wide, samples["fit"])[0]
        target = p.probe(wide, samples)
        new, reference, _ = p.run_layers(wide, samples["direct"])
        print("Intact", p.metrics(reference), flush=True)
    del wide
    recipient = (
        native.b.narrow(native.b.config())
        if folded
        else s.card_focus.deployed(p.f.MODELS["cut"])
    )
    with torch.no_grad(), recipient as (engine, g):
        replay = p.encode(engine)
        replay["direct"] = direct(engine.tok, "cuda")
        check_tokens(samples, replay)
        base = p.probe(engine, samples)
        baseline, original, _ = p.run_layers(engine, samples["direct"])
        seed = p.run_layers(engine, samples["fit"])[0]
        scales = [
            emphasis(t.float() - b.float()) for t, b in zip(desired, seed, strict=True)
        ]
        data = {
            "scales": scales,
            "edits": {},
            "tests": {
                k: p.compare(v, target, base)
                for k, v in (("intact", target), ("cut", base))
            },
            "fresh": {
                "intact": prompt_scores(new, reference, new, baseline),
                "cut": prompt_scores(baseline, original, new, baseline),
            },
        }
        prior = p.checked(folded=folded)["tests"]
        if any(data["tests"][k] != prior[k] for k in ("intact", "cut")):
            raise ValueError("Different reference")
        unweighted = source(folded)
        old = native.path(unweighted) if folded else p.f.path(unweighted)
        params = native.b.load_adapter(
            g, old, cfg["unweighted"]["sha256"], cfg["width"]
        )
        with d.install(engine, params):
            if p.compare(p.probe(engine, samples), target, base) != prior[unweighted]:
                raise ValueError("Full fit does not replay")
            data["fresh"][unweighted] = measure(
                engine, samples["direct"], new, baseline
            )
        print("Scale", min(scales), mean(scales), max(scales), flush=True)
        for k in cfg["arms"]:
            arm = k.split("-")[-1]
            states, scores, params = p.run_layers(
                engine,
                samples["fit"],
                reference=desired,
                arm=arm,
                solver=balanced_solver(scales),
            )
            output = path(k)
            saved = d.export(g, output, params)
            with d.install(engine, saved):
                actual, logits, _ = p.run_layers(engine, samples["fit"])
                if not torch.equal(logits, scores) or not all(
                    torch.equal(x, y) for x, y in zip(states, actual, strict=True)
                ):
                    raise ValueError("Export changed response")
                data["tests"][k] = p.compare(p.probe(engine, samples), target, base)
                data["fresh"][k] = measure(engine, samples["direct"], new, baseline)
            if not torch.equal(p.run_layers(engine, samples["direct"])[1], original):
                raise ValueError("New probe rollback failed")
            for name, (_, z) in p.probe(engine, samples).items():
                if not torch.equal(z, base[name][1]):
                    raise ValueError("Original probe rollback failed")
            data["edits"][k] = {
                "sha256": checksum(output),
                "bytes": output.stat().st_size,
                "parameters": sum(a.numel() + b.numel() for a, b in params),
            }
            print(k, data["fresh"][k], data["tests"][k]["checked"], flush=True)
    if config(folded) != cfg:
        raise ValueError("Input files changed")
    validate(cfg, data, folded)
    write(dest, {"config": cfg, "data": data, "digest": digest(data)})
    checked(folded)


def validate(cfg, data, folded):
    p.validate(cfg, data)
    if (
        len(data["scales"]) != cfg["layers"]
        or not all(1 <= v <= CAP for v in data["scales"])
        or set(data["fresh"]) != {"intact", "cut", source(folded), *cfg["arms"]}
    ):
        raise ValueError("Incomplete calibration or probe")
    prior = cfg["unweighted"]
    for record in data["edits"].values():
        if (
            any(record[k] != prior[k] for k in ("bytes", "parameters"))
            or record["sha256"] == prior["sha256"]
        ):
            raise ValueError("Unmatched adapter budget or duplicate fit")
    for k, (a, b, m, n, h) in data["fresh"].items():
        if (
            not all(map(math.isfinite, (a, b, m)))
            or min(a, b) < 0
            or not 0 <= 2 * h <= n <= 128
            or n - h > 64
            or (k == "cut" and (a, b) != (1, 1))
            or (k == "intact" and (a, b) != (0, 0))
        ):
            raise ValueError("Invalid direct results")


def checked(folded):
    doc = read(marker(folded))
    if config(folded) != doc["config"] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Unverified fit")
    validate(doc["config"], doc["data"], folded)
    return doc["data"]


def report():
    import layer_reserve as z

    scalings, diagnostics, outcomes = [], [], []
    for folded, width in ((False, "2.69B"), (True, "1.71B")):
        if not marker(folded).is_file():
            continue
        data = checked(folded)
        original = p.checked(folded=folded)["tests"]
        ref = source(folded)
        scales = data["scales"]
        first = next(iter(files(folded)))
        scalings.append(
            row(
                width,
                f"{min(scales):.2f}",
                f"{mean(scales):.2f}",
                f"{max(scales):.2f}",
                scales.count(CAP),
                f"{data['edits'][first]['bytes']:,}",
            )
        )
        baseline = z.bridge.BASE if folded else z.t.BASE
        labels = {
            "intact": "Intact reference",
            "cut": "Unedited",
            ref: "Full fit",
            first: "Weighted",
            list(files(folded))[1]: "Rotated",
        }
        for k, label in labels.items():
            avg, diff, margin, correct, pairs = data["fresh"][k]
            prior = original[k] if k == ref else data["tests"][k]
            diagnostics.append(
                row(
                    width,
                    label,
                    f"{avg:.4f}",
                    f"{diff:.4f}",
                    f"{margin:+.3f}",
                    correct,
                    pairs,
                    prior["checked"][-1],
                    prior["immediate"][-1],
                )
            )
            key = {"intact": z.t.INTACT, "cut": baseline}.get(k, k)
            if z.marker(key).is_file():
                wins, games, _, elapsed, buffers = z.checked(key)
                teacher = z.checked("teacher")
                base = z.checked(baseline)[0]
                outcomes.append(
                    row(
                        width,
                        label,
                        len(wins),
                        len(wins & teacher[0]),
                        len(teacher[0] - wins),
                        len((teacher[0] - base) & wins),
                        len(base - wins),
                        len(games),
                        len(teacher[1] - games),
                        f"{buffers:,.2f}",
                        f"{elapsed:.1f}",
                    )
                )
    if not scalings:
        return []
    return [
        "### Does weighting changed premises help at the same rank?",
        "",
        "The [weighted regression](ACTIVATIONS.md#does-emphasizing-changed-premises-preserve-more-reasoning) multiplies the deviations of the input and target from their pair averages by a layer-specific factor. Rotated uses the same scales with the deviation targets reassigned within skill, difficulty and token position. Full fit is the original rank-eight correction. Each file was reloaded before scoring.",
        "",
        "| Recipient | Minimum scale | Mean | Maximum | At cap /26 | Adapter bytes |",
        "|---|---:|---:|---:|---:|---:|",
        *scalings,
        "",
        "Use the direct prompt on 64 fresh pairs. Mean and Change show how much relative error remains at the end of the prompt across all layers. A value of one matches the unedited student's error. Margin compares the first differing answer tokens. Correct and Pairs require a win over the whole vocabulary. The final two columns repeat the earlier probe on 32 other pairs with checked calculations or an immediate closure. Each token probe supplies any shared initial answer tokens.",
        "",
        "| Recipient | Fit | Mean | Change | Margin | Correct /128 | Pairs /64 | Checked /32 | Immediate /32 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *diagnostics,
        "",
        "The independent 768-token trials supply no answer prefixes or calculations. Teacher kept and missed divide the 120B teacher's successful pairs. Gained counts teacher successes added over the unedited deployment at the same width. Lost counts all previously solved pairs the current file missed. Games are evaluated separately. GPU buffers and batched time cover the whole run, excluding startup. Rows appear as trials finish.",
        "",
        "| Recipient | Fit | Pairs /112 | Teacher kept /95 | Missed | Gained | Lost | Games /24 | Teacher wins missed | GPU MiB | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *outcomes,
        "",
    ]


def job(folded):
    from campaign import Work

    return Work(
        "stream-balance-" + ("folded" if folded else "cut"),
        marker(folded),
        ("./torch-run", "stream_balance.py", "folded" if folded else "cut"),
        (native.STREAM_DONE, p.DONE) if folded else (p.DONE,),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("width", choices=("cut", "folded"))
    run(cli.parse_args().width == "folded")
