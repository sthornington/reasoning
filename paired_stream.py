"""Rebuild paired residual changes after a physical FFN cut with a fixed-size LoRA."""

import argparse
import math
from collections import Counter

import card_order_fit as f
import residual_lora as residual
import state_native as native
from binding_portable import checksum
from core_fit import backbone_of, layers_of
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

s, d = f.s, f.s.d
FILES = f.STREAM
DONE = f.ROOT / "stream" / "complete.json"
SEED = 529401
GAIN = 0.5
RIDGE = 0.1


def panels():
    train = []
    for offset, level in enumerate((3, 5)):
        pool = s.lessons.cases(SEED + offset, level)
        train.extend(pool[32 * j + i] for j in range(4) for i in range(8))
    test = s.lessons.probe(False) + s.lessons.probe(True)
    prompts = [q for pair in train + test for q, _, _ in pair]
    if (len(train), len(test), len(set(prompts))) != (64, 32, 192):
        raise ValueError("Unpaired or repeated prompts")
    return train, test


def config(*, folded=False):
    dep = f.l.config()
    base = native.b.fold.checked(native.b.BASE)["sha256"] if folded else dep["donor"]
    return {
        "version": 1,
        "intact": dep["model"],
        "base": base,
        "cases": digest((panels(), s.lessons.DIRECT, s.END[:1])),
        "seed": SEED,
        "rank": d.RANK,
        "alpha": d.ALPHA,
        "gain": GAIN,
        "ridge": RIDGE,
        "arms": list(native.STREAM if folded else FILES),
        "layers": f.l.cut.f.N,
        "width": native.b.fold.WIDTH if folded else f.l.cut.WIDTH,
    }


def batch(items, pad, device, *, immediate=False):
    """Pair the same positions, always stopping before the first differing answer token."""
    import torch

    if not items or len(items) % 2:
        raise ValueError("Missing counterpart")
    rows, choices, starts = [], [], []
    for a, b in zip(items[::2], items[1::2], strict=True):
        left, right = a[2], b[2]
        split = next((j for j, (x, y) in enumerate(zip(left, right)) if x != y), None)
        if split is None or a[0] == b[0] or a[1] == b[1]:
            raise ValueError("Invalid pair")
        for first, other in ((a, b), (b, a)):
            p, work, answer = first
            starts.append(len(p) - 1)
            rows.append(p + ([] if immediate else work) + s.END[:1] + answer[:split])
            choices.append([answer[split], other[2][split]])
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v, device=device) for v in rows],
        batch_first=True,
        padding_value=pad,
    )
    idx = torch.arange(len(rows), device=device)
    ends = ids.new_tensor([len(v) - 1 for v in rows])
    points = (idx.repeat(2), torch.cat([ids.new_tensor(starts), ends]))
    return ids, points, ids.new_tensor(choices)


def encode(engine, device="cuda"):
    fit, test = (
        s.lessons.encode(engine.tok, [v for pair in group for v in pair])
        for group in panels()
    )
    pad = engine.tok.pad_token_id
    return {
        "fit": batch(fit, pad, device),
        "checked": batch(test, pad, device),
        "immediate": batch(test, pad, device, immediate=True),
    }


def split_error(error):
    if error.ndim != 2 or len(error) % 2 or len(error) == 0:
        raise ValueError("Unpaired layer errors")
    paired = error.reshape(-1, 2, error.shape[-1])
    means = paired.mean(1, keepdim=True).expand_as(paired).reshape_as(error)
    return means, error - means


def solve(inputs, error, arm):
    import torch

    common, change = split_error(error.float())
    target = {"common": common, "change": change, "both": error.float()}[arm]
    if inputs.ndim != 2 or len(inputs) != len(error):
        raise ValueError("Layer input count mismatch")
    # After normalizing each feature's energy, the mean Gram diagonal
    # is roughly the ratio of input width to the number of sampled states.
    ridge = RIDGE * inputs.shape[1] / len(inputs)
    a, b = residual.factors(inputs.float(), target, d.RANK, ridge)
    factors = (a.half(), (b * (GAIN * d.RANK / d.ALPHA)).half())
    if not all(torch.isfinite(v).all() for v in factors):
        raise ValueError("Nonfinite fit")
    return factors


def run_layers(engine, payload, *, reference=None, arm=None, solver=None):
    """Fit the current correction after applying all earlier corrections."""
    import torch

    ids, points, alternatives = payload
    n = len(ids)
    layers = layers_of(engine)
    if (arm is None) != (reference is None) or (
        reference is not None and len(reference) != len(layers)
    ):
        raise ValueError("Unmatched reference")
    states, factors, handles = [], [], []
    current = {}

    def pre(module, args):
        if current:
            raise ValueError("Unexpected residual order")
        current["skip"] = args[0][points]

    def change(module, args, out):
        i = len(factors)
        before = current.pop("skip") + out[points]
        delta = reference[i].float() - before.float()
        inputs = args[0][points]
        a, b = (
            solve(inputs, delta, arm)
            if solver is None
            else solver(i, inputs, delta, arm)
        )
        factors.append((a, b))
        return out + d.adapter(args[0], a, b)

    def save(module, args, out):
        states.append(out[points])

    try:
        for layer in layers:
            if arm is not None:
                handles.append(
                    layer.post_attention_layernorm.register_forward_pre_hook(pre)
                )
                handles.append(layer.mlp.down_proj.register_forward_hook(change))
            handles.append(layer.register_forward_hook(save))
        hidden = backbone_of(engine)(input_ids=ids, use_cache=False).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    if len(states) != len(layers) or current:
        raise ValueError("Incomplete trajectory")
    last = hidden[points][n:]
    logits = engine.model.lm_head(last).float()
    margins = logits.gather(1, alternatives)
    scores = torch.stack(
        [
            margins[:, 0] - margins[:, 1],
            (logits.argmax(1) == alternatives[:, 0]).float(),
        ],
        dim=1,
    )
    return states, scores, factors


def gap(a, b):
    import torch

    # Joint energy over layers and paired rows, accumulated in FP32.
    total = []
    for x, y in zip(a, b, strict=True):
        means, changes = split_error(y.float() - x.float())
        total.append(torch.stack([t.square().sum() for t in (means, changes)]))
    return torch.stack(total).sum(0).sqrt()


def metrics(scores):
    margins, ok = scores.T
    return [
        float(margins.mean()),
        int(ok.sum()),
        int(ok.view(-1, 2).bool().all(1).sum()),
    ]


def probe(engine, data):
    return {k: run_layers(engine, data[k])[:2] for k in ("checked", "immediate")}


def compare(current, target, base):
    values = {}
    for k, (states, scores) in current.items():
        full = target[k][0]
        n = len(scores)

        # The two tests share prompt states. Evaluate layer errors there,
        # separately from logit accuracy at the answer boundary.
        def prompt_error(v, n=n, full=full):
            return gap([x[:n] for x in v], [y[:n] for y in full])

        baseline = prompt_error(base[k][0])
        if not all(v > 0 for v in baseline):
            raise ValueError("Missing gap")
        ratio = prompt_error(states) / baseline
        values[k] = [*ratio.tolist(), *metrics(scores)]
    return values


def run(*, folded=False):
    import torch

    cfg = config(folded=folded)
    dest = native.STREAM_DONE if folded else DONE
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with torch.no_grad(), s.card_focus.deployed(f.MODELS["intact"]) as (wide, g):
        batches = encode(wide)
        target = probe(wide, batches)
        desired = run_layers(wide, batches["fit"])[0]
        print("Reference captured", len(desired), desired[0].shape, flush=True)
    del wide
    recipient = (
        native.b.narrow(native.b.config())
        if folded
        else s.card_focus.deployed(f.MODELS["cut"])
    )
    with torch.no_grad(), recipient as (engine, g):
        check = encode(engine)
        for label, (ids, points, choices) in check.items():
            x, p, q = batches[label]
            if not all(
                torch.equal(a, b)
                for a, b in zip((x, *p, q), (ids, *points, choices), strict=True)
            ):
                raise ValueError("Tokenizer mismatch")
        base = probe(engine, batches)
        data = {
            "edits": {},
            "tests": {
                k: compare(v, target, base)
                for k, v in (("intact", target), ("cut", base))
            },
        }
        for key in cfg["arms"]:
            mode = key.split("-")[-1]
            path = native.path(key) if folded else f.path(key)
            states, scores, factors = run_layers(
                engine, batches["fit"], reference=desired, arm=mode
            )
            saved = d.export(g, path, factors)
            with d.install(engine, saved):
                repeat, replay, _ = run_layers(engine, batches["fit"])
                if not torch.equal(scores, replay) or not all(
                    torch.equal(x, y) for x, y in zip(states, repeat, strict=True)
                ):
                    raise ValueError("Fit replay failed")
                data["tests"][key] = compare(probe(engine, batches), target, base)
            for name, (_, z) in probe(engine, batches).items():
                if not torch.equal(z, base[name][1]):
                    raise ValueError("Rollback failure")
            data["edits"][key] = {
                "sha256": checksum(path),
                "bytes": path.stat().st_size,
                "parameters": sum(a.numel() + b.numel() for a, b in factors),
            }
            print(key, data["tests"][key], flush=True)
    if cfg != config(folded=folded):
        raise ValueError("Changed base")
    validate(cfg, data)
    write(dest, {"config": cfg, "data": data, "digest": digest(data)})
    checked(folded=folded)


def validate(cfg, data):
    edits = data["edits"]
    arms = cfg["arms"]
    if set(edits) != set(arms) or len({v["sha256"] for v in edits.values()}) != len(
        arms
    ):
        raise ValueError("Incomplete adapter set")
    if len({v["bytes"] for v in edits.values()}) != 1:
        raise ValueError("Different budgets")
    for k, v in edits.items():
        path = native.path(k) if k in native.DEPLOYED else f.path(k)
        if (
            checksum(path) != v["sha256"]
            or path.stat().st_size != v["bytes"]
            or v["parameters"]
            != cfg["rank"] * cfg["layers"] * (cfg["width"] + d.HIDDEN)
        ):
            raise ValueError("Changed file")
    if set(data["tests"]) != {"cut", "intact", *arms}:
        raise ValueError("Incomplete endpoints")
    for k, tests in data["tests"].items():
        if set(tests) != {"checked", "immediate"}:
            raise ValueError("Incomplete controls")
        for a, b, m, n, p in tests.values():
            if (
                not all(map(math.isfinite, (a, b, m)))
                or min(a, b) < 0
                or not 0 <= 2 * p <= n <= 64
                or n - p > 32
                or k == "cut"
                and (a, b) != (1, 1)
                or k == "intact"
                and (a, b) != (0, 0)
            ):
                raise ValueError("Invalid measurement")


def checked(*, folded=False):
    doc = read(native.STREAM_DONE if folded else DONE)
    if doc["config"] != config(folded=folded) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed paired correction")
    validate(doc["config"], doc["data"])
    return doc["data"]


def recoveries(intact, cut, teacher, candidate):
    return [
        len(candidate),
        len((intact - cut) & candidate),
        len((teacher - intact - cut) & candidate),
        len(cut - candidate),
        len(teacher - candidate),
    ]


def shared_recovery(teacher, intact, first_base, second_base, first, second):
    """Partition teacher wins missed by both baselines, using exact pair identity."""
    missed = teacher - first_base - second_base
    repeated = missed & first & second
    return [
        len(missed),
        len(repeated & intact),
        len(repeated - intact),
        len((missed & first) - second),
        len((missed & second) - first),
        len(missed - first - second),
    ]


def contrast_distribution(groups, deltas):
    """Count all bootstrap outcomes for one integer contrast per matched pair."""
    seen = set()
    counts = Counter({0: 1})
    for raw in groups.values():
        group = set(raw)
        if not group or len(group) != len(raw) or group & seen:
            raise ValueError("Empty or repeated pairs")
        seen.update(group)
        if any(type(deltas.get(key, 0)) is not int for key in group):
            raise ValueError("Noninteger pair contrast")
        step = Counter(deltas.get(key, 0) for key in group)
        for _ in group:
            nxt = Counter()
            for total, count in counts.items():
                for change, frequency in step.items():
                    nxt[total + change] += count * frequency
            counts = nxt
    if not seen or set(deltas) - seen:
        raise ValueError("Unknown pair")
    return counts


def gain_distribution(groups, before, after):
    return contrast_distribution(
        groups, {k: int(k in after) - int(k in before) for k in before | after}
    )


def gain_interval(groups, before, after):
    return interval(gain_distribution(groups, before, after))


def interval(counts):
    n = sum(counts.values())

    def quantile(numerator):
        cumulative = 0
        for total, count in sorted(counts.items()):
            cumulative += count
            if cumulative * 40 >= n * numerator:
                return total
        raise ValueError("Incomplete distribution")

    return quantile(1), quantile(39)


def comparisons(stats, labels, groups, baseline, prior):
    rows = []
    for k, label in labels.items():
        if k not in stats:
            continue
        for control in (baseline, prior):
            if (
                control not in stats
                or k == control
                or (control == prior and k not in (*native.BALANCE, *f.BALANCE))
            ):
                continue
            before = stats[control]
            after = stats[k]
            lo, hi = gain_interval(groups, before, after)
            rows.append(
                row(
                    label,
                    "Full fit" if control == prior else "Unedited",
                    len(after - before),
                    len(before - after),
                    f"{len(after) - len(before):+d}",
                    f"{lo:+d} to {hi:+d}",
                )
            )
    return rows


def report():
    import layer_reserve as z

    if not DONE.is_file():
        return []
    data = checked()
    titles = {"intact": "Intact", "cut": "Cut", **FILES}
    folded = native.STREAM_DONE.is_file()
    if folded:
        other = checked(folded=True)
        if data["tests"]["intact"] != other["tests"]["intact"]:
            raise ValueError("The reference probe changed across widths")
        titles.update({"folded": "1.71B unadapted", **native.STREAM})
        data["tests"]["folded"] = other["tests"]["cut"]
        for k in native.STREAM:
            data["tests"][k] = other["tests"][k]
        data["edits"].update(other["edits"])
    rows = []
    for k, title in titles.items():
        tests = data["tests"][k]
        for key, kind in (("immediate", "Immediate"), ("checked", "Checked")):
            a, b, m, n, p = tests[key]
            rows.append(row(title, kind, f"{a:.4f}", f"{b:.4f}", f"{m:+.3f}", n, p))
    lines = [
        "### Can a narrow model recover changes in the residual stream?",
        "",
        "The [paired fit](ACTIVATIONS.md#can-we-repair-the-response-to-a-changed-premise-after-cutting-the-model) uses 64 training pairs and the intact model as an intermediate reference. Each fit uses rank eight. At every layer we regress the error in the pair average, the signed deviation from that average or the full error. Earlier corrections remain active while fitting the next layer. Each student uses its own unadapted file as the denominator. Cut denotes 2.69B.",
        "",
        "On 32 different pairs, Mean and Change give the error relative to the original cut at the end of the prompt. Lower is better. The errors pool squared differences across all layers and use the square root. Both rows use the same prompt, with differences possible from batching. Immediate closes work at once. Checked supplies a verified calculation. Both supply the common answer prefix. Margin favors the correct token over its counterpart at the first difference. Correct requires it to beat the vocabulary. A pair needs both correct.",
        "",
        "| File | Input | Mean | Change | Margin | Correct /64 | Pairs /32 |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    files = {"intact": f.l.MODEL, "cut": f.model(next(iter(FILES)))}
    sizes = {k: read(p.with_suffix(".json")) for k, p in files.items()}
    if folded:
        sizes["folded"] = native.b.fold.spec()
    costs = []
    for k, title in titles.items():
        base = sizes[k if k in sizes else "folded" if k in native.STREAM else "cut"]
        edit = data["edits"].get(k, {"parameters": 0, "bytes": 0})
        role = {"cut": z.t.BASE, "intact": z.t.INTACT, "folded": z.bridge.BASE}.get(
            k, k
        )
        runtime = ["–", "–"]
        if z.marker(role).is_file():
            _, _, _, seconds, mib = z.checked(role)
            runtime = [f"{mib:,.2f}", f"{seconds:.1f}"]
        costs.append(
            row(
                title,
                f"{base['parameters'] + edit['parameters']:,}",
                f"{edit['bytes']:,}",
                f"{base['bytes'] + edit['bytes']:,}",
                *runtime,
            )
        )
    lines.extend(
        [
            "Storage includes both adapter factors and the deployed base. The intact model includes padded channels in this count. The runtime columns use the independent 112-pair and 24-game trial. GPU buffers cover model, adapter, cache and compute. Batched seconds exclude startup. A dash means the trial has yet to finish.",
            "",
            "| File | Stored parameters | Adapter bytes | Total bytes | GPU MiB | Batched seconds |",
            "|---|---:|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    )
    teacher, intact, cut = [z.checked(k) for k in ("teacher", z.t.INTACT, z.t.BASE)]
    results = []
    for k, title in {**FILES, **native.STREAM}.items():
        if z.marker(k).is_file():
            candidate = z.checked(k)
            baseline = z.checked(z.bridge.BASE) if k in native.STREAM else cut
            results.append(
                row(
                    title,
                    *recoveries(intact[0], baseline[0], teacher[0], candidate[0]),
                    len(candidate[1]),
                    len(teacher[1] - candidate[1]),
                )
            )
    if results:
        lines.extend(
            [
                "No calculations or partial answers are supplied in these independent trials. Recovered counts the intact student's successes lost in the cut and restored by the edit. Beyond both counts new teacher successes that neither baseline solved. Lost counts original cut successes the edit missed. At 2.69B the cut lost 49 intact pairs and solved 14 pairs in total. At 1.71B it lost all 61 and solved zero.",
                "",
                "| File | Pairs /112 | Recovered | Beyond both | Lost | Teacher pairs missed /95 | Wins /24 | Teacher wins missed /24 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                *results,
                "",
            ]
        )
    common = []
    for k in FILES:
        key = k.replace("stream-cut-", "stream-fold-")
        if z.marker(k).is_file() and z.marker(key).is_file():
            common.append(
                row(
                    k.split("-")[-1].title(),
                    *shared_recovery(
                        teacher[0],
                        intact[0],
                        cut[0],
                        z.checked(z.bridge.BASE)[0],
                        z.checked(k)[0],
                        z.checked(key)[0],
                    ),
                )
            )
    if common:
        lines.extend(
            [
                "Match the same teacher successes across both widths. Start with the pairs the 120B teacher solved and both unadapted cuts missed. Split repeated gains according to whether the intact student also solved the pair. This comparison uses independently fitted weights and the same test items.",
                "",
                "| Error target | Missed by both cuts | Both recover intact success | Both exceed intact | 2.69B only | 1.71B only | Still missed by both |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *common,
                "",
            ]
        )
    effects = []
    for baseline, prior, names in (
        (z.t.BASE, "stream-cut-both", {**FILES, **f.BALANCE}),
        (z.bridge.BASE, "stream-fold-both", {**native.STREAM, **native.BALANCE}),
    ):
        stats = {
            k: z.checked(k)[0] for k in (baseline, *names) if z.marker(k).is_file()
        }
        effects.extend(comparisons(stats, names, teacher[2], baseline, prior))
    if effects:
        lines.extend(
            [
                "How uncertain is the net change in solved pairs? A gain requires both answers on a previously missed pair. Resample 16 whole pairs with replacement within each of seven families. We calculate the exact distribution of the bootstrap score changes by adding the possible gains, ties and losses for each draw. The central 95% interval covers variation among these generated pairs. It cannot capture variation in training seeds, prompts from other families or student architectures. These comparisons reuse a development panel and are exploratory.",
                "",
                "| Edit | Compared with | Gained | Lost | Net /112 | Bootstrap interval |",
                "|---|---|---:|---:|---:|---:|",
                *effects,
                "",
            ]
        )
    return lines


def job(*, folded=False):
    from campaign import Work

    if folded:
        return Work(
            "paired-stream-folded",
            native.STREAM_DONE,
            ("./torch-run", "paired_stream.py", "--folded"),
            (DONE, native.b.DONE),
        )
    return Work(
        "paired-stream", DONE, ("./torch-run", "paired_stream.py"), (f.l.cut.DONE,)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folded", action="store_true")
    run(folded=cli.parse_args().folded)
