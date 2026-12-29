"""Read and transplant clue signals from uniform attention and single positions."""

from contextlib import ExitStack

import rule_factor as f
import rule_stage as stage
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

r, p, g, s, t = f.r, f.p, f.g, f.s, f.t
DONE = r.ROOT / "pool.json"
KINDS = ("mean", "last")
SITES = tuple(f"{k}-{i}" for k in KINDS for i in range(p.LAYER + 1)) + ("mlp",)
SIZES = {"discovery": 48, "replication": 48, "structure": 144, "rewrite": 144}
ARMS = (
    "Refit",
    "Mean",
    "Last",
    "Final mean",
    "MLP",
    "Displaced",
    "Other clues",
    "Other rule",
)
N = len(r.NAMES)


def job():
    from campaign import Work

    return Work(
        "rule-pool",
        DONE,
        ("./torch-run", "rule_pool.py"),
        (f.DONE, *(bench.INPUTS for bench in stage.PANELS.values())),
    )


def config():
    cfg, _, rows, prior = f.config()
    info = prior["channels"]
    p.spans(info["block"], info["ids"])
    return (
        {
            **cfg,
            "control": f.checked(f.BOTH)["sha256"],
            "pool": 1,
            "panels": {
                **{k: r.TOKENS[k] for k in s.SPLITS},
                **{k: v.TOKENS for k, v in stage.PANELS.items()},
            },
            "sites": list(SITES),
        },
        rows,
        info["ids"],
    )


def questions(split):
    if split in s.SPLITS:
        qs = [q for q in r.validate_cases()[split] if q.domain == "logic"]
        tokens = r.cached(split, "direct")
    else:
        bench = stage.PANELS[split]
        qs = bench.questions()
        tokens = bench.verified(read(bench.INPUTS))[stage.s.SHORT]
    if len(qs) != SIZES[split] or any(
        q.answer != qs[i ^ 3].answer
        or q.answer == qs[i ^ 1].answer
        or q.uid[:-1] != qs[i ^ 1].uid[:-1]
        or not q.uid.endswith(f"-{i % 2}")
        for i, q in enumerate(qs)
    ):
        raise ValueError("Changed instruction or polarity order")
    return [tokens[r.live.DIRECT, q.prompt] for q in qs], [
        r.NAMES.index(q.answer) for q in qs
    ]


def payload(tok, seqs):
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


def pooled(x, end):
    import torch

    mask = torch.arange(x.size(1), device=x.device)[None] <= end[:, None]
    return (
        x.masked_fill(~mask[..., None], 0).sum(1, dtype=torch.float32)
        / (end + 1)[:, None]
    )


def capture(body, inputs):
    records = {}
    _, pos = inputs

    def collect(i):
        def hook(module, args):
            records[f"last-{i}"] = args[0][pos].float()
            records[f"mean-{i}"] = pooled(args[0], pos[1])

        return hook

    with ExitStack() as stack:
        for i, layer in enumerate(body.layers):
            stack.callback(
                layer.self_attn.v_proj.register_forward_pre_hook(collect(i)).remove
            )
        records["mlp"], _, raw, hidden = g.capture(body, inputs)
    if set(records) != set(SITES):
        raise ValueError("Incomplete layer scan")
    return records, g.rms(body, raw), hidden


def fit(engine, body, rows):
    import torch

    tok = engine.tok
    seqs = r.live.pr.tokenize(tok, [(r.live.DIRECT, text) for text, _, _ in rows])[
        "direct"
    ]
    cached = r.cached("train", "direct")
    if len(seqs) != len(rows) or any(
        cached[r.live.DIRECT, rows[i][0]] != seqs[i]
        for start in range(0, len(rows), 2 * f.COPIES)
        for i in (start, start + 1)
    ):
        raise ValueError("Training tokenization changed")
    samples, scales = [], []
    for i in range(0, len(seqs), 72):
        x, norm, _ = capture(body, payload(tok, seqs[i : i + 72]))
        samples.append(x)
        scales.append(norm)
    riddles = [q for q in r.panels()["train"] if q.domain == "riddle"]
    quiet = capture(body, g.payload(tok, riddles, "train"))[0]
    ids, pts = t.calibration(tok, "cuda")
    if (len(riddles), len(ids)) != (80, 136):
        raise ValueError("Missing zero targets")
    pos = torch.arange(len(ids), device=ids.device), pts[1][-len(ids) :]
    anchors = capture(body, (ids, pos))[0]
    norm = torch.cat(scales)
    return {
        site: f.original_fit(
            rows,
            torch.cat([x[site] for x in samples]),
            norm,
            torch.cat([quiet[site], anchors[site]]),
        )
        for site in SITES
    }


def metrics(pred, labels):
    """Credit both extremes only if recovered under both instructions."""
    import torch

    if pred.shape != (len(labels), 2 + 2 * N) or not torch.isfinite(pred).all():
        raise ValueError("Invalid scores")
    requested = (
        pred[:, :2].argmax(1) == torch.arange(len(labels), device=labels.device) % 2
    )
    one, three = labels[::2].repeat_interleave(2), labels[1::2].repeat_interleave(2)
    signal = pred[:, 2 : 2 + N]
    high, low = signal.argmax(1) == one, signal.argmin(1) == three
    return [
        int(v.sum()) for v in (requested, high, low, (high & low).view(-1, 2).all(1))
    ]


def select(scores):
    if set(scores) != set(SITES):
        raise ValueError("Missing sites")

    def ranking(site):
        _, high, low, pairs = scores[site]
        return pairs, high + low, -int(site.split("-")[1])

    return {
        k: max((v for v in SITES if v.startswith(k + "-")), key=ranking) for k in KINDS
    }


def replace(pos, channels, signal):
    def hook(module, args, out):
        changed = out.clone()
        changed[pos[0][:, None], pos[1][:, None], channels] = signal.repeat(1, 2).to(
            out.dtype
        )
        return changed

    return hook


def correct(engine, hidden, answer):
    import torch

    tokens = torch.cat([engine.model.lm_head(x).argmax(-1) for x in hidden.split(24)])
    return (tokens == answer).tolist()


def intervene(engine, body, inputs, hidden, outputs, selected, channels, scale, answer):
    import torch

    means = outputs[selected["mean"]]
    up = means[:, 2 : 2 + N]
    pos = inputs[1]
    sources = (
        up,
        outputs[selected["last"]][:, 2 : 2 + N],
        outputs[f"mean-{p.LAYER}"][:, 2 : 2 + N],
        outputs["mlp"][:, 2 : 2 + N],
        means[:, 2 + N :],
        up[pos[0] ^ 2],
        up[pos[0] ^ 1],
    )
    results = {ARMS[0]: correct(engine, hidden, answer)}
    branch = body.layers[p.LAYER].mlp.up_proj
    for arm, values in zip(ARMS[1:], sources, strict=True):
        with branch.register_forward_hook(replace(pos, channels, values / scale)):
            results[arm] = correct(engine, s.x.forward(body, inputs), answer)
    if not torch.equal(hidden, s.x.forward(body, inputs)):
        raise ValueError("Hook rollback changed the residual")
    return results


def experiment(engine, gg, body, rows, channels):
    import torch

    import bit_tensors

    coeff = fit(engine, body, rows)
    token_ids = [
        engine.tok.encode(" " + name, add_special_tokens=False)[0] for name in r.NAMES
    ]
    if len(set(token_ids)) != N:
        raise ValueError("Ambiguous name prefix")
    columns = g.inverse(engine.model.lm_head.weight[token_ids], body.norm.weight)
    layer = body.layers[p.LAYER]
    reference = layer.mlp.down_proj.weight[:, channels].float()
    scale = reference.square().mean().sqrt() / columns.square().mean().sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid product scale")
    book = gg.GGUFReader(str(t.path(f.BOTH)))
    tensors = tuple(bit_tensors.decode(v, "cuda") for v in p.values(book))
    seqs, _ = questions("discovery")
    inputs = payload(engine.tok, seqs)
    baseline = s.x.forward(body, inputs)
    panels = {}
    with t.rollback(engine):
        t.core.assign(layer, tensors)
        for split in SIZES:
            seqs, indices = questions(split)
            batch = payload(engine.tok, seqs)
            labels = batch[0].new_tensor(indices)
            x, _, hidden = capture(body, batch)
            outputs = {k: x[k] @ coeff[k].T for k in SITES}
            scores = {k: metrics(v, labels) for k, v in outputs.items()}
            if split == "discovery":
                selected = select(scores)
                panels[split] = {"scores": scores}
            else:
                answers = labels.new_tensor(token_ids)[labels]
                panels[split] = {
                    "scores": scores,
                    "correct": intervene(
                        engine,
                        body,
                        batch,
                        hidden,
                        outputs,
                        selected,
                        channels,
                        scale,
                        answers,
                    ),
                }
            print(split, selected, [scores[k] for k in selected.values()], flush=True)
    if not torch.equal(baseline, s.x.forward(body, inputs)):
        raise ValueError("Failed to restore starting file")
    return {"selected": selected, "panels": panels}


def validate(data):
    if set(data) != {"selected", "panels"} or set(data["panels"]) != set(SIZES):
        raise ValueError("Wrong panel set")
    for k, n in SIZES.items():
        panel = data["panels"][k]
        if set(panel) != ({"scores"} if k == "discovery" else {"scores", "correct"}):
            raise ValueError("Unexpected panel fields")
        if set(panel["scores"]) != set(SITES):
            raise ValueError("Incomplete scan")
        for values in panel["scores"].values():
            if (
                len(values) != 4
                or any(type(v) is not int or not 0 <= v <= n for v in values)
                or 2 * values[3] > min(values[1:3])
            ):
                raise ValueError("Invalid readout")
        if k == "discovery":
            if data["selected"] != select(panel["scores"]):
                raise ValueError("Selection changed")
        elif set(panel["correct"]) != set(ARMS) or any(
            len(v) != n or any(type(x) is not bool for x in v)
            for v in panel["correct"].values()
        ):
            raise ValueError("Missing intervention")


def checked():
    doc = read(DONE)
    if doc["config"] != config()[0] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed pooling record")
    validate(doc["data"])
    return doc["data"]


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, rows, channels = config()

    def check():
        s.check_files(cfg)
        if checksum(t.path(f.BOTH)) != cfg["control"]:
            raise ValueError("Changed refit")

    check()
    with (
        torch.no_grad(),
        card_focus.deployed(t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        data = experiment(engine, gg, body, rows, channels)
    check()
    validate(data)
    if config()[0] != cfg:
        raise ValueError("Sources changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def pairs(hits):
    if len(hits) % 2:
        raise ValueError("Broken instruction pair")
    return {i // 2 for i in range(0, len(hits), 2) if hits[i] and hits[i + 1]}


def comparison(split, hits):
    """Each independent family keeps both clue directions and all its wordings."""
    from rule_structure_report import interval

    if split == "discovery" or split not in SIZES:
        raise ValueError("Only compare on held panels")
    n = SIZES[split]
    if set(hits) != set(ARMS) or any(len(v) != n for v in hits.values()):
        raise ValueError("Incomplete comparison")
    per_family = n // 24
    mean = pairs(hits["Mean"])
    result = {}
    for control in ("Refit", "Last", "Displaced", "Other clues", "Other rule"):
        other = pairs(hits[control])
        delta = [
            sum((i in mean) - (i in other) for i in range(j, j + per_family))
            for j in range(0, n // 2, per_family)
        ]
        result[control] = (
            len(mean - other),
            len(other - mean),
            sum(delta),
            sum(v > 0 for v in delta),
            sum(v < 0 for v in delta),
            interval(delta),
        )
    return result


def report():
    if not DONE.exists():
        return []
    data = checked()
    scan, arms, effects = [], [], []
    passes = []
    selection = data["selected"]
    for k, n in SIZES.items():
        panel = data["panels"][k]
        for site in dict.fromkeys([*selection.values(), f"mean-{p.LAYER}", "mlp"]):
            scan.append(row(k.capitalize(), n, site, *panel["scores"][site]))
        if k == "discovery":
            continue
        hits = panel["correct"]
        compared = comparison(k, hits)
        effects.extend(
            row(k.capitalize(), ref, *values) for ref, values in compared.items()
        )
        if k in stage.PANELS:
            passes.append(all(compared[ref][2] > 0 for ref in ("Refit", "Last")))
        ref = pairs(hits["Refit"])
        for label in ARMS:
            now = pairs(hits[label])
            arms.append(
                row(
                    k.capitalize(),
                    label,
                    sum(hits[label]),
                    len(now),
                    len(now & ref),
                    len(now - ref),
                    len(ref - now),
                )
            )
    return [
        "### Can attention recover the clues from across the prompt?",
        "",
        "The [readout study](ACTIVATIONS.md#does-uniform-attention-expose-more-of-the-clues-than-the-last-token) fits separate instruction and clue signals to inputs of all 26 attention layers. We select one prompt mean and one final position on Discovery. One and Three count correct maximum and minimum among all twelve names on every prompt. A pair needs both extremes correct under both instructions. The last feed-forward input is the MLP reference.",
        "",
        "| Panel | Prompts | Site | Instruction | One | Three | Pairs |",
        "|---|---:|---|---:|---:|---:|---:|",
        *scan,
        "",
        "Each intervention supplies only 24 clue activations to the existing refit. We leave its instruction gate in place and compare the top first token of the full vocabulary with the correct name prefix. Other clues and Other rule use the selected mean on a counterfactual prompt. Displaced uses the control fit. Shared, gain and loss compare pairs with the unmodified refit. These counts measure first tokens under an intervention. No standalone model or full answers are scored here.",
        "",
        "| Panel | Source | Tokens correct | Pairs | Shared | Gain | Loss |",
        "|---|---|---:|---:|---:|---:|---:|",
        *arms,
        "",
        "The selected mean must improve on both the refit and the selected last position in Structure and Rewrite. "
        + (
            "It passed that directional screen."
            if all(passes)
            else "It failed that directional screen."
        )
        + " The table compares the mean with each reference directly. Families count those with a net gain or loss. The descriptive 95% intervals resample twelve whole families 4,000 times.",
        "",
        "| Panel | Reference | Gained | Lost | Net | Families up | Families down | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
    ]


if __name__ == "__main__":
    run()
