"""Route existing Q3 scale changes using paired decisions from the 120B teacher."""

import math
import random
from contextlib import ExitStack

import channel_consensus as repair
import channel_decision as decisions
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

slots, j, m = repair.slots, repair.j, repair.m
METHODS = ("high", "low", "random")
SEED = 737279
GROUPS = (6, 12, 6, 6)
BLOCK = slots.BLOCK
TOKENS = (
    "07f534b0727616fcb989ef9c3eb6675b39a482168a9ba4dd9341084b030fc5c6",
    "1ff843b4652f7ba93eb566a22556fc4437bd5b2a3407ee7ef0652aa86cd1503d",
)


def key(n, method):
    k = f"vote-{n}-{method}"
    if k not in m.VOTE:
        raise ValueError("Unknown arrangement")
    return k


def done(n):
    if n not in slots.SIZES:
        raise ValueError("Wrong width")
    return j.ROOT / f"vote-{n}.json"


def job(n):
    from campaign import Work

    return Work(
        f"channel-vote-{n}",
        done(n),
        ("./torch-run", "channel_vote.py", str(n)),
        (repair.done(n),),
    )


def sources(n):
    return slots.key(n, "anchor"), repair.key(n, "agree")


def config(n):
    _, _, base, _ = repair.config(n)
    control, proposal = sources(n)
    changes = repair.checked(n)["files"][proposal]
    if (
        tuple(decisions.TASKS.values()) != GROUPS
        or digest(decisions.lessons.examples()) != decisions.lessons.LESSONS
        or any(changes[k] != base[k] for k in ("widths", "bytes", "parameters"))
    ):
        raise ValueError("Changed lessons or mismatched files")
    return {
        "version": 1,
        "width": n,
        "seed": SEED,
        "groups": list(GROUPS),
        "batch": decisions.BATCH,
        "lessons": decisions.lessons.LESSONS,
        "tokens": list(TOKENS),
        "files": {control: base["sha256"], proposal: changes["sha256"]},
        "shape": {k: base[k] for k in ("widths", "bytes", "parameters")},
    }


def ranking(values, groups=GROUPS):
    import torch

    if (
        values.ndim != 3
        or len(values) != 2 * sum(groups)
        or min(groups) <= 0
        or not torch.isfinite(values).all()
    ):
        raise ValueError("Invalid paired gradients")
    paired = values.double().unflatten(0, (-1, 2)).mean(1)
    norm = paired.square().mean((1, 2), keepdim=True).sqrt()
    return torch.stack(
        [x.mean(0) for x in (paired / norm.clamp_min(1e-12)).split(groups)]
    ).mean(0)


def choose(scores, costs, seed):
    """Take one of two neighboring norms, never use the excluded median."""
    if (
        len(scores) != len(costs)
        or len(scores) < 2
        or min(costs) < 0
        or not all(map(math.isfinite, [*scores, *costs]))
    ):
        raise ValueError("Invalid candidates")
    ids = sorted(range(len(costs)), key=costs.__getitem__)
    if len(ids) % 2:
        ids.pop(len(ids) // 2)
    rng = random.Random(seed)
    result = {k: [] for k in METHODS}
    for a, b in zip(ids[::2], ids[1::2], strict=True):
        if scores[a] < scores[b]:
            a, b = b, a
        result["high"].append(a)
        result["low"].append(b)
        result["random"].append(rng.choice((a, b)))
    return {k: sorted(v) for k, v in result.items()}


def route(delta, alpha, block=BLOCK):
    """Differentiate each example's group multipliers through all token positions."""
    import torch.nn.functional as F

    def hook(module, args, out):
        x = args[0]
        if (
            x.shape[0] != alpha.shape[0]
            or x.shape[2] != alpha.shape[1] * block
            or delta.shape != module.weight.shape
        ):
            raise ValueError("Unmatched down projection")
        gated = x.float() * alpha.repeat_interleave(block, dim=1)[:, None, :]
        return out + F.linear(gated, delta).to(out.dtype)

    return hook


def gradients(body, head, batch, deltas, n):
    import torch

    inputs, labels = batch
    expected = j.x.forward(body, inputs)
    alpha = torch.zeros(
        len(body.layers), len(labels), n, device=labels.device, requires_grad=True
    )
    with torch.enable_grad(), ExitStack() as stack:
        for layer, change, switch in zip(
            body.layers, deltas, alpha.unbind(), strict=True
        ):
            hook = route(change, switch)
            stack.callback(layer.mlp.down_proj.register_forward_hook(hook).remove)
        hidden = j.x.forward(body, inputs)
        margins = decisions.margin(head, hidden, labels)
        (grad,) = torch.autograd.grad(margins.sum(), alpha)
    if not torch.equal(hidden, expected) or not torch.equal(
        j.x.forward(body, inputs), expected
    ):
        raise ValueError("Zero edit or hook rollback changed activations")
    return grad.transpose(0, 1)


def batches(tok, examples, calibration, split, device="cuda"):
    panel = decisions.batches(tok, examples, device, calibration)
    tokens = [
        (ids.tolist(), pos[1].tolist(), labels.tolist())
        for (ids, pos), labels in panel
    ]
    if digest(tokens) != TOKENS[split]:
        raise ValueError("Changed question, shared prefix, or contrast tokens")
    return panel


def select(engine, gg, cfg):
    import torch

    n = cfg["width"]
    control, proposal = sources(n)
    body, head = j.t.core.backbone_of(engine), engine.model.lm_head
    ids, points = j.t.calibration(engine.tok, "cuda")
    calibration = {
        tuple(seq[: end + 1])
        for seq, end in zip(ids.tolist(), points[1][-len(ids) :].tolist(), strict=True)
    }
    train, check = decisions.lessons.examples()
    panel = batches(engine.tok, train, calibration, 0)
    inputs = panel[0][0]
    initial = j.x.forward(body, inputs)
    with j.t.rollback(engine):
        parents = m.decode(gg, control)
        j.t.core.restore(engine, parents)
        child = m.decode(gg, proposal)
        if not all(
            torch.equal(a[i], b[i])
            for a, b in zip(child, parents, strict=True)
            for i in (0, 1)
        ):
            raise ValueError("Incompatible scale changes")
        deltas = [
            new[2].float() - old[2].float()
            for old, new in zip(parents, child, strict=True)
        ]
        del child
        costs = torch.stack(
            [v.view(v.size(0), n, BLOCK).square().sum((0, 2)).sqrt() for v in deltas]
        )
        parts = []
        for i, batch in enumerate(panel):
            parts.append(gradients(body, head, batch, deltas, n))
            print("Teacher contrasts", n, i, flush=True)
        scores = ranking(torch.cat(parts)).cpu().tolist()
    if not torch.equal(initial, j.x.forward(body, inputs)):
        raise ValueError("Failed rollback after gradient measurement")
    costs = costs.cpu().tolist()
    groups = [
        choose(x, y, SEED + i)
        for i, (x, y) in enumerate(zip(scores, costs, strict=True))
    ]
    return {"scores": scores, "norms": costs, "groups": groups}, check, calibration


def splice(before, after, selected, n):
    import numpy as np

    if (
        before.dtype != np.uint8
        or after.dtype != np.uint8
        or before.shape != after.shape
        or len(selected) != n // 2
        or selected != sorted(set(selected))
        or not selected
        or selected[0] < 0
        or selected[-1] >= n
    ):
        raise ValueError("Invalid group mask or bytes")
    a, b = (v.reshape(-1, n, 110) for v in (before, after))
    if not np.array_equal(a[:, :, :108], b[:, :, :108]):
        raise ValueError("Unrelated quantization change")
    result = a.copy()
    result[:, selected, 108:] = b[:, selected, 108:]
    edits = int(np.count_nonzero((a[:, :, 108:] != result[:, :, 108:]).any(axis=2)))
    return result.reshape(before.shape), edits


def export(gg, cfg, groups, method):
    import numpy as np

    n = cfg["width"]
    base, proposal = sources(n)
    a, b = repair.tensors(gg, base), repair.tensors(gg, proposal)
    chunks, counts = {}, []
    for i, layer in enumerate(groups):
        name = m.f.o.names(i)[2]
        v = a[name]
        if v.tensor_type.name != "Q3_K" or b[name].data_offset != v.data_offset:
            raise ValueError("Invalid matrix")
        out, count = splice(v.data, b[name].data, layer[method], n)
        chunks[v.data_offset] = out.tobytes()
        counts.append(count)
    k = key(n, method)
    sha = slots.transfer.write_file(m.path(base), m.path(k), chunks)
    saved = repair.tensors(gg, k)
    if (
        len(chunks) != m.COUNT
        or set(saved) != set(a)
        or sum(int(v.n_elements) for v in saved.values()) != cfg["shape"]["parameters"]
    ):
        raise ValueError("Changed file layout")
    for name, tensor in saved.items():
        v = a[name]
        if tensor.data_offset != v.data_offset:
            raise ValueError("Changed file offset")
        if v.data_offset in chunks:
            if tensor.data.tobytes() != chunks[v.data_offset]:
                raise ValueError("Wrong scale bytes")
        elif not np.array_equal(tensor.data, v.data):
            raise ValueError("Changed unrelated weights")
    return {**cfg["shape"], "sha256": sha, "changed": counts}


def experiment(engine, gg, cfg):
    import torch

    data, check, calibration = select(engine, gg, cfg)
    n = cfg["width"]
    data["files"] = {key(n, k): export(gg, cfg, data["groups"], k) for k in METHODS}
    panel = batches(engine.tok, check, calibration, 1)
    body, head = j.t.core.backbone_of(engine), engine.model.lm_head
    reference = j.x.forward(body, panel[0][0])
    data["margins"] = {}
    for k in (*sources(n), *data["files"]):
        with j.t.rollback(engine):
            j.t.core.restore(engine, m.decode(gg, k))
            data["margins"][k] = decisions.probe(body, head, panel)
        if not torch.equal(reference, j.x.forward(body, panel[0][0])):
            raise ValueError("Failed rollback after reload")
        print("Checked", k, flush=True)
    return data


def validate(cfg, data):
    n = cfg["width"]
    if (
        set(data) != {"scores", "norms", "groups", "files", "margins"}
        or set(data["files"]) != {key(n, k) for k in METHODS}
        or set(data["margins"]) != {*sources(n), *data["files"]}
        or any(len(data[name]) != m.COUNT for name in ("scores", "norms", "groups"))
    ):
        raise ValueError("Missing treatment or control")
    for i, (a, b, groups) in enumerate(
        zip(data["scores"], data["norms"], data["groups"], strict=True)
    ):
        if len(a) != n or groups != choose(a, b, SEED + i):
            raise ValueError("Changed ranking")
    for scores in data["margins"].values():
        if len(scores) != 2 * sum(GROUPS) or not all(map(math.isfinite, scores)):
            raise ValueError("Invalid check margins")
    seen = set(cfg["files"].values())
    for k, v in data["files"].items():
        if (
            any(v[q] != z for q, z in cfg["shape"].items())
            or len(v["changed"]) != m.COUNT
            or any(
                type(i) is not int or not 0 < i <= m.f.HIDDEN * (n // 2)
                for i in v["changed"]
            )
            or len(v["sha256"]) != 64
            or v["sha256"] in seen
            or m.path(k).stat().st_size != v["bytes"]
        ):
            raise ValueError("Changed file or budget")
        seen.add(v["sha256"])


def checked(n):
    cfg = config(n)
    doc = read(done(n))
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed group selection")
    validate(cfg, doc["data"])
    return doc["data"]


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = config(n)

    def verify():
        if any(m.checksum(m.path(k)) != sha for k, sha in cfg["files"].items()):
            raise ValueError("Changed scale reference")

    verify()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg)
    verify()
    if config(n) != cfg or any(
        m.checksum(m.path(k)) != doc["sha256"] for k, doc in data["files"].items()
    ):
        raise ValueError("Changed lessons or file")
    validate(cfg, data)
    write(done(n), {"config": cfg, "data": data, "digest": digest(data)})
    checked(n)


def pairs(margins):
    if len(margins) % 2:
        raise ValueError("Incomplete decisions")
    return {i // 2 for i in range(0, len(margins), 2) if min(margins[i : i + 2]) > 0}


def report():
    import capacity_live as live
    import channel_finish
    import season_report
    import slot_report
    import verb_boundary
    import verb_factor_report
    import verb_format_report
    import verb_four_report
    import verb_report
    import verb_style_report
    import verb_switch_report

    rows, transfer, tools = [], [], []
    for n in slots.SIZES:
        if not done(n).exists():
            continue
        data = checked(n)
        parent, proposal = sources(n)
        keys = [key(n, method) for method in METHODS]
        margins = data["margins"]
        first = margins[parent]
        old = pairs(first)
        for k in (parent, proposal, *keys):
            trial = margins[k]
            now = pairs(trial)
            by_type = []
            start = 0
            for count in GROUPS:
                by_type.append(len(now & set(range(start, start + count))))
                start += count
            rows.append(
                row(
                    m.ALL[k],
                    *by_type,
                    len(now),
                    len(now - old),
                    len(old - now),
                    sum(a < b for a, b in zip(trial, first, strict=True)),
                )
            )
        for method, k in zip(METHODS, keys, strict=True):
            groups = [layer[method] for layer in data["groups"]]
            cost = math.sqrt(
                sum(
                    cost[i] ** 2
                    for indices, cost in zip(groups, data["norms"], strict=True)
                    for i in indices
                )
            )
            predicted = sum(
                values[i]
                for ids, values in zip(groups, data["scores"], strict=True)
                for i in ids
            )
            info = data["files"][k]
            transfer.append(
                row(
                    m.ALL[k],
                    f"{info['parameters']:,}",
                    f"{info['bytes']:,}",
                    sum(map(len, groups)),
                    f"{sum(info['changed']):,}",
                    f"{cost:.4f}",
                    f"{predicted:.2f}",
                )
            )
        for mode in live.TOOLS:
            tools.extend(slot_report.tool_comparison(parent, keys, keys[0], mode))
    if not rows:
        return []
    return [
        "### Can paired decisions guide the transfer of scale changes?",
        "",
        "The [selection procedure](ACTIVATIONS.md#can-the-teacher-decide-which-fitted-scales-to-keep) chooses one of each pair of similarly sized changes within a layer. Only scales already present in the full repair may move into the sorted file. Norm measures the actual decoded weight change. Score sums the normalized training derivatives. Higher scores predict larger gains in signed margins on the training pairs.",
        "",
        "| File | Parameters | Bytes | Groups | Changed scales | Norm | Score |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *transfer,
        "",
        "On separate examples, each question supplies only the shared answer prefix. Count pairs where both teacher tokens beat the opposite choice at the first difference. Gains and losses compare with the sorted file before any scale changes. Worse counts individual margins that fell. These diagnostic choices do not establish successful searches or full answers.",
        "",
        "| File | Verdict /6 | Database or web /12 | Logic /6 | Letters /6 | Pairs /30 | Gain | Loss | Worse /60 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *tools,
        *channel_finish.report(),
        *verb_boundary.report(),
        *verb_report.report(),
        *verb_switch_report.report(),
        *season_report.report(),
        *verb_factor_report.report(),
        *verb_four_report.report(),
        *verb_format_report.report(),
        *verb_style_report.report(),
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, choices=slots.SIZES)
    run(parser.parse_args().n)
