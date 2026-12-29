"""Choose physical FFN channels by the response to opposite teacher decisions."""

import math
from contextlib import contextmanager
from statistics import mean

import capacity_lessons as lessons
import channel_joint as j
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

m, t = j.m, j.t
MATCH, SIGN = m.DECISION
CONTROLS = (j.BASE, j.JOINT)
ARMS = (*CONTROLS, MATCH, SIGN)
SITES = (4, 7, 17, 25)
TASKS = {"Verdict": 6, "Database or web": 12, "Logic": 6, "Letters": 6}
BATCH = 6
SEED = 832687
DONE = j.ROOT / "decision.json"


def config():
    if digest(lessons.examples()) != lessons.LESSONS:
        raise ValueError("Changed teacher examples")
    ref = j.checked()
    return {
        **j.config(),
        "decision": 1,
        "examples": lessons.LESSONS,
        "controls": {k: ref["files"][k]["sha256"] for k in CONTROLS},
        "masks": {k: digest(ref["files"][k]["indices"]) for k in CONTROLS},
        "sites": list(SITES),
        "sign_seed": SEED,
        "groups": list(TASKS.values()),
        "batch": BATCH,
    }, ref


def indices():
    return (
        [(i, i + 1) for i in range(0, 12, 2)]
        + [(i, i + 12) for i in range(12, 24)]
        + [(i, i + 1) for i in range(36, 60, 2)]
    )


def contrasts(encoded):
    """Return adjacent opposite decisions, with only shared answer tokens supplied."""
    from rule_fit import distinguishing

    pairs = indices()
    if len(encoded) != 60 or len({tuple(p) for p, _ in encoded}) != 60:
        raise ValueError("Incomplete or duplicated calibration questions")
    result = []
    for i, k in pairs:
        (p, a), (q, b) = encoded[i], encoded[k]
        z = distinguishing(a, b)
        if i < 36 and z != 0:
            raise ValueError("Changed tool commands")
        for prompt, target, rival in ((p, a, b), (q, b, a)):
            if not prompt or target[-1] != 2 or 2 in target[:-1]:
                raise ValueError("Incomplete reply")
            result.append((prompt + target[:z], [target[z], rival[z]]))
    return result


def batches(tok, rows, device, calibration):
    import torch

    import portable_reasoning as pr
    import transfer

    encoded = [transfer.encode(tok, q) for q in rows]
    live = pr.tokenize(tok, [(q["system"], q["user"]) for q in rows])["direct"]
    if live != [p for p, _ in encoded] or any(tuple(p) in calibration for p in live):
        raise ValueError("Calibration overlap or changed deployment template")
    examples = contrasts(encoded)
    batches = []
    for i in range(0, len(examples), BATCH):
        part = examples[i : i + BATCH]
        seq = [torch.tensor(p, device=device) for p, _ in part]
        ids = torch.nn.utils.rnn.pad_sequence(
            seq, batch_first=True, padding_value=tok.pad_token_id
        )
        positions = (
            torch.arange(len(seq), device=device),
            ids.new_tensor([len(p) - 1 for p in seq]),
        )
        labels = ids.new_tensor([v for _, v in part])
        if len(seq) % 2 or not torch.equal(labels[::2], labels[1::2].flip(1)):
            raise ValueError("Unpaired decisions")
        batches.append(((ids, positions), labels))
    return batches


@contextmanager
def gates(layers, scales):
    def apply(scale):
        def hook(module, args):
            (x,) = args
            if scale.ndim != 2 or x.ndim != 3 or scale.shape != x.shape[::2]:
                raise ValueError("Expected a channel multiplier per sequence")
            return ((x.float() * scale[:, None, :]).to(x.dtype),)

        return hook

    handles = []
    try:
        for index, scale in scales.items():
            handles.append(
                layers[index].mlp.down_proj.register_forward_pre_hook(apply(scale))
            )
        yield
    finally:
        for h in handles:
            h.remove()


def margin(head, output, targets):
    values = head(output).float().gather(1, targets)
    return values[:, 0] - values[:, 1]


def sensitivity(body, head, batch, width):
    import torch

    inputs, labels = batch
    expected = j.x.forward(body, inputs)
    gains = torch.ones(
        len(body.layers), len(labels), width, device=labels.device, requires_grad=True
    )
    with torch.enable_grad(), gates(body.layers, dict(enumerate(gains.unbind()))):
        hidden = j.x.forward(body, inputs)
        values = margin(head, hidden, labels)
        (grad,) = torch.autograd.grad(values.sum(), gains)
    if not torch.equal(hidden, expected) or not torch.equal(
        expected, j.x.forward(body, inputs)
    ):
        raise ValueError("Unit gains or rollback changed the intact computation")
    if not torch.isfinite(grad).all() or not torch.isfinite(values).all():
        raise ValueError("Invalid decision gradient")
    return grad.unflatten(1, (-1, 2)).mean(2), values.detach()


def probe(body, head, panel):
    return [
        x
        for inputs, targets in panel
        for x in margin(head, j.x.forward(body, inputs), targets).tolist()
    ]


def measure(body, head, panel, width):
    import torch

    parts, values = [], []
    for batch in panel:
        gradients, margins = sensitivity(body, head, batch, width)
        parts.append(gradients)
        values.extend(margins.tolist())
    return torch.cat(parts, 1), values


def normalize(deriv, drop, counts):
    """Equalize the diagonal cost on the initial deletion set, before any flips."""
    import torch

    parts = []
    for group in deriv.split(counts):
        energy = group[:, drop].square().sum()
        if not torch.isfinite(energy) or energy <= 0:
            raise ValueError("Missing decision signal")
        parts.append(group / (len(counts) * energy).sqrt())
    return torch.cat(parts)


def choose(inputs, weights, deriv, initial, counts, seed, limit, shortlist):
    import numpy as np
    import torch

    n = inputs.shape[1]
    if (
        weights.shape[1] != n
        or deriv.shape != (sum(counts), n)
        or not 0 < len(initial) < n
        or sorted(set(initial)) != initial
        or not 0 <= initial[0] <= initial[-1] < n
    ):
        raise ValueError("Unmatched channels")
    drop = torch.ones(n, device=inputs.device, dtype=torch.bool)
    drop[initial] = False

    def local(mask):
        return (inputs[:, mask] @ weights[:, mask].T).square().sum()

    baseline = local(drop)
    if not 0 < float(baseline) < math.inf:
        raise ValueError("Degenerate activation loss")
    raw = ((inputs.T @ inputs) * (weights.T @ weights)) / baseline
    raw = (raw + raw.T) * 0.5
    g = normalize(deriv, drop, counts)
    signs = g.new_tensor(np.random.default_rng(seed).choice([-1, 1], size=n))
    indices, stats = {}, {}
    for key, sensitivity in ((MATCH, g), (SIGN, g * signs)):
        cost = sensitivity.T @ sensitivity
        gram = (raw + (cost + cost.T) * 0.5).cpu().numpy()
        removed, steps, first, last = j.improve(
            gram, drop.cpu().numpy(), np.ones(n), limit, shortlist
        )
        mask = torch.as_tensor(removed, device=inputs.device)
        indices[key] = torch.where(~mask)[0]
        realized = float(local(mask) / baseline)
        fitted = float(sensitivity[:, mask].sum(1).square().sum())
        true = float(g[:, mask].sum(1).square().sum())
        start = float(sensitivity[:, drop].sum(1).square().sum())
        stats[key] = {
            "steps": steps,
            "initial": first,
            "final": last,
            "local": realized,
            "fit": fitted,
            "true": true,
            "before": start,
            "baseline": float(baseline),
        }
        if not math.isclose(realized + fitted, last, rel_tol=5e-5):
            raise ValueError("Exchange disagrees with direct deletion")
        del cost, gram
    return indices, stats


def select(engine, cfg, ref, positions, grad):
    import torch

    ids, pos = positions
    samples = j.d.r.pg.capture(engine, ids, pos)
    original = t.core.remember(engine)
    indices, layers = ({k: [] for k in m.DECISION} for _ in range(2))
    n = cfg["active"]
    if len(ids) != 136 or len(pos[0]) != 136 * cfg["positions"]:
        raise ValueError("Different local samples")
    for i, (a, (_, _, w), g, initial) in enumerate(
        zip(samples, original, grad, ref["files"][j.BASE]["indices"], strict=True)
    ):
        if (
            a.shape != (len(pos[0]), j.b.f.PAD)
            or w[:, n:].count_nonzero()
            or g[:, n:].count_nonzero()
        ):
            raise ValueError("Changed padding")
        keep, stats = choose(
            a[:, :n].float(),
            w[:, :n].float(),
            g[:, :n],
            initial,
            cfg["groups"],
            cfg["sign_seed"] + i,
            cfg["limit"],
            cfg["shortlist"],
        )
        for k in keep:
            indices[k].append(keep[k])
            layers[k].append(stats[k])
        print("Layer", i, *[len(v["steps"]) for v in stats.values()], flush=True)
    return {k: torch.stack(v) for k, v in indices.items()}, layers


def mask_trial(body, head, panel, site, kept, grad, reference):
    """Compare the tangent with a causal, unquantized removal at just one site."""

    mask = grad.new_zeros(grad.shape[1])
    mask[kept] = 1
    predicted = -(grad @ (1 - mask))
    values = []
    for inputs, targets in panel:
        with gates(body.layers, {site: mask.expand(len(targets), -1)}):
            z = j.x.forward(body, inputs)
            values.extend(margin(head, z, targets).tolist())
    if probe(body, head, panel) != reference:
        raise ValueError("Activation rollback failed")
    return {"predicted": predicted.tolist(), "observed": values}


def experiment(engine, gg, cfg, ref):
    body, head = t.core.backbone_of(engine), engine.model.lm_head
    ids, points = t.calibration(engine.tok, "cuda")
    ends = points[1][-len(ids) :]
    calibration = {
        tuple(seq[: n + 1]) for seq, n in zip(ids.tolist(), ends.tolist(), strict=True)
    }
    train, check = lessons.examples()
    panel = batches(engine.tok, train, "cuda", calibration)
    gradients, _ = measure(body, head, panel, j.b.f.PAD)
    positions = ids, j.d.r.pg.sample_points(ends)
    ids_by_file, layers = select(engine, cfg, ref, positions, gradients)
    del gradients
    # No derivative or response from the check set enters the index selection.
    data = j.pack_selected(
        engine, gg, cfg, {k: m.path(k) for k in m.DECISION}, ids_by_file, layers
    )
    panel = batches(engine.tok, check, "cuda", calibration)
    gradients, baseline = measure(body, head, panel, j.b.f.PAD)
    data.update(reference=baseline, causal={}, packed={})
    for k in ARMS:
        entry = (ref if k in CONTROLS else data)["files"][k]
        data["causal"][k] = {
            str(i): mask_trial(
                body, head, panel, i, entry["indices"][i], gradients[i], baseline
            )
            for i in SITES
        }
        with t.rollback(engine):
            t.core.restore(engine, m.decode(gg, k))
            data["packed"][k] = probe(body, head, panel)
        if probe(body, head, panel) != baseline:
            raise ValueError("Packed rollback failed")
        print("Checked decisions", k, flush=True)
    return data


def verify_layer(stats, initial, indices, cfg, ref, matched):
    if (
        len(stats["steps"]) > cfg["limit"]
        or j.replay(initial, stats["steps"], cfg["active"]) != indices
        or not all(
            0 <= stats[k] < math.inf
            for k in ("fit", "true", "before", "local", "final", "initial")
        )
        or stats["local"] <= 0
        or not math.isclose(stats["baseline"], ref, rel_tol=5e-5)
        or not math.isclose(stats["initial"], 1 + stats["before"], rel_tol=5e-5)
        or not math.isclose(
            stats["initial"] + sum(z[2] for z in stats["steps"]),
            stats["final"],
            rel_tol=1e-6,
        )
        or not math.isclose(stats["local"] + stats["fit"], stats["final"], rel_tol=5e-5)
        or matched
        and stats["fit"] != stats["true"]
    ):
        raise ValueError("Inconsistent decision exchanges")


def validate(cfg, data, ref):
    files = data["files"]
    if (
        data["energy"] != ref["energy"]
        or set(files) != set(m.DECISION)
        or len(set(cfg["controls"].values()) | {v["sha256"] for v in files.values()})
        != len(ARMS)
    ):
        raise ValueError("Unexpected or repeated deployment")
    start = ref["files"][j.BASE]
    for k, info in files.items():
        if (
            len(info["sha256"]) != 64
            or info["parameters"] != cfg["parameters"]
            or info["bytes"] != cfg["bytes"]
            or m.path(k).stat().st_size != cfg["bytes"]
            or info["widths"] != [cfg["width"]] * m.COUNT
        ):
            raise ValueError("Mismatched physical budget")
        j.d.validate_indices(info["indices"], cfg["width"], cfg["active"], m.COUNT)
        for layer, ids, base, cost, local in zip(
            info["layers"],
            info["indices"],
            start["indices"],
            start["layers"],
            info["local"],
            strict=True,
        ):
            verify_layer(layer, base, ids, cfg, cost["initial"], k == MATCH)
            if (
                len(local) != 4
                or local[0] != local[1]
                or not all(0 < val < math.inf for val in local)
            ):
                raise ValueError("Unexpected local refit")
        for field in ("unpacked", "losses"):
            j.x.error(data, info[field])
    validate_readout(data)


def validate_readout(data):
    def check(values, n=60):
        if len(values) != n or not all(map(math.isfinite, values)):
            raise ValueError("Invalid margin vector")

    check(data["reference"])
    if set(data["packed"]) != set(ARMS) or set(data["causal"]) != set(ARMS):
        raise ValueError("Missing comparison")
    for k in ARMS:
        check(data["packed"][k])
        if set(data["causal"][k]) != set(map(str, SITES)):
            raise ValueError("Missing single-layer mask")
        for trial in data["causal"][k].values():
            check(trial["predicted"], 30)
            check(trial["observed"])


def checked():
    cfg, ref = config()
    doc = read(DONE)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed decision experiment")
    validate(cfg, doc["data"], ref)
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "channel-decision",
        DONE,
        ("./torch-run", "channel_decision.py"),
        (j.DONE, lessons.DONE),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, ref = config()

    def sources():
        if m.checksum(j.b.o.path(j.b.SOURCE)) != cfg["parent"] or any(
            m.checksum(m.path(k)) != v for k, v in cfg["controls"].items()
        ):
            raise ValueError("Control or source changed")

    sources()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg, ref)
    sources()
    if config()[0] != cfg or any(
        m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Exported decisions changed")
    validate(cfg, data, ref)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def summary(baseline, observed, predictions=None):
    offset = 0
    for task, n in TASKS.items():
        change, error = [], []
        original, edited = set(), set()
        for i in range(offset, offset + n):
            a, b = baseline[2 * i : 2 * i + 2], observed[2 * i : 2 * i + 2]
            delta = mean(b) - mean(a)
            change.append(delta**2)
            if predictions is not None:
                error.append((predictions[i] - delta) ** 2)
            if min(a) > 0:
                original.add(i)
            if min(b) > 0:
                edited.add(i)
        yield (
            task,
            n,
            mean(change),
            mean(error) if error else None,
            len(original),
            len(edited),
            len(edited - original),
            len(original - edited),
        )
        offset += n


def report():
    if not DONE.exists():
        return []
    data = checked()
    baseline = data["reference"]
    files = {**j.checked()["files"], **data["files"]}
    physical, masks, tasks = [], [], []
    for k in ARMS:
        info = files[k]
        overall = list(summary(baseline, data["packed"][k]))
        physical.append(
            row(
                m.ALL[k],
                f"{info['parameters']:,}",
                f"{info['bytes']:,}",
                f"{mean(v[2] for v in overall):.4f}",
                f"{j.x.error(data, info['losses']):.4f}",
                *(sum(v[i] for v in overall) for i in range(5, 8)),
            )
        )
        tasks.extend(
            row(m.ALL[k], task, n, f"{loss:.4f}", before, after, gain, lost)
            for task, n, loss, _, before, after, gain, lost in overall
        )
        for site, trial in data["causal"][k].items():
            v = list(summary(baseline, trial["observed"], trial["predicted"]))
            masks.append(
                row(
                    m.ALL[k],
                    site,
                    f"{mean(x[2] for x in v):.4f}",
                    f"{mean(x[3] for x in v):.4f}",
                    *(sum(x[i] for x in v) for i in range(5, 8)),
                )
            )
    return [
        "### Do decision gradients protect physical cuts?",
        "",
        "The [selection protocol](ACTIVATIONS.md#can-paired-teacher-decisions-guide-a-physical-width-cut) uses separate groups of 30 opposite decisions for selection and checking. Each pair compares only the correct token with its rival after any common prefix. Both margins must be positive to count a pair. Loss measures the squared change in their mean relative to the intact 3.22B student. The four tasks have equal weight. Premise error uses another 32 comparisons. The [free responses](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) test the exported files without answer choices.",
        "",
        "| Selection | Parameters | Bytes | Margin loss | Premise error | Pairs /30 | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *physical,
        "",
        "| Selection | Decision | Pairs | Margin loss | Original | Reloaded | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *tasks,
        "",
        "Mask one layer at a time in the intact student. Prediction error measures squared disagreement between the gradient estimate and the observed change in paired margin. No weights are repacked for this diagnostic.",
        "",
        "| Selection | Layer | Margin loss | Prediction error | Pairs /30 | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *masks,
        "",
    ]


if __name__ == "__main__":
    run()
