"""Test which transferred changes help a model stop after finding the evidence."""

import math
from statistics import mean

import capacity_codes as codes
import card_order_fit as cards
import channel_transfer as t
import trained_order
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

m, j = t.m, t.j
DONE = j.ROOT / "channel-phase.json"
SEED = 193423
METHODS = ("paired", "reverse", "random")
PROMPTS = "604847b4b53c8f81b70a8ac444bc6f2aa9385a1120393c624d39e7fbc994d2bd"
TOKENS = "5352b9f0e2822a3890dd90b2f15504b29a56a1d48be7677dd1c385122354482a"


def key(layout, method):
    k = f"phase-{layout}-{method}"
    if k not in m.PHASE:
        raise ValueError("Unknown restoration")
    return k


def panels():
    cat = read(cards.e.SNAPSHOT)
    lessons = cards.lessons()
    parts = [cards.rows(x, cat) for x in lessons]
    for i, (q, *_) in enumerate(lessons):
        other = lessons[i ^ 1][0]
        if q["name"] != other["name"] or q["above"] == other["above"]:
            raise ValueError("Unpaired inequalities")
    batches = [
        [group[i] for group in parts[o : o + 12] for i in (5, 2, 6, 3, 4, 0, 7)]
        for o in (0, 12)
    ]
    if digest(batches) != PROMPTS:
        raise ValueError("Changed teacher examples")
    return batches


def reverse(encoded):
    """Swap WEB and verdict targets within one question and lookup history."""
    if len(encoded) % 7:
        raise ValueError("Partial history")
    order = (0, 1, 3, 2, 5, 4, 6)
    return [
        (x, encoded[i - i % 7 + order[i % 7]][1]) for i, (x, _) in enumerate(encoded)
    ]


@trained_order.source_snapshot()
def config():
    files = t.checked()["files"]
    before = read(t.DONE)
    panels()
    return {
        "version": 1,
        "seed": SEED,
        "batch": codes.BATCH,
        "prompts": PROMPTS,
        "tokens": TOKENS,
        "transfer": before["digest"],
        "layers": before["config"]["layers"],
        "parents": {
            k: files[k]
            for layout in t.TARGETS
            for k in (t.key(layout, "aligned"), t.key(layout, "norm"))
        },
    }


def choose(delta, gradients, seed):
    """Minimize loss on undoing a step. One restoration per magnitude quartet."""
    import torch

    if (
        delta.ndim != 1
        or len(delta) < 4
        or not delta.abs().min() > 0
        or len(gradients) != 2
        or any(g.shape != delta.shape for g in gradients)
        or not all(torch.isfinite(a).all() for a in (delta, *gradients))
    ):
        raise ValueError("Invalid transferred step")
    order = delta.abs().argsort(stable=True)[: len(delta) // 4 * 4].view(-1, 4)
    scores = [delta * g for g in gradients]
    columns = [s[order].argmax(1) for s in scores]
    columns.append(
        torch.randint(4, (len(order),), generator=torch.Generator().manual_seed(seed))
    )
    picked = {
        method: order[torch.arange(len(order)), col]
        for method, col in zip(METHODS, columns, strict=True)
    }
    stats = {
        "edits": len(delta),
        "undo": len(order),
        "effect": {
            method: float(scores[0][p].double().sum()) for method, p in picked.items()
        },
    }
    return picked, stats


def transplant(pos, reference, mask):
    """Exchange only the transferred down-projection's last-position contribution."""
    import torch
    import torch.nn.functional as F

    if mask not in (0, 1, 2) or len(pos[0]) % 4:
        raise ValueError("Invalid donor groups")

    def hook(module, args, out):
        old = F.linear(args[0], reference)[pos].float()
        effect = out[pos].float() - old
        donor = torch.arange(len(old), device=old.device) ^ mask
        result = out.clone()
        result[pos] = (old + effect[donor]).to(out.dtype)
        return result

    return hook


def batch(engine, rows):
    import torch

    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x, device="cuda") for x, _ in rows],
        batch_first=True,
        padding_value=engine.tok.pad_token_id,
    )
    return ids, (
        torch.arange(len(rows), device=ids.device),
        ids.new_tensor([len(x) - 1 for x, _ in rows]),
    )


def scan(engine, body, examples, groups, original):
    import torch

    payload = batch(engine, [v for i, v in enumerate(examples) if i % 7 in (2, 3)])
    pos = payload[1]
    cache, baseline = m.x.trace(body, payload)

    def gaps(hidden):
        logits = engine.model.lm_head(hidden).float()
        best = torch.stack([logits[:, sorted(g)].amax(1) for g in groups], 1)
        margin = best[:, 1] - best[:, [0, 2, 3]].amax(1)
        return (margin[::2] - margin[1::2]) / 2

    base = gaps(baseline)
    records = {}
    for i, weight in original.items():
        effects = []
        for mask in (0, 1, 2):
            handle = body.layers[i].mlp.down_proj.register_forward_hook(
                transplant(pos, weight, mask)
            )
            try:
                hidden = m.x.suffix(body, cache, pos, i)
                if mask == 0 and not torch.equal(hidden, baseline):
                    raise ValueError("Changed identity exchange")
                if (
                    mask == 1
                    and i == min(original)
                    and not torch.equal(hidden, m.x.forward(body, payload))
                ):
                    raise ValueError("Changed cached exchange")
                effects.append((base - gaps(hidden)).tolist())
            finally:
                handle.remove()
        records[str(i)] = effects[1:]
    if not torch.equal(baseline, m.x.forward(body, payload)):
        raise ValueError("Exchange rollback failed")
    return records


def measure(engine, body, examples, groups):
    import gain_routes

    winners = []
    for offset in range(0, len(examples), 12):
        h = m.x.forward(body, batch(engine, examples[offset : offset + 12]))
        winners.extend(engine.model.lm_head(h).argmax(1).tolist())
    correct = []
    for (_, target), winner in zip(examples, winners, strict=True):
        goal = gain_routes.action(target[0], groups)
        if goal == 4:
            raise ValueError("Unknown reference label")
        correct.append(gain_routes.action(winner, groups) == goal)
    return [sum(correct[i::7]) for i in range(7)]


def restore_steps(gg, body, layout, sites, grads, original, reader):
    import torch

    import bit_tensors
    import code_fit as codec

    parent = t.key(layout, "aligned")
    book = {v.name: v for v in reader.tensors}
    edits = {method: {} for method in METHODS}
    expected = {method: {} for method in METHODS}
    stats = {}
    for i in sites:
        tensor = book[m.f.o.names(i)[2]]
        orig = original[i]
        if tensor.tensor_type.name != "Q3_K" or orig.tensor_type.name != "Q3_K":
            raise ValueError("Unexpected projection format")

        def raw(v):
            return torch.from_numpy(v.data.reshape(m.f.HIDDEN, -1).copy())

        old, scale = codec.unpack(raw(orig))
        packed = raw(tensor)
        new, steps = codec.unpack(packed)
        live = body.layers[i].mlp.down_proj.weight
        if not torch.equal(scale, steps) or not torch.equal(
            (new * steps).to(live), live
        ):
            raise ValueError("Changed step or deployment")
        r, c = torch.where(new != old)
        d = (new[r, c] * steps[r, c]).bfloat16().float() - (
            old[r, c] * steps[r, c]
        ).bfloat16().float()
        values = [g[i][r.cuda(), c.cuda()].cpu() for g in grads]
        picked, stats[str(i)] = choose(d, values, SEED + i)
        for method, p in picked.items():
            proposal = new.clone()
            proposal[r[p], c[p]] = old[r[p], c[p]]
            changed = codec.repack(packed, proposal)
            actual, step = codec.unpack(changed)
            if (
                not torch.equal(proposal, actual)
                or not torch.equal(steps, step)
                or not torch.equal(codec.repack(changed, new), packed)
            ):
                raise ValueError("Failed code readback or rollback")
            edits[method][tensor.data_offset] = changed.numpy().tobytes()
            expected[method][i] = (proposal * steps).to(live)
    files = {}
    for method in METHODS:
        k = key(layout, method)
        sha = t.write_file(m.path(parent), m.path(k), edits.pop(method))
        reloaded = {v.name: v for v in gg.GGUFReader(str(m.path(k))).tensors}
        for i, w in expected[method].items():
            if not torch.equal(
                w, bit_tensors.decode(reloaded[m.f.o.names(i)[2]], "cuda")
            ):
                raise ValueError("Stored edit differs from intended intervention")
        files[k] = sha
        print("Reloaded", k, flush=True)
    return files, stats, expected


def experiment(engine, gg, cfg):
    import torch

    import action_bridge
    import bit_tensors
    import gain_routes
    import transfer

    tokens = action_bridge.token_ids(engine)
    groups = [tokens[name] for name in gain_routes.LABELS]
    examples = [
        [transfer.encode(engine.tok, item) for item in panel] for panel in panels()
    ]
    if digest(examples) != TOKENS:
        raise ValueError("Changed token boundaries")
    body = j.t.core.backbone_of(engine)
    norm = body.norm.weight
    keep = norm.clone()
    probe = batch(engine, examples[1][:12])
    initial = m.x.forward(body, probe)
    result = {"files": {}, "layouts": {}}
    sites = cfg["layers"]
    for layout in t.TARGETS:
        parent = t.key(layout, "aligned")
        reader = gg.GGUFReader(str(m.path(parent)))
        ctrl = gg.GGUFReader(str(m.path(t.key(layout, "norm"))))
        book = {v.name: v for v in ctrl.tensors}
        originals = {i: book[m.f.o.names(i)[2]] for i in sites}
        weights = {i: bit_tensors.decode(v, "cuda") for i, v in originals.items()}
        with j.t.rollback(engine):
            j.t.core.restore(engine, m.decode(gg, parent))
            try:
                norm.copy_(
                    torch.from_numpy(t.e.norm_tensor(reader).data.ravel().copy()).to(
                        norm
                    )
                )
                baseline = m.x.forward(body, probe)
                scans = [
                    scan(engine, body, panel, groups, weights) for panel in examples
                ]
                print("Exchanged", layout, flush=True)
                grads = [
                    codes.gradients(engine, rows, sites)
                    for rows in (examples[0], reverse(examples[0]))
                ]
                hashes, stats, edits = restore_steps(
                    gg, body, layout, sites, grads, originals, reader
                )
                counts = {parent: measure(engine, body, examples[1], groups)}
                for method, matrices in edits.items():
                    k = key(layout, method)
                    with codes.apply(body, matrices):
                        counts[k] = measure(engine, body, examples[1], groups)
                    if not torch.equal(m.x.forward(body, probe), baseline):
                        raise ValueError("Restoration rollback failed")
                    result["files"][k] = {**cfg["parents"][parent], "sha256": hashes[k]}
                result["layouts"][layout] = {
                    "scans": scans,
                    "stats": stats,
                    "counts": counts,
                }
                del grads, edits
            finally:
                norm.copy_(keep)
        if not torch.equal(initial, m.x.forward(body, probe)):
            raise ValueError("Intact rollback failed")
    return result


def validate(cfg, data):
    if set(data["files"]) != set(m.PHASE) or set(data["layouts"]) != set(t.TARGETS):
        raise ValueError("Incomplete experiment")
    hashes = {v["sha256"] for v in cfg["parents"].values()}
    sites = set(map(str, cfg["layers"]))
    for layout, trial in data["layouts"].items():
        parent = t.key(layout, "aligned")
        expected = cfg["parents"][parent]
        keys = {key(layout, method) for method in METHODS}
        for k in keys:
            info = data["files"][k]
            sha = info["sha256"]
            if (
                len(sha) != 64
                or sha in hashes
                or info != {**expected, "sha256": sha}
                or m.path(k).stat().st_size != info["bytes"]
            ):
                raise ValueError("Unexpected file or changed budget")
            hashes.add(sha)
        if set(trial["counts"]) != keys | {parent} or any(
            len(v) != 7 or any(type(n) != int or not 0 <= n <= 12 for n in v)
            for v in trial["counts"].values()
        ):
            raise ValueError("Invalid action counts")
        if len(trial["scans"]) != 2 or any(
            set(scan) != sites
            or any(
                len(pair) != 2
                or any(len(v) != 12 or not all(map(math.isfinite, v)) for v in pair)
                for pair in scan.values()
            )
            for scan in trial["scans"]
        ):
            raise ValueError("Invalid exchange")
        if set(trial["stats"]) != sites or any(
            not 0 < v["undo"] == v["edits"] // 4
            or set(v["effect"]) != set(METHODS)
            or not all(map(math.isfinite, v["effect"].values()))
            or max(v["effect"].values()) > v["effect"]["paired"] + 1e-10
            for v in trial["stats"].values()
        ):
            raise ValueError("Invalid restoration")


def checked():
    cfg = config()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed restoration experiment")
    validate(cfg, doc["data"])
    return doc["data"]


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = config()

    def verify():
        if any(m.checksum(m.path(k)) != v["sha256"] for k, v in cfg["parents"].items()):
            raise ValueError("Changed input deployment")

    verify()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg)
    verify()
    if config() != cfg:
        raise ValueError("Changed source during experiment")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def job():
    from campaign import Work

    return Work("channel-phase", DONE, ("./torch-run", "channel_phase.py"), (t.DONE,))


def transitions(panels, doc, wins):
    """Compare identical evidence histories reached without any intervention."""
    import evidence_choice as evidence

    paths = {name: set() for name in ("needs_more", "next_ok", "enough", "stop", "win")}
    for catalog, panel in panels.items():
        for q, rec in zip(panel, doc[catalog]["rows"], strict=True):
            if q["uid"] != rec["uid"]:
                raise ValueError("Changed episode order")
            if q["need"] == "read":
                continue
            required = [[k, evidence.keys(q)[k]] for k in evidence.NEEDS[q["need"]]]
            actual = [a[:2] for a in rec["actions"]]
            uid = catalog, q["name"], q["condition"], q["above"]
            if len(required) == 2 and actual[:1] == required[:1]:
                paths["needs_more"].add(uid)
                if actual[:2] == required:
                    paths["next_ok"].add(uid)
            if actual[: len(required)] == required:
                paths["enough"].add(uid)
                if len(actual) <= len(required):
                    raise ValueError("No response to evidence")
                if actual[len(required)][0] == "answer":
                    paths["stop"].add(uid)
                    if uid in wins:
                        paths["win"].add(uid)
    if paths["win"] != wins:
        raise ValueError("Success without the correct sequence")
    return paths


def matched_transitions(ref, trial):
    more = ref["needs_more"] & trial["needs_more"]
    enough = ref["enough"] & trial["enough"]
    return [
        len(more),
        *(len(more & d["next_ok"]) for d in (ref, trial)),
        len(enough),
        *(len(enough & d["stop"]) for d in (ref, trial)),
        *(len(enough & d["win"]) for d in (ref, trial)),
        len(trial["win"] - ref["win"] - enough),
        len(ref["win"] - trial["win"] - enough),
    ]


def path_report(panels, deployments, limit):
    rows = []
    for layout in t.TARGETS:
        ref = t.key(layout, "aligned")
        if ref not in deployments:
            continue

        def load(k):
            scores, doc = deployments[k]
            return transitions(panels, doc, t.combined(scores)[0])

        base = load(ref)
        for method in METHODS:
            k = key(layout, method)
            if k in deployments:
                rows.append(row(m.ALL[k], *matched_transitions(base, load(k))))
    if not rows:
        return []
    return [
        f"Each [restoration](reports/cognition.md#which-transferred-weights-help-the-student-stop-searching) is compared with its full transfer at {limit} tokens. More counts episodes where both obtained the same first record and needed a second. Next counts correct second calls. Enough counts episodes where both obtained all required evidence in order. Stop counts immediate answer attempts and Solved requires a correct supported answer. The last two columns count gains and losses outside Enough. The shared subsets depend on both models, so compare the unconditional totals too.",
        "",
        "| File | More | Next before | Next after | Enough | Stop before | Stop after | Solved before | Solved after | Other gains | Other losses |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def uncertainty(pair):
    """One exhibit supplies both comparisons. Keep its two differences together."""
    import random

    evidence, control = pair
    if len(evidence) != 12 or len(control) != 12:
        raise ValueError("Expected six exhibits with two comparisons each")
    changes = [a - b for a, b in zip(evidence, control, strict=True)]
    groups = [mean(changes[i : i + 2]) for i in range(0, len(changes), 2)]
    rng = random.Random(1211)
    simulated = sorted(sum(rng.choices(groups, k=6)) / 6 for _ in range(4000))
    return [f"{mean(groups):+.4f}", f"{simulated[100]:+.4f} to {simulated[-101]:+.4f}"]


def report():
    if not DONE.exists():
        return []
    scans, counts, estimates = [], [], []
    for layout, trial in checked()["layouts"].items():
        for i in sorted(trial["stats"], key=int):
            margins = [mean(v) for test in trial["scans"] for v in test[i]]
            scans.append(
                row(m.ALL[t.TARGETS[layout]], i, *(f"{v:+.4f}" for v in margins))
            )
            estimates.append(
                row(
                    m.ALL[t.TARGETS[layout]],
                    i,
                    *(z for test in trial["scans"] for z in uncertainty(test[i])),
                )
            )
        for k, v in trial["counts"].items():
            restored = (
                sum(s["undo"] for s in trial["stats"].values()) if k in m.PHASE else 0
            )
            counts.append(row(m.ALL[k], restored, *v, sum(v)))
    return [
        "### Which transferred weights help the student stop searching?",
        "",
        "The [exchange test](ACTIVATIONS.md#when-should-the-model-stop-searching) swaps just the contribution of transferred weights after a database response. Each entry is the drop in half the difference in WEB margin between wrong-month and correct-month evidence. Evidence swaps the month observation. Control swaps the comparison direction. Each split has six exhibits with two questions per exhibit.",
        "",
        "| Recipient | Layer | Fit evidence | Fit control | Check evidence | Check control |",
        "|---|---:|---:|---:|---:|---:|",
        *scans,
        "",
        "Subtract the control drop from the evidence drop within each case. Positive values indicate greater sensitivity to the observation. Each exploratory 95% interval resamples six exhibits 4,000 times, keeping both comparisons together. Scores are rounded after subtraction. These intervals do not correct for searching across layers.",
        "",
        "| Recipient | Layer | Fit difference | Fit interval | Check difference | Check interval |",
        "|---|---:|---:|---|---:|---|",
        *estimates,
        "",
        "The independent weight test restores one entry per quartet of similar changes. Each column counts correct first-token action classes on the check exhibits. Columns in each pair use the wrong month and correct month respectively. The required actions are FACT twice, WEB then a verdict after the database lookup, WEB then a verdict with the card supplied, and a verdict after both requests. These counts omit arguments and citations. Autonomous tests score complete replies separately.",
        "",
        "| File | Restored | Start /12 | Start /12 | Continue /12 | Stop /12 | Continue /12 | Stop /12 | Both /12 | Total /84 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *counts,
        "",
    ]


if __name__ == "__main__":
    run()
