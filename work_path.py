"""Trace how attention and feed-forward outputs carry generated text into a digit."""

import math
import re
from contextlib import contextmanager

import drift_fit as d
import trace_width as w
from capped_answers import END
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import write
from rolling_tasks import KINDS, panel
from route_transfer import load_checked
from skills_probe import digest
from width_study import read

SEEDS = (896311, 896312)
DOMAINS = ("balance", "grid")
N = 384
MODELS = {"parent": w.PARENT, "base": d.SOURCE, **{k: d.name(k) for k in d.ARMS}}
LABELS = {"parent": "3.22B", "base": "1.96B mixed", **d.ARMS}
SITES = {
    f"{region} {part}": (blocks, part)
    for region, blocks in w.BLOCKS.items()
    for part in ("attention", "mlp")
}
DEST = w.BASE / "work-path.json"


def tasks(seed):
    raw = panel(seed, "eval", dict.fromkeys(KINDS, 4))
    items = []
    for k in DOMAINS:
        pairs = [
            (a, b)
            for a, b in zip(raw[::2], raw[1::2], strict=True)
            if a.domain == k
            and a.answer.isdecimal()
            and b.answer.isdecimal()
            and len(a.answer) >= 2
            and a.answer[:-1] == b.answer[:-1]
            and a.answer != b.answer
        ]
        if len(pairs) < 12:
            raise ValueError("Need twelve pairs per skill")
        items.extend(q for pair in pairs[:12] for q in pair)
    return items


def spec():
    for k in d.ARMS:
        d.validate(k)
    info = d.spec()
    return {
        "version": 1,
        "models": {
            "parent": info["reference"],
            "base": info["source"],
            **{k: read(d.done(k))["model"] for k in d.ARMS},
        },
        "cases": [digest(tasks(seed)) for seed in SEEDS],
        "limit": N,
        "sites": list(SITES),
        "suffix": END,
    }


def contains(text, answer):
    # A number at the truncation boundary might still gain digits. Exclude it.
    return bool(re.search(r"(?<![0-9-])" + re.escape(answer) + r"(?=[^0-9])", text))


def trials(parent, seed):
    qs = tasks(seed)
    samples = [
        (x, y)
        for p, g in w.generate(parent, "path", items=qs, limit=N)
        for x, y in zip(p, g, strict=True)
    ]
    tok = parent.tok
    rows = []
    for skill in DOMAINS:
        first = [
            i
            for i in range(0, len(qs), 2)
            if qs[i].domain == skill
            and len(samples[i][1]) == len(samples[i + 1][1]) == N
        ]
        if len(first) < 2:
            raise ValueError("Insufficient open pairs")
        for j, i in enumerate(first):
            for side in (0, 1):
                a = i + side
                b = i + (1 - side)
                c = first[(j + 1) % len(first)] + side
                x, y = samples[a]
                answers = [
                    tok.encode(qs[k].answer, add_special_tokens=False) for k in (a, b)
                ]
                own, alt = answers
                if not own[:-1] or own[:-1] != alt[:-1] or own[-1] == alt[-1]:
                    raise ValueError("Unexpected digit segmentation")
                text = tok.decode(y, skip_special_tokens=False)
                suffix = END + own[:-1]
                rows.append(
                    (
                        skill,
                        contains(text, qs[a].answer),
                        [x + samples[t][1] + suffix for t in (a, b, c)],
                        len(suffix),
                        own[-1],
                        alt[-1],
                    )
                )
    return rows


def batches(rows, pad, device="cuda"):
    import torch

    # Store tensor positions only for the small response window.
    for i in range(0, len(rows), 6):
        group = rows[i : i + 6]
        seqs = [s for r in group for s in r[2]]
        width = max(map(len, seqs))
        coords = []
        for j, (_, _, inputs, k, _, _) in enumerate(group):
            if len(inputs) != 3 or len({len(q) for q in inputs}) != 1:
                raise ValueError("Unmatched position count")
            for pos in range(len(inputs[0]) - k, len(inputs[0])):
                coords.append((3 * j, pos))
        yield {
            "ids": torch.tensor(
                [s + [pad] * (width - len(s)) for s in seqs], device=device
            ),
            "last": torch.tensor([len(s) - 1 for s in seqs], device=device),
            "coordinates": torch.tensor(coords, device=device).T,
            "letters": torch.tensor(
                [[r[4], r[5]] for r in group for _ in range(3)], device=device
            ),
        }


@contextmanager
def exchange(engine, batch, site):
    handles = []
    recipient, pos = batch["coordinates"]
    blocks, part = SITES[site]

    def substitute(module, args, output):
        changed = output.clone()
        changed[recipient, pos] = output[recipient + 1, pos]
        return changed

    try:
        for i in blocks:
            layer = layers_of(engine)[i]
            module = layer.mlp.down_proj if part == "mlp" else layer.self_attn.o_proj
            handles.append(module.register_forward_hook(substitute))
        yield
    finally:
        for h in handles:
            h.remove()


def margins(engine, batch):
    import torch

    h = backbone_of(engine)(input_ids=batch["ids"], use_cache=False).last_hidden_state
    last = h[torch.arange(len(h), device=h.device), batch["last"]]
    logits = engine.model.lm_head(last).float().gather(1, batch["letters"])
    return (logits[:, 0] - logits[:, 1]).reshape(-1, 3)


def measure(engine, panels):
    import torch

    results = []
    for tests in panels:
        panel = []
        for batch in tests:
            baseline = margins(engine, batch)
            shifts = {}
            for site in SITES:
                with exchange(engine, batch, site):
                    patched = margins(engine, batch)
                if not torch.equal(baseline[:, 1:], patched[:, 1:]):
                    raise ValueError("Changed control logits")
                shifts[site] = (baseline[:, 0] - patched[:, 0]).tolist()
            if not torch.equal(baseline, margins(engine, batch)):
                raise ValueError("Failed activation rollback")
            for i, (own, mate, other) in enumerate(baseline.tolist()):
                panel.append([own, mate, other, *[v[i] for v in shifts.values()]])
        results.append(panel)
    return results


def validate(data):
    record = data["experiment"]
    if (
        data["digest"] != digest(record)
        or record["spec"] != spec()
        or set(record["effects"]) != set(MODELS)
        or len(record["panels"]) != 2
    ):
        raise ValueError("Changed work map")
    for i, entries in enumerate(record["panels"]):
        for k in DOMAINS:
            count = sum(e[0] == k for e in entries)
            if not 4 <= count <= 24 or count % 2:
                raise ValueError("Invalid paired count")
        for a, b in zip(entries[::2], entries[1::2], strict=True):
            if (
                a[0] not in DOMAINS
                or a[0] != b[0]
                or any(type(r[1]) is not bool for r in (a, b))
            ):
                raise ValueError("Mismatched profiles")
        for panels in record["effects"].values():
            if (
                len(panels) != 2
                or len(entries) != len(panels[i])
                or any(
                    len(row) != 3 + len(SITES) or not all(math.isfinite(x) for x in row)
                    for row in panels[i]
                )
            ):
                raise ValueError("Bad margin panel")
    return record


def run():
    import torch

    info = spec()
    record = {"spec": info, "panels": [], "effects": {}}
    tests = []
    with torch.inference_mode():
        for role, name in MODELS.items():
            engine, fp = load_checked(name)
            if fp != info["models"][role]:
                raise ValueError("Wrong intervention source")
            if role == "parent":
                for seed in SEEDS:
                    items = trials(engine, seed)
                    record["panels"].append([[r[0], r[1]] for r in items])
                    tests.append(list(batches(items, engine.tok.pad_token_id)))
                    del items
            record["effects"][role] = measure(engine, tests)
            if fingerprint(engine.model) != fp:
                raise ValueError("Changed weights")
            del engine
            print("Verified", role, flush=True)
    data = {"experiment": record, "digest": digest(record)}
    validate(data)
    write(DEST, data)


def job():
    from campaign import Work

    return Work(
        "work-path",
        DEST,
        ("./torch-run", "work_path.py"),
        tuple(d.done(k) for k in d.ARMS),
    )


if __name__ == "__main__":
    run()
