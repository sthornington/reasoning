"""Restore actual channels, one layer at a time, to localize evidence loss."""

import math
import random
from statistics import mean

import residual_lora as r
from inquiry import write
from skills_probe import digest
from width_study import read

base, b = r.base, r.b
DONE = r.ROOT / "omission.json"
SEED = 591397
N = 4
SPLITS = ("Parcels", "Assignments")
LABELS = ("YES", "NO", "UNKNOWN")
SYSTEM = "Use the register only. Say YES or NO if the relevant entry is present. If the requested entry is missing, say UNKNOWN. Reply in one word."
ARMS = ("Intact", "Cut", "Top four", "Bottom four", "Random four", "Remove top four")


def panel(split):
    if split not in SPLITS:
        raise ValueError("Unexpected split")
    first = split == SPLITS[0]
    rng = random.Random(SEED + int(first))
    names = rng.sample(range(120, 975), 36)
    values = (
        ("green", "blue", "yellow", "black", "white", "pink")
        if first
        else ("Berlin", "Rome", "Oslo", "Lima", "Tokyo", "Denver")
    )
    rows = []
    for i in range(12):
        main, other, replacement = names[3 * i : 3 * i + 3]
        target, distractor = rng.sample(values, 2)
        for positive in (True, False):
            claim = target if positive else distractor
            question = (
                f"Is parcel {main} {claim}?"
                if first
                else f"Has worker {main} been assigned to {claim}?"
            )
            for j, (a, c) in enumerate(
                ((main, other), (replacement, other), (main, replacement))
            ):
                reg = (
                    [f"Parcel {a} is {target}.", f"Parcel {c} is {distractor}."]
                    if first
                    else [
                        f"Worker {a} goes to {target}.",
                        f"Worker {c} goes to {distractor}.",
                    ]
                )
                if i % 2:
                    reg.reverse()
                rows.append(
                    (
                        SYSTEM,
                        "\n".join([*reg, question]),
                        2 if j == 1 else int(not positive),
                    )
                )
    if len({q[1] for q in rows}) != 72:
        raise ValueError("Repeated condition")
    return rows + [
        ("Repeat the supplied word exactly.", label, i)
        for i, label in enumerate(LABELS)
    ]


def spec():
    cfg = b.checked(r.SOURCE)
    return {
        "version": 1,
        "base": cfg["source"],
        "intact": cfg["parent"],
        "cut": cfg["sha256"],
        "inputs": digest([panel(k) for k in SPLITS]),
        "layers": N,
        "seed": SEED,
    }


def make_batch(tok, split):
    import torch

    rows = panel(split)
    seq = base.s.e.pr.tokenize(tok, [x[:2] for x in rows])["direct"]
    if any(len({len(z) for z in seq[i : i + 3]}) != 1 for i in range(0, 72, 3)):
        raise ValueError("Token lengths differ within a matched triple")
    ends = torch.tensor([len(ids) - 1 for ids in seq], device="cuda")
    return (
        torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(ids, device="cuda") for ids in seq],
            batch_first=True,
            padding_value=tok.pad_token_id,
        ),
        ends,
    )


def tokens(tok):
    ids = [tok.encode(" " + label, add_special_tokens=False) for label in LABELS]
    if any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != 3:
        raise ValueError("Expected one token per label")
    return [row[0] for row in ids]


def measure(out, ids):
    import torch

    logits = out[:, ids].float()
    margin = (logits[:, 2] - logits[:, :2].logsumexp(1))[:72].reshape(12, 2, 3)
    contrast = (margin[:, :, 1] - margin[:, :, 2]).mean(1)
    hits = out.argmax(1)[:, None] == out.new_tensor(ids, dtype=torch.long)[None, :]
    idx = hits[:72].reshape(12, 2, 3, 3)
    correct = torch.stack([idx[:, 0, :, 0], idx[:, 1, :, 1]], dim=1)
    known = correct[:, :, [0, 2]]
    absent = idx[:, :, 1, 2]
    return {
        "contrast": contrast.tolist(),
        "known": int(known.sum()),
        "missing": int(absent.sum()),
        "extra": int(idx[:, :, [0, 2], 2].sum()),
        "groups": int((known.flatten(1).all(1) & absent.all(1)).sum()),
        "copy": int(hits[-3:].diagonal().sum()),
    }


def choose(single):
    if len(single) != b.f.N:
        raise ValueError("Unmatched layer list")
    order = sorted(range(len(single)), key=lambda i: -mean(single[i]["contrast"]))
    top = sorted(order[:N])
    return dict(
        zip(
            ARMS,
            (
                list(range(len(single))),
                [],
                top,
                sorted(order[-N:]),
                sorted(random.Random(SEED).sample(range(len(single)), N)),
                [i for i in range(len(single)) if i not in top],
            ),
            strict=True,
        )
    )


def analyze(engine, g, cfg):
    import torch

    indices = base.coordinates(read(b.DONE)["records"], r.SOURCE, "cuda")
    base.parent(engine, base.decode(g, b.o.path(b.SOURCE), cfg["intact"]))
    full = base.core.remember(engine)
    narrow = base.condensed(
        engine, base.decode(g, b.path(r.SOURCE), cfg["cut"]), indices
    )
    ids = tokens(engine.tok)

    def probe(batch, keep):
        try:
            base.core.restore(
                engine, [w if i in keep else narrow[i] for i, w in enumerate(full)]
            )
            return base.s.last(engine, batch)
        finally:
            base.core.restore(engine, full)

    single = []
    by_split = {}
    for split in SPLITS:
        batch = make_batch(engine.tok, split)
        intact = base.s.last(engine, batch)
        if split == SPLITS[0]:
            for i in range(b.f.N):
                single.append(measure(probe(batch, [i]), ids))
                print("Restored", i, round(mean(single[-1]["contrast"]), 3), flush=True)
            choices = choose(single)
        data = {}
        for key, keep in choices.items():
            physical = probe(batch, keep)
            with base.mask(engine, indices, [i for i in range(b.f.N) if i not in keep]):
                masked = base.s.last(engine, batch)
            if not torch.equal(physical, masked) or not torch.equal(
                base.s.last(engine, batch), intact
            ):
                raise ValueError("Activation intervention or rollback mismatch")
            data[key] = measure(physical, ids)
        by_split[split] = data
        print(split, [v["missing"] for v in data.values()], flush=True)
    return {"single": single, "plans": choices, "panels": by_split}


def validate(data):
    if data["plans"] != choose(data["single"]) or set(data["panels"]) != set(SPLITS):
        raise ValueError("Changed plans")
    entries = list(data["single"])
    for split in SPLITS:
        if set(data["panels"][split]) != set(ARMS):
            raise ValueError("Missing repair")
        entries.extend(data["panels"][split].values())
    for item in entries:
        if (
            len(item["contrast"]) != 12
            or not all(map(math.isfinite, item["contrast"]))
            or not 0 <= item["known"] <= 48 - item["extra"] <= 48
            or not 0 <= item["missing"] <= 24
            or not 0 <= item["groups"] <= min(item["known"] // 4, item["missing"] // 2)
            or not 0 <= item["copy"] <= 3
        ):
            raise ValueError("Invalid probe counts")


def run():
    import torch

    cfg = spec()
    engine, fp = base.load_checked(b.o.t.SOURCE)
    if fp != cfg["base"]:
        raise ValueError("Changed base")
    native = base.host_snapshot(engine.model)
    with torch.inference_mode():
        try:
            data = analyze(engine, base.tensors.library(), cfg)
        finally:
            for name, w in engine.model.named_parameters():
                w.copy_(native[name])
    if base.fingerprint(engine.model) != fp:
        raise ValueError("Original weights changed")
    validate(data)
    write(DONE, {"spec": cfg, "data": data, "digest": digest(data)})


def checked():
    doc = read(DONE)
    if spec() != doc["spec"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed study")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work("omission-map", DONE, ("./torch-run", "omission_map.py"), (r.DONE,))


def report():
    from followups import row

    if not DONE.exists():
        return []
    data = checked()
    lines = [
        "## Can restoring four layers help recognize missing evidence?",
        "",
        "The [layer intervention](ACTIVATIONS.md#which-missing-channels-support-recognizing-absent-evidence) selects layers on parcel questions and tests the same choices on new assignments. The contrast is the shift in the log odds of UNKNOWN versus YES and NO between a missing entry and an irrelevant change. Count top tokens with the expected leading space, extra abstentions on answerable questions, groups of six correct tokens and three copying controls. These probes change internal weights temporarily. They do not measure complete generated answers or file size.",
        "",
        "| Split | Intervention | Contrast | Known /48 | Absent /24 | Extra /48 | Groups /12 | Copy /3 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        for arm in ARMS:
            item = data["panels"][split][arm]
            lines.append(
                row(
                    split,
                    arm,
                    f"{mean(item['contrast']):+.3f}",
                    *(item[m] for m in ("known", "missing", "extra", "groups", "copy")),
                )
            )
    lines.extend(
        [
            "",
            "Layers are numbered from zero. The table below uses only the selection data. Each intervention restores one full feed-forward layer in the 2.69B cut.",
            "",
            "| Layer | Change in contrast | Known /48 | Absent /24 | Extra /48 | Groups /12 | Selected in |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    base_score = mean(data["panels"][SPLITS[0]]["Cut"]["contrast"])
    for i, item in enumerate(data["single"]):
        selected = ", ".join(k for k in ARMS[2:5] if i in data["plans"][k])
        lines.append(
            row(
                i,
                f"{mean(item['contrast']) - base_score:+.3f}",
                *(item[m] for m in ("known", "missing", "extra", "groups")),
                selected or "–",
            )
        )
    return [*lines, ""]


if __name__ == "__main__":
    if not DONE.exists():
        run()
    checked()
