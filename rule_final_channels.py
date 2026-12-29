"""Select packed last-layer groups that preserve tool switches across distractors."""

import math
import random
from itertools import combinations

import rule_handoff as h
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

q, m, r, b = h.q, h.m, h.r, h.b
ROOT = h.ROOT / "last"
DONE = ROOT / "screen.json"
PREFIXES = (0, 13, 25)
SEED = 914006
COUNT = 16
RIVALS = 8
BLOCK = 256
TOTAL = 33
LAYER = 25


def job():
    from campaign import Work

    return Work(
        "rule-final-channels",
        DONE,
        ("./torch-run", "rule_final_channels.py"),
        (h.DONE,),
    )


def config():
    return {
        "version": 1,
        "map": read(h.DONE)["digest"],
        "seed": SEED,
        "count": COUNT,
        "rivals": RIVALS,
        "depths": list(PREFIXES),
    }


def masks(removed, total=TOTAL, limit=3):
    import numpy as np

    if removed != sorted(set(removed)) or removed[-1] != total - 1 or removed[0] < 0:
        raise ValueError("Invalid starting set")
    live = [k for k in range(total) if k not in removed]
    candidates = removed[:-1]
    if limit < 0 or limit > min(len(live), len(candidates)):
        raise ValueError("Unavailable swap")
    base = np.ones(total, dtype=np.uint8)
    base[removed] = 0
    chunks = [base[None]]
    for n in range(1, limit + 1):
        drop = np.asarray(list(combinations(live, n)))
        add = np.asarray(list(combinations(candidates, n)))
        count = len(drop) * len(add)
        block = np.broadcast_to(base, (count, total)).copy()
        idx = np.arange(count)[:, None]
        block[idx, np.repeat(drop, len(add), axis=0)] = 0
        block[idx, np.tile(add, (len(drop), 1))] = 1
        chunks.append(block)
    return np.concatenate(chunks)


def score(rows):
    ok = [bool(x[2]) for x in rows]
    if len(rows) != 48:
        raise ValueError("Missing outcomes")
    return [
        sum(all(ok[i : i + w]) for i in range(0, len(ok), w)) for w in (4, 2, 1)
    ] + [sum(min(t[1] for t in rows[i : i + 4]) for i in range(0, len(ok), 4)) / 12]


def leading(gaps, count):
    """Lexicographic order, preserving mask order for exact ties."""
    import torch

    if gaps.ndim != 2 or gaps.shape[1] != 48 or not torch.isfinite(gaps).all():
        raise ValueError("Invalid margins")
    quads = gaps.view(len(gaps), 12, 4).amin(2)
    pairs = gaps.view(len(gaps), 24, 2).amin(2)
    priority = ((quads > 0).sum(1) * 25 + (pairs > 0).sum(1)) * 49 + (gaps > 0).sum(1)
    by_gap = quads.mean(1).argsort(descending=True, stable=True)
    return by_gap[priority[by_gap].argsort(descending=True, stable=True)[:count]]


def estimate(skip, x, z, gold, wide, weights, body, head):
    """Return bias and channel contributions to each target-minus-rival score."""
    import torch
    import torch.nn.functional as F

    gate, up, down = wide
    a, w = weights
    features = F.silu(F.linear(x, gate)) * F.linear(x, up)
    effective = down.float() + 2 * (w.float() @ a.float())
    pieces = torch.einsum(
        "ngd,hgd->ngh",
        features.float().view(len(x), TOTAL, BLOCK),
        effective.reshape(len(effective), TOTAL, BLOCK),
    )
    full = head(body.norm(skip + q.full_output(x, wide, weights))).float()
    extra = gold.new_tensor([m.c.FACT, m.c.WEB, 57445, 14089]).expand(len(x), -1)
    rivals = torch.cat([v.topk(RIVALS, 1).indices for v in (z, full)] + [extra], dim=1)
    rivals = torch.where(
        rivals == gold[:, None],
        torch.where(gold[:, None] == m.c.FACT, m.c.WEB, m.c.FACT),
        rivals,
    )
    residual = skip.float() + features.float() @ effective.T
    scale = (residual.square().mean(1) + body.norm.variance_epsilon).rsqrt()
    contrasts = (
        head.weight[gold, None].float() - head.weight[rivals].float()
    ) * body.norm.weight.float()
    contrasts = contrasts * scale[:, None, None]
    return (contrasts @ skip.float().unsqueeze(-1)).squeeze(
        -1
    ), contrasts @ pieces.transpose(1, 2)


def screen(bias, terms, pool):
    import torch

    matrix = terms.flatten(0, 1).T.contiguous()
    gaps = []
    for j in range(1, len(pool), 8192):
        mask = torch.as_tensor(
            pool[j : j + 8192], device=bias.device, dtype=terms.dtype
        )
        scores = (mask @ matrix).view(len(mask), *bias.shape) + bias
        gaps.append(scores.amin(-1))
    values = torch.cat(gaps)
    top = (leading(values, COUNT) + 1).tolist()
    sample = random.Random(SEED).sample(range(1, len(pool)), COUNT)
    return top, sample, int(((values > 0).view(len(values), 12, 4).all(2).sum(1)).max())


def readout(engine, hid, labels):
    z = engine.model.lm_head(hid).float()
    return h.f.metrics(z, labels, z[:, m.c.FACT] - z[:, m.c.WEB])


def pool_size(removed):
    return sum(
        math.comb(TOTAL - len(removed), n) * math.comb(len(removed) - 1, n)
        for n in range(4)
    )


def removal(removed, index):
    """Decode a mask without tensor libraries when validating published results."""
    from itertools import islice

    if index < 0:
        raise ValueError("Invalid mask")
    live = [i for i in range(TOTAL) if i not in removed]
    for n in range(4):
        copies = math.comb(len(removed) - 1, n)
        size = math.comb(len(live), n) * copies
        if index < size:
            i, j = divmod(index, copies)
            drop = next(islice(combinations(live, n), i, None))
            add = next(islice(combinations(removed[:-1], n), j, None))
            return sorted(set(removed).difference(add).union(drop))
        index -= size
    raise ValueError("Unknown mask")


def packed(engine, items):
    for i in range(0, len(items), m.BATCH):
        ids, (rows, cols, labels) = q.pack(engine, items[i : i + m.BATCH])
        if labels.tolist() != [m.c.FACT, m.c.WEB] * (m.BATCH // 2):
            raise ValueError("Incomplete evidence pair")
        yield ids, (rows, cols), labels


def collect(engine, items, original):
    import torch

    body = q.core.backbone_of(engine)
    end = body.layers[LAYER]
    head = engine.model.lm_head
    caches = []
    coefficients = []
    for ids, ix, labels in packed(engine, items):
        states = []

        def capture(module, args, states=states, ix=ix):
            states.append(args[0][ix])

        with (
            end.post_attention_layernorm.register_forward_pre_hook(capture),
            end.mlp.register_forward_pre_hook(capture),
        ):
            cache, hid = h.replay.trace(body, (ids, ix))
        skip, x = states
        coefficients.append(
            estimate(skip, x, head(hid).float(), labels, *original, body, head)
        )
        # Only the final layer is replayed. Release earlier hidden states.
        caches.append(([None] * LAYER + [cache[LAYER]], ix, labels))
    return caches, [torch.cat(t) for t in zip(*coefficients, strict=True)]


def projected(book, removed):
    final = b.slice_layer(*book[LAYER][0], removed, BLOCK)
    return [*book[:LAYER], {len(removed): final}]


def winner(exact, top):
    return max(top, key=lambda i: (score(exact[str(i)]), -i))


def choose(engine, items, book, layout, pool, reference):
    import numpy as np

    body = q.core.backbone_of(engine)
    with b.change(engine, book, layout):
        batches, coeff = collect(engine, items, book[LAYER][0])
    top, controls, best = screen(*coeff, pool)
    exact = {}
    for i in dict.fromkeys([0, *top, *controls]):
        removed = np.flatnonzero(pool[i] == 0).tolist()
        with b.change(engine, projected(book, removed), layout):
            rows = []
            for cache, ix, labels in batches:
                rows.extend(
                    readout(engine, h.replay.suffix(body, cache, ix, LAYER), labels)
                )
        exact[str(i)] = rows
    if exact["0"] != reference:
        raise ValueError("Cached reference differs from original map")
    win = winner(exact, top)
    return {
        "top": top,
        "controls": controls,
        "predicted": best,
        "exact": exact,
        "winner": win,
        "removed": np.flatnonzero(pool[win] == 0).tolist(),
    }


def evaluate(engine, items):
    body = q.core.backbone_of(engine)
    rows = []
    for ids, ix, labels in packed(engine, items):
        rows.extend(readout(engine, h.replay.forward(body, (ids, ix)), labels))
    return rows


def checked(path=None):
    doc = read(path or DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data) != set(map(str, PREFIXES))
    ):
        raise ValueError("Changed experiment")
    ref = h.checked()
    old = r.SOURCE.records()["plans"][LAYER]["18"]
    size = pool_size(old)
    for depth, v in data.items():
        top = v["top"]
        controls = v["controls"]
        exact = v["exact"]
        results = v["results"]
        if (
            len(top) != COUNT
            or len(set(top)) != COUNT
            or not all(0 < i < size for i in top)
            or controls != random.Random(SEED).sample(range(1, size), COUNT)
            or not 0 <= v["predicted"] <= 12
            or set(exact) != set(map(str, [0, *top, *controls]))
            or set(results) != set(h.PANELS)
        ):
            raise ValueError("Incomplete selection")
        for rows in [*exact.values(), *results.values()]:
            if len(rows) != 48 or not all(
                len(t) == 3
                and all(map(math.isfinite, t))
                and t[2] in (0, 1)
                and (t[1] == 0 or (t[1] > 0) == bool(t[2]))
                for t in rows
            ):
                raise ValueError("Invalid score")
        win = winner(exact, top)
        if (
            exact["0"] != ref["Select"][depth]["Prefix"]
            or v["winner"] != win
            or v["removed"] != removal(old, win)
            or results["Select"] != exact[str(win)]
        ):
            raise ValueError("Unverified channel choice")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    source = r.SOURCE.checked()
    cut = h.drops(source)
    ref = h.checked()
    old = source["plans"][LAYER]["18"]
    pool = masks(old)
    if (
        len(pool) != pool_size(old)
        or not (pool.sum(1) == 15).all()
        or pool[:, -1].any()
    ):
        raise ValueError("Invalid candidate pool")
    gg = q.m.base.tensors.library()
    src, _ = q.m.layer_trial.file_info(r.a.MODEL)
    sha = m.narrow.config()["parent"]
    engine, _ = q.m.load_deployed(gg, q.m.base.decode(gg, src, sha))
    before = q.m.base.fingerprint(engine.model)
    data = {}
    with torch.no_grad():
        panels = h.inputs(engine.tok)
        book = h.copies(engine, gg, source)
        for n in PREFIXES:
            key = str(n)
            v = choose(
                engine,
                panels["Select"],
                book,
                h.join(cut, n, True),
                pool,
                ref["Select"][key]["Prefix"],
            )
            data[key] = v
            print(
                "Selected",
                n,
                len(pool),
                score(v["exact"][str(v["winner"])]),
                flush=True,
            )
        for n in PREFIXES:
            v = data[str(n)]
            with b.change(engine, projected(book, v["removed"]), h.join(cut, n, True)):
                v["results"] = {k: evaluate(engine, x) for k, x in panels.items()}
            with b.change(engine, book, h.join(cut, n, True)):
                for k, x in panels.items():
                    if evaluate(engine, x) != ref[k][str(n)]["Prefix"]:
                        raise ValueError("Original layout failed rollback")
            print("Verified forward and rollback", n, flush=True)
    if (
        q.m.base.fingerprint(engine.model) != before
        or checksum(src) != sha
        or cfg != config()
    ):
        raise ValueError("Original changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified final groups", flush=True)


def report():
    if not DONE.is_file():
        return []
    from followups import row
    from rule_handoff_report import breakdown, hits

    data = checked()
    ref = h.checked()
    old = r.SOURCE.records()["plans"][LAYER]["18"]
    leaders = []
    tests = []
    for n in PREFIXES:
        k = str(n)
        v = data[k]
        exact = v["exact"]
        win = v["winner"]
        control = winner(exact, v["controls"])
        leaders.append(
            row(
                n,
                len(set(old) - set(v["removed"])),
                v["predicted"],
                v["top"].index(win) + 1,
                *score(exact[str(win)])[:3],
                *score(exact[str(control)])[:3],
            )
        )
        for label, entries in ref.items():
            previous = entries[k]["Prefix"]
            wide = hits(entries["0"]["Tail"])
            after = v["results"][label]
            changes = hits(after)
            original = hits(previous)
            tests.append(
                row(
                    label,
                    n,
                    *breakdown(previous),
                    *breakdown(after),
                    len(changes - original),
                    len(original - changes),
                    len(changes & wide),
                    len(wide - changes),
                )
            )
    return [
        "### Can final channel exchanges preserve both switches?",
        "",
        f"The [selection protocol](ACTIVATIONS.md#can-a-different-set-of-final-channels-preserve-both-evidence-conditions) considered {pool_size(old):,} arrangements including the starting layout. Each kept 15 groups. Depth counts the wider layers at the start of the model. The 25-layer case serves as a control.",
        "",
        f"Predicted counts decisions correct in four displays for the leading estimate. Rank gives the position of the eventual winner in the shortlist. We measured the best of {COUNT} shortlisted edits and the best of {COUNT} seeded controls on Select with the complete vocabulary. Four, Pairs and Openings have denominators of 12, 24 and 48.",
        "",
        "| Depth | Exchanged | Predicted | Rank | Four | Pairs | Openings | Control four | Control pairs | Control openings |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *leaders,
        "",
        "For each unchanged and edited layout, Empty and Other count paired tool switches without and with an unrelated measurement. Four requires both switches on the same decision. Gained and Lost count pairs relative to the unchanged layout. Shared and Missing refer to the wider student's correct pairs. Check and Reworded use the same decisions. All measurements use first tokens. These prompts contributed to the earlier boundary analysis.",
        "",
        "| Sample | Depth | Original empty | Other | Four | Edited empty | Other | Four | Gained | Lost | Shared | Missing |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tests,
        "",
    ]


if __name__ == "__main__":
    run()
