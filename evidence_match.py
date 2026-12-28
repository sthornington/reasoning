"""Separate record matching from name and measurement effects in an exported file."""

import math
from statistics import mean

import capacity_prefix as prefix
from inquiry import write
from skills_probe import digest
from width_study import read

b, m, t, x = prefix.base, prefix.m, prefix.t, prefix.x
SOURCE = prefix.FULL
QUADS, COUNT = 12, 96
MAP = m.ROOT / "match-map.json"
TARGETS = ("Answer", "WEB", "FACT", "After WEB", "Logic", "Letters")
# Layout within a quartet is AA, AB, BA, BB in requested-name, observed-month order.
FLIPS = {"name": 2, "record": 1, "both": 3}


def make_group(examples, puzzles, cat, e):
    """Use the complete card and the real observation without modifying either."""
    if len(examples) != 12 or len(puzzles) != 24:
        raise ValueError("Expected six exhibits and twelve paired puzzle families")
    crossed, missing, post = [], [], []
    for i in range(6):
        for direction in range(2):
            pair = [examples[2 * j + direction] for j in (i, (i + 1) % 6)]
            a, other = [ex[0] for ex in pair]
            if (
                a["name"] == other["name"]
                or a["month"] == other["month"]
                or a["above"] != other["above"]
                or a["q"].replace(a["name"], other["name"]) != other["q"]
            ):
                raise ValueError("Not a matched name change")
            cards = [e.source_text(cat, "facts", ex[0]["name"]) for ex in pair]
            records = [e.source_text(cat, "web", ex[0]["month"]) for ex in pair]

            def reply(q, evidence, history, command):
                body = "\n".join([q["q"], *evidence])
                system, user = e.prompt({**q, "q": body, "need": "both"}, history, cat)
                return {"system": system, "user": user, "gold": command}

            for j, (q, _, _, commands) in enumerate(pair):
                for k, record in enumerate(records):
                    crossed.append(
                        reply(q, [*cards, record], [], commands[2 if j == k else 1])
                    )
            absent = examples[2 * ((i + 3) % 6) + direction]
            missing.append(reply(absent[0], cards, [], absent[3][0]))
            post.append(reply(a, cards, [("web", a["month"])], pair[0][3][2]))
    return crossed + missing + post + puzzles


def examples():
    import card_order_fit as cards

    catalog = read(cards.e.SNAPSHOT)
    raw = cards.lessons()
    original = prefix.lessons.examples()
    if digest(original) != prefix.lessons.LESSONS:
        raise ValueError("Changed parent lessons")
    out = [
        make_group(raw[12 * i : 12 * i + 12], original[i][-24:], catalog, cards.e)
        for i in (0, 1)
    ]
    if (
        any(len(rows) != COUNT for rows in out)
        or len({r["user"] for rows in out for r in rows}) != 2 * COUNT
    ):
        raise ValueError("Repeated prompts")
    return out


PROMPTS = "c72c78ad0f6c084c87cfd357068cc188ef26971e9f8e4b792af7b32a2510347a"
TOKENS = "76569a66a0f4239f1d0f6c502600d4d647288e9a839e4511e382f28e02139086"
WEB, YES, NO = 1488, 57445, 14089
MODES = ("selected", "quiet")


def config():
    if digest(examples()) != PROMPTS:
        raise ValueError("Changed exhibit panel")
    return {
        "version": 1,
        "source": prefix.checked()["files"][SOURCE],
        "examples": PROMPTS,
        "tokens": TOKENS,
        "ranges": [list(v) for v in x.RANGES],
        "actions": [WEB, YES, NO],
    }


def encoded(tok):
    import transfer

    groups = [[transfer.encode(tok, r) for r in group] for group in examples()]
    if digest(groups) != TOKENS:
        raise ValueError("Changed student tokenization")
    return groups


def gap(values):
    """The relative log probability of requesting the web versus either verdict."""
    import torch

    return values[..., 0].float() - torch.logsumexp(values[..., 1:].float(), dim=-1)


def contrast(gaps):
    cells = gaps.reshape(-1, 4)
    return (cells[:, 1] + cells[:, 2] - cells[:, 0] - cells[:, 3]) / 4


def exchange(pos, kind):
    mask = FLIPS[kind]

    def hook(module, args, out):
        import torch

        a = out[pos]
        if len(a) % 4:
            raise ValueError("Incomplete crossing")
        swap = torch.arange(len(a), device=a.device) ^ mask
        result = out.clone()
        result[pos] = a.index_select(0, swap)
        return result

    return hook


def batch(rows, pad, device):
    import torch

    prompts = [torch.tensor(tokens, device=device) for tokens, _ in rows[: 4 * QUADS]]
    ids = torch.nn.utils.rnn.pad_sequence(prompts, batch_first=True, padding_value=pad)
    pos = (
        torch.arange(len(prompts), device=device),
        ids.new_tensor([len(seq) - 1 for seq in prompts]),
    )
    return ids, pos


def measure(engine, hidden):
    import torch.nn.functional as F

    head = engine.model.lm_head
    if head.bias is not None:
        raise ValueError("Unexpected action bias")
    weights = head.weight[[WEB, YES, NO]]
    return contrast(gap(F.linear(hidden.float(), weights.float()))).tolist()


def scan(engine, inputs, sites):
    import torch

    body = t.core.backbone_of(engine)
    cache, baseline = x.trace(body, inputs)
    pos = inputs[1]
    if not torch.equal(baseline, x.suffix(body, cache, pos, 0)):
        raise ValueError("Cached pass disagrees with direct computation")
    data = {}
    for site in sites:
        results = {}
        for kind in FLIPS:
            handle = body.layers[site].mlp.register_forward_hook(exchange(pos, kind))
            try:
                hidden = x.suffix(body, cache, pos, site)
                if site == sites[0] and not torch.equal(
                    hidden, x.forward(body, inputs)
                ):
                    raise ValueError("Incorrect cache replay")
                results[kind] = measure(engine, hidden)
            finally:
                handle.remove()
        data[str(site)] = results
        print("Matched site", site, flush=True)
    if not torch.equal(baseline, x.forward(body, inputs)):
        raise ValueError("Exchange rollback failed")
    return {"baseline": measure(engine, baseline), "layers": data}


def effects(record):
    return [
        [a - z for a, z in zip(record["both"], record[k], strict=True)]
        for k in ("name", "record")
    ]


def select(scan_result, ranges=x.RANGES):
    scores = {
        int(k): list(map(mean, effects(v))) for k, v in scan_result["layers"].items()
    }
    selected, quiet = [], []
    for lo, hi in ranges:
        pick = max(range(lo, hi), key=lambda i: min(scores[i]))
        selected.append(pick)
        quiet.append(
            min(
                (i for i in range(lo, hi) if i != pick),
                key=lambda i: max(map(abs, scores[i])),
            )
        )
    return dict(zip(MODES, (selected, quiet), strict=True))


def validate(data):
    if set(data["fit"]["layers"]) != set(map(str, range(m.COUNT))) or data[
        "sites"
    ] != select(data["fit"]):
        raise ValueError("Changed selection")
    if set(data["check"]["layers"]) != {
        str(i) for sites in data["sites"].values() for i in sites
    }:
        raise ValueError("Wrong held layers")
    for split in ("fit", "check"):
        panel = data[split]
        if any(set(v) != set(FLIPS) for v in panel["layers"].values()):
            raise ValueError("Missing exchange")
        for seq in [
            panel["baseline"],
            *(z for v in panel["layers"].values() for z in v.values()),
        ]:
            if len(seq) != QUADS or not all(math.isfinite(v) for v in seq):
                raise ValueError("Incomplete contrast")


def checked():
    doc = read(MAP)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed map")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "match-sites",
        MAP,
        ("./torch-run", "evidence_match.py"),
        (prefix.DONE, m.ROOT / SOURCE / "direct.json"),
    )


def run():
    import torch

    import card_focus

    cfg = config()
    torch.set_num_threads(2)
    if m.checksum(m.path(SOURCE)) != cfg["source"]["sha256"]:
        raise ValueError("Wrong file")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        fit, check = [
            batch(rows, engine.tok.pad_token_id, "cuda") for rows in encoded(engine.tok)
        ]
        body = t.core.backbone_of(engine)
        parent = x.forward(body, fit)
        with t.rollback(engine):
            t.core.restore(engine, m.decode(gg, SOURCE))
            discovery = scan(engine, fit, list(range(m.COUNT)))
            sites = select(discovery)
            held = scan(engine, check, sorted(sites["selected"] + sites["quiet"]))
        if not torch.equal(parent, x.forward(body, fit)):
            raise ValueError("Parent rollback failed")
    if cfg != config() or m.checksum(m.path(SOURCE)) != cfg["source"]["sha256"]:
        raise ValueError("Changed study")
    data = {"fit": discovery, "check": held, "sites": sites}
    validate(data)
    write(MAP, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
