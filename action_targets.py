"""Matched and pooled command distributions for the same first-turn evidence."""

import math

from skills_probe import digest
from width_study import read

GUIDES = {
    "14B-matched": ("dense", "statefit", "statecontrol"),
    "14B-pooled": ("dense", "poolfit", "poolcontrol"),
    "8B-matched": ("middle", "estatefit", "estatecontrol"),
    "8B-pooled": ("middle", "epoolfit", "epoolcontrol"),
    "14B-contrast": ("dense", "focusfit", "focuscontrol"),
    "8B-contrast": ("middle", "efocusfit", "efocuscontrol"),
}


def examples():
    import card_order_fit as a

    catalog = read(a.e.SNAPSHOT)
    groups = [a.rows(x, catalog) for x in a.lessons()]
    rows = [group[j] for j in (0, 2, 4) for group in groups]
    if len(rows) != 72 or len({q["user"] for q in rows}) != 72:
        raise ValueError("Expected 24 distinct evidence triples")
    for i, q in enumerate(rows):
        if q["gold"].split()[0] not in (("YES", "NO"), ("FACT",), ("WEB",))[i // 24]:
            raise ValueError("Unexpected demonstration action")
    return rows


def metadata(guide):
    if guide not in GUIDES:
        return {}
    return {"evidence": digest(examples()), "assignment": guide.split("-")[1]}


def prepare(tok, batch):
    import torch

    import portable_reasoning as p
    import transfer

    rows = examples()
    cmd = [transfer.encode(tok, q) for q in rows]
    prefix = p.tokenize(tok, [(q["system"], q["user"]) for q in rows])["direct"]
    if [v[0] for v in cmd] != prefix:
        raise ValueError("Different command template")
    tokens = [v[1][0] for v in cmd]
    if (
        len(set(tokens)) != 4
        or len(set(tokens[:24])) != 2
        or any(len(set(tokens[i : i + 24])) != 1 for i in (24, 48))
    ):
        raise ValueError("Expected both verdicts and two distinct command tokens")
    x, (ids, ends) = batch
    if x.shape[0] != 136 or ids[128:].tolist() != list(range(64, 136)):
        raise ValueError("Changed calibration rows")
    tools = [x.new_tensor(r) for r in prefix]
    seqs = [x[i, : j + 1] for i, j in enumerate(ends[64:128].tolist())] + tools
    padded = torch.nn.utils.rnn.pad_sequence(
        seqs, batch_first=True, padding_value=tok.pad_token_id
    )
    pos = ends.clone()
    pos[128:] = ends.new_tensor([len(v) - 1 for v in tools])
    return (padded, (ids, pos)), [
        [tokens[j + 12 * fold + i] for j in (0, 24, 48) for i in range(12)]
        for fold in (0, 1)
    ]


def assign(target, labels, pooled):
    import torch

    if (
        len(labels) != 36
        or len(target) != 100
        or any(len(set(labels[j::12])) != 3 for j in range(12))
    ):
        raise ValueError("Expected three different actions per question")
    idx = torch.tensor(labels, device=target.device)
    tools = target[64:]
    tools.zero_().scatter_(1, idx[:, None], 1)
    if pooled:
        triples = tools.unflatten(0, (3, 12))
        triples.copy_(triples.mean(0).expand_as(triples))


def evaluate(engine, tasks, labels):
    import torch

    import writer_distill as w

    # Compare both arms to the same correct tokens after physical reload.
    answers = [None] * 36
    for batch, loc, _ in tasks:
        if max(loc) < 64:
            continue
        logits = w.logits(engine, batch)
        indices = [i - 64 for i in loc if i >= 64]
        logits = logits[[i for i, j in enumerate(loc) if j >= 64]]
        targets = torch.tensor([labels[i] for i in indices], device=logits.device)
        costs = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        hits = logits.argmax(-1) == targets
        for i, cost, hit in zip(indices, costs.tolist(), hits.tolist(), strict=True):
            if answers[i] is not None:
                raise ValueError("Repeated tool state")
            answers[i] = [cost, hit]
    summary(answers)
    return answers


def summary(records):
    if len(records) != 36 or any(
        not r or len(r) != 2 or not 0 <= r[0] < math.inf or type(r[1]) is not bool
        for r in records
    ):
        raise ValueError("Missing or invalid evidence comparison")
    hits = [r[1] for r in records]
    return [
        sum(r[0] for r in records) / 36,
        *(sum(hits[i : i + 12]) for i in (0, 12, 24)),
        sum(all(hits[i::12]) for i in range(12)),
    ]


def report():
    import block_trade as z
    import trade_actions as actions
    import trade_report as trade
    from followups import row

    stats, catalogs = [], []
    for n in z.t.WIDTHS:
        base = z.w.pg.base(n)
        for guide in GUIDES:
            path = z.marker(n, guide)
            if not path.exists():
                continue
            doc = read(path)
            records = z.verify(n, guide, doc, z.config(n, guide))
            for k in (base, *z.keys(n, guide)):
                v = records[k]
                ce, *counts = summary(v["openings"])
                both = sum(
                    v["openings"][i][1] and v["openings"][i + 12][1]
                    for i in range(12, 24)
                )
                stats.append(
                    row(
                        guide,
                        z.t.FILES[k],
                        trade.net(v["drop"], records[base]["drop"]),
                        f"{z.average(v['physical'][1][:64]):.4f}",
                        f"{ce:.4f}",
                        *counts[:3],
                        both,
                        counts[-1],
                    )
                )
            catalogs.extend(actions.choices(n, guide))
    if not stats:
        return []
    lines = [
        "### Can a block exchange learn to change actions with evidence?",
        "",
        "Each [comparison](ACTIVATIONS.md#can-a-block-exchange-learn-to-change-actions-with-evidence) holds the reasoning teacher fixed. Both files see the same evidence states and the same overall action frequencies from verified 120B demonstrations. Matched supervision associates each state with its own opening token. Pooled supervision assigns every state the same three-token distribution for that question. The random controls try exchanges in the same layers as their gradient counterparts.",
        "",
        "These checks use the same correct labels for all files. Reasoning reports mean next-token divergence at 64 reasoning positions. Action cost is the average negative log probability of the correct first token across 36 states. The next three columns each count correct openings on 12 questions. All three requires all actions correct for the same question. Six exhibits were held out of exchange selection. Both directions of a comparison use the same exhibit.",
        "",
        "Both calls counts correct first tokens for the two different lookups on the same question. Contrast proposes swaps with the evidence-specific derivative and accepts them with the matched score.",
        "",
        "| Guide | File | Net blocks | Reasoning | Action cost | Verdict | Facts | Web | Both calls | All three |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stats,
        "",
    ]
    if catalogs:
        lines += actions.action_table(catalogs)
    return lines
