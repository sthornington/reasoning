"""Guard paired, unaided answers during selection of physical channel swaps."""

import math
from functools import lru_cache

import argument_fit as f
from rolling_tasks import KINDS, panel
from skills_probe import digest

SEED = 9315722
TOKENS = "ae506e80e5c716c27d0e0da025f61cdd371ee890fbdadc5eb9a0086cf72a3892"
N = 32


@lru_cache(maxsize=1)
def questions():
    import work_repeat as w

    prior = {q.prompt for q in (*w.panel()[0], *w.live.fresh(), *w.live.questions())}
    prior.update(q for fold in f.z.w.p.panels() for pair in fold for q, _, _ in pair)
    folds = []
    for i, split in enumerate(("fit", "eval")):
        pool = panel(SEED + i, split, dict.fromkeys(KINDS, 3 + i))
        cases = [q for k in KINDS for q in [x for x in pool if x.domain == k][:8]]
        if len(cases) != N or len({q.prompt for q in cases} - prior) != N:
            raise ValueError("Overlapping reasoning questions")
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            if a.uid[:-1] != b.uid[:-1] or a.answer == b.answer or a.domain != b.domain:
                raise ValueError("Expected a reversed answer")
        prior.update(q.prompt for q in cases)
        folds.append([(q.prompt, q.answer) for q in cases])
    return folds


def encode(tok):
    live = f.z.w.p.s.live
    out = []
    for fold in questions():
        prompts = live.pr.tokenize(tok, [(live.DIRECT, q) for q, _ in fold])["direct"]
        answers = [
            tok.encode(" " + y, add_special_tokens=False) + [tok.eos_token_id]
            for _, y in fold
        ]
        rows = []
        for i, (x, y) in enumerate(zip(prompts, answers, strict=True)):
            other = answers[i ^ 1]
            j = next(j for j, (u, v) in enumerate(zip(y, other)) if u != v)
            rows.append((x, y, j, other[j]))
        out.append(rows)
    if digest(out) != TOKENS:
        raise ValueError("Changed guard tokens " + digest(out))
    return out


def batches(rows, pad, size, device):
    import torch

    if len(rows) != N or size % 2:
        raise ValueError("Split guard pairs")
    for i in range(0, len(rows), size):
        part = rows[i : i + size]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(p + y[:-1]) for p, y, _, _ in part],
            batch_first=True,
            padding_value=pad,
        ).to(device)
        ids = [
            (j, len(p) - 1 + t, v)
            for j, (p, y, _, _) in enumerate(part)
            for t, v in enumerate(y)
        ]
        a, b, labels = torch.tensor(ids, device=device).T
        yield (x, (a, b)), labels, [(len(y), j, foil) for _, y, j, foil in part]


def answers(logits, labels, layout):
    import torch

    if sum(n for n, _, _ in layout) != len(labels):
        raise ValueError("Incomplete answers")
    wins = (logits.argmax(-1) == labels).tolist()
    offsets = []
    hits = []
    i = 0
    for n, j, foil in layout:
        if not 0 <= j < n:
            raise ValueError("Argument outside answer")
        hits.append(all(wins[i : i + n]))
        offsets.append((i + j, foil))
        i += n
    idx, other = torch.tensor(offsets, device=labels.device).T
    if (labels[idx] == other).any():
        raise ValueError("Identical choices")
    margins = (logits[idx, labels[idx]] - logits[idx, other]).tolist()
    return [[v, m] for v, m in zip(hits, margins, strict=True)]


def prepare(engine):
    pad = engine.tok.pad_token_id
    return [
        (
            list(batches(reason, pad, f.z.BATCH, "cuda")),
            list(f.a.batches(commands, pad, f.z.BATCH, "cuda")),
        )
        for reason, commands in zip(
            encode(engine.tok), f.a.encode(engine.tok), strict=True
        )
    ]


def measure(engine, fold):
    reason, commands = fold
    scored = []
    for batch, y, info in reason:
        scored.extend(answers(f.z.w.logits(engine, batch), y, info))
    acts = []
    for batch, y, info in commands:
        _, rows = f.a.costs(f.z.w.logits(engine, batch), y, info)
        acts.extend(rows)
    record = {"answers": scored, "actions": acts}
    metrics(record)
    return record


def metrics(record):
    rows = record["answers"]
    if len(rows) != N or any(
        type(y) is not bool or not math.isfinite(m) for y, m in rows
    ):
        raise ValueError("Invalid reasoning measurement")
    groups = f.a.parts({"actions": record["actions"], "reason": [0] * 64})
    exact = {i for i, (v, _) in enumerate(rows) if v}
    correct = {i for i, (_, m) in enumerate(rows) if m > 0}

    def pairs(ok):
        return {i // 2 for i in ok if i % 2 == 0 and i + 1 in ok}

    return math.fsum(groups[1:]) / 3, (
        exact,
        pairs(exact),
        pairs(correct),
        {i for i, r in enumerate(record["actions"]) if r[3]},
    )


def losses(start, record):
    return [
        len(a - b) for a, b in zip(metrics(start)[1], metrics(record)[1], strict=True)
    ]
