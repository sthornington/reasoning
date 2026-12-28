"""Keep the answer, request and its argument aligned over four evidence states."""

import math

import card_order_fit as lesson
from skills_probe import digest
from width_study import read

KINDS = ("read", "facts", "clean", "wrong")
TOKENS = "d2799f7575087a24483f3df1a4a768ea87740f516e346b9875ff1b42e7bb8877"


def panels():
    cat = read(lesson.e.SNAPSHOT)
    pairs = lesson.lessons()
    result = [[], []]
    for i, (q, others, wrong, commands) in enumerate(pairs):
        name, month = q["name"], q["month"]
        if q["above"] != (i % 2 == 0) or name != pairs[i ^ 1][0]["name"]:
            raise ValueError("Incorrect comparison pairing")
        # Same card count even if the requested exhibit is absent.
        cards = [name, others[1]]
        missing = list(others)
        if i // 2 % 2:
            cards.reverse()
            missing.reverse()
        for k, shown, seen, label in zip(
            KINDS,
            (cards, missing, cards, cards),
            (month, month, None, wrong),
            (2, 0, 1, 1),
            strict=True,
        ):
            lines = [q["q"], *(lesson.e.source_text(cat, "facts", s) for s in shown)]
            if seen is not None:
                lines.append(lesson.e.source_text(cat, "web", seen))
            system, user = lesson.e.prompt(
                {**q, "q": "\n".join(lines), "need": "both"}, [], cat
            )
            if (
                (name in shown) != (k != "facts")
                or len(set(shown)) != 2
                or wrong == month
            ):
                raise ValueError("Unpaired evidence state")
            result[i // 12].append(
                (k, {"system": system, "user": user, "gold": commands[label]}, wrong)
            )
    if (
        len({r["user"] for panel in result for _, r, _ in panel}) != 96
        or len({q["name"] for q, *_ in pairs}) != 12
    ):
        raise ValueError("Incomplete tool examples")
    return result


def encode(tok):
    import portable_reasoning as p
    import transfer

    out = []
    for panel in panels():
        rows = []
        prefix = p.tokenize(tok, [(r["system"], r["user"]) for _, r, _ in panel])[
            "direct"
        ]
        for (kind, row, wrong), check in zip(panel, prefix, strict=True):
            prompt, command = transfer.encode(tok, row)
            if prompt != check or len(command) < 2:
                raise ValueError("Prompt mismatch")
            target = None
            if kind in ("clean", "wrong"):
                foil = tok.encode(" WEB " + wrong, add_special_tokens=False) + [
                    tok.eos_token_id
                ]
                j = next(
                    i
                    for i, (x, y) in enumerate(zip(command, foil, strict=True))
                    if x != y
                )
                if len(foil) != len(command) or not 0 < j < len(command) - 1:
                    raise ValueError("Unmatched token")
                target = (j, foil[j])
            rows.append((prompt, command, target))
        for i in range(0, 48, 4):
            if rows[i + 2][1:] != rows[i + 3][1:]:
                raise ValueError("Different month targets")
        out.append(rows)
    if digest(out) != TOKENS:
        raise ValueError("Different tokenized panel " + digest(out))
    return out


def batches(rows, pad, size, device):
    import torch

    if len(rows) != 48 or size % 4:
        raise ValueError("Split group")
    for i in range(0, len(rows), size):
        part = rows[i : i + size]
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(p + c[:-1]) for p, c, _ in part],
            batch_first=True,
            padding_value=pad,
        ).to(device)
        points = [
            (j, len(p) - 1 + u, v)
            for j, (p, c, _) in enumerate(part)
            for u, v in enumerate(c)
        ]
        a, b, y = torch.tensor(points, device=device).T
        yield (ids, (a, b)), y, [(len(c), t) for _, c, t in part]


def costs(logits, targets, index):
    """Return the online loss and detached paired diagnostics in question order."""
    import torch

    nll = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    best = logits.detach().argmax(-1).tolist()
    hits = (logits.detach().argmax(-1) == targets).tolist()
    offset = 0
    stats = []
    total = 0
    for i, (length, target) in enumerate(index):
        if (target is not None) != (i % 4 >= 2):
            raise ValueError("Unpaired web request")
        end = offset + length
        start, tail = nll[offset], nll[offset + 1 : end].mean()
        total = total + (start + tail) / 48
        record = [
            float(start.detach()),
            float(tail.detach()),
            hits[offset],
            all(hits[offset:end]),
        ]
        if target is not None:
            j, foil = target
            if not 0 < j < length - 1:
                raise ValueError("Not an argument")
            pos = offset + j
            total = total + nll[pos] / 24
            record.extend([float(nll[pos].detach()), hits[pos], best[pos] == foil])
        stats.append(record)
        offset = end
    if offset != len(nll):
        raise ValueError("Lost command")
    return total / 4, stats


def parts(report):
    reason, rows = report["reason"], report["actions"]
    if len(reason) != 64 or len(rows) != 48:
        raise ValueError("Missing positions")
    for i, r in enumerate(rows):
        web = i % 4 >= 2
        if (
            len(r) != (7 if web else 4)
            or any(type(r[j]) is not bool for j in ((2, 3, 5, 6) if web else (2, 3)))
            or (r[3] and not r[2])
            or (web and ((r[3] and not r[5]) or (r[5] and r[6])))
        ):
            raise ValueError("Inconsistent command")
    groups = [
        reason,
        [r[0] for r in rows],
        [r[1] for r in rows],
        [r[4] for r in rows if len(r) == 7],
    ]
    if not all(-1e-5 <= v < math.inf for group in groups for v in group):
        raise ValueError("Bad score")
    return [math.fsum(group) / len(group) for group in groups]


def objective(report):
    return math.fsum(parts(report)) / 4
