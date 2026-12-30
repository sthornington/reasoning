"""Exploratory label-directed paired margins, restricted to distinct answer starts."""

import sys
from pathlib import Path

import dense_head_probe as t
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

s, p, d = t.s, t.p, t.d
MODES = (VALUE, HEAD) = ("values", "heads")
TITLE = "### Do paired changes favor the right answer token?"


def marker(key):
    if key not in MODES:
        raise ValueError("Unknown view")
    return p.ROOT / ("contrast-" + key + ".json")


def files(key):
    if key == VALUE:
        for k in d.v.CUTS:
            yield k, [(m, p.path(k, m)) for m in (s.RAW, *d.v.WEIGHTS)]
    elif key == HEAD:
        yield "heads", [(m, t.path(m, t.VIEWS[1])) for m in (s.WIDE, *t.h.ARMS)]
    else:
        raise ValueError("Unknown comparison")


def config(key):
    return {
        "source": checksum(Path(__file__)),
        "panel": digest(p.panel()),
        "condition": key,
        "scores": read(d.SCORE if key == VALUE else t.SCORE)["digest"],
    }


def labels():
    from transformers import AutoTokenizer

    live = p.z.t.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    qs = p.examples(read(p.INPUTS)["seeds"])
    out = []
    for q in qs:
        ids = tok.encode(" " + q.answer, add_special_tokens=False)
        if not ids or tok.decode(ids).strip() != q.answer:
            raise ValueError("Lost target")
        out.append(ids[0])
    if (
        len(out) != 256
        or sum(a != b for a, b in zip(out[::2], out[1::2], strict=True)) != 80
    ):
        raise ValueError("Changed targets")
    return out


def decisions(ids, logits):
    import numpy as np

    if len(ids) != len(logits) or len(ids) % 2 or not np.isfinite(logits).all():
        raise ValueError("Bad choices")
    first, other = map(np.array, (ids[::2], ids[1::2]))
    cases = np.flatnonzero(first != other)
    if not len(cases):
        raise ValueError("No distinguishable pairs")
    a, b = first[cases], other[cases]
    x = logits[2 * cases, a].astype("d") - logits[2 * cases, b]
    y = logits[2 * cases + 1, b].astype("d") - logits[2 * cases + 1, a]
    winners = logits.argmax(axis=1)
    return (
        len(cases),
        (x > 0) & (y > 0),
        int((x + y > 0).sum()),
        int(((winners[::2][cases] == a) & (winners[1::2][cases] == b)).sum()),
    )


def compute(key, ids):
    import numpy as np

    data = {}
    for name, arms in files(key):
        data[name] = {}
        base = {}
        for m, file in arms:
            arr = np.memmap(file, dtype="<f4", mode="r", shape=d.d.COUNTS)
            pos = 0
            rows = []
            for n in d.SIZES:
                num, hits, positive, top = decisions(
                    ids[pos : pos + n], arr[pos : pos + n]
                )
                before = base.setdefault(pos, hits)
                rows.append(
                    [
                        num,
                        int(hits.sum()),
                        int((hits & ~before).sum()),
                        int((before & ~hits).sum()),
                        positive,
                        top,
                    ]
                )
                pos += n
            data[name][m] = rows
    return data


def checked(key, file=None):
    data = s.c.load(file or marker(key), config(key))
    if set(data) != {name for name, _ in files(key)}:
        raise ValueError("Missing group")
    for name, arms in files(key):
        if set(data[name]) != {m for m, _ in arms}:
            raise ValueError("Missing arm")
        base = data[name][arms[0][0]]
        for rec in data[name].values():
            if len(rec) != 3 or sum(v[0] for v in rec) != 80:
                raise ValueError("Invalid coverage")
            for (n, h, g, l, pref, top), original in zip(rec, base, strict=True):
                if not (
                    n == original[0]
                    and h - g + l == original[1]
                    and 0 <= g <= h
                    and 0 <= l <= n - h
                    and 0 <= top <= h <= pref <= n
                ):
                    raise ValueError("Invalid counts")
    return data


def run(key):
    if marker(key).exists():
        return checked(key)
    cfg = config(key)
    if key == HEAD:
        t.checked(deep=True)
    else:
        for k in d.v.CUTS:
            p.checked(k, deep=True)
    result = compute(key, labels())
    if cfg != config(key):
        raise ValueError("Changed records")
    s.c.save(marker(key), cfg, result, lambda file: checked(key, file))
    print("Verified paired token choices", key, flush=True)


def report():
    lines = []
    for key in MODES:
        if not marker(key).exists():
            continue
        data = checked(key)
        for group, arms in files(key):
            for arm, _ in arms:
                for name, values in zip(d.PARTS, data[group][arm], strict=True):
                    lines.append(row(group, arm, name, *values))
    if not lines:
        return []
    return [
        TITLE,
        "",
        "This exploratory check followed the layer-15 distribution results. It includes the 80 pairs whose reference answers begin with different tokens. Each problem is evaluated separately immediately after closing the work field. Both counts pairs where each correct first token outranks the alternative first token. Gains and losses compare Both with the first file in each group. Positive counts pairs with a positive sum of the two margins, so a fixed token preference cancels. Top requires both first tokens to win over the entire vocabulary. Tokens can be partial words. These are diagnostics using the known alternatives, and do not measure complete solutions.",
        "",
        "| Group | File | Draw | Pairs | Both | Gained | Lost | Positive | Top |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def jobs():
    from campaign import Work

    for key, source in zip(MODES, (d.SCORE, t.SCORE), strict=True):
        yield Work(
            "initial-token-" + key,
            marker(key),
            ("./torch-run", "dense_token_choice.py", key),
            (source,),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
