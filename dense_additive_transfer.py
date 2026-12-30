"""Independently check the document dose pattern on the two registered wordings."""

import math
import sys
from pathlib import Path

import dense_additive_trial as a
import dense_polarity_trial as v
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

r, m = v.r, v.m


def marker(k):
    if k not in a.ORDER:
        raise ValueError("Unregistered transfer")
    return v.f.ROOT / ("transfer-" + k + ".json")


def config(k):
    return {
        **v.config(r.PAD, "scores"),
        "condition": k,
        "role": "transfer-" + k,
        "driver": checksum(Path(__file__)),
        "adapter": checksum(a.path(k)),
        "actions": read(a.marker(k, True))["digest"],
    }


def verified(k, file=None):
    cfg = config(k)
    data = m.load(file or marker(k), cfg)
    a.checked(k)
    source = read(a.marker(k))
    base = read(v.marker(r.PAD))
    rows = data["rows"]
    if (
        source["config"]["adapter"] != cfg["adapter"]
        or source["config"]["model"] != cfg["model"]
        or source["data"]["rows"] != rows[: v.OLD]
        or not 0 < data["seconds"] < 1e6
        or digest(base["data"]) != base["digest"]
        or len(rows) != v.OLD + v.t.N
        or any(
            i != j or len(x) != len(y) or not all(map(math.isfinite, x))
            for (i, _, x), (j, _, y) in zip(rows, base["data"]["rows"], strict=True)
        )
        or k == r.RESET
        and rows != base["data"]["rows"]
    ):
        raise ValueError("Failed independent comparison")
    return data


def run(k):
    dest = marker(k)
    if dest.exists():
        return verified(k)
    cfg = config(k)
    prompts = v.v.v.earlier.rows() + v.t.challenge() + v.items()
    data = v.f.p.execute(prompts, a.path(k), False, dest)
    m.save(dest, cfg, data, lambda tmp: verified(k, tmp))
    print("Verified transfer", k, len(data["rows"]), flush=True)


def repeats(scores):
    return all(
        scores[a.EFFECT][j] > scores[r.PAD][j]
        and scores[a.EFFECT][j] > scores[a.HALF][j] > scores[r.EFFECT][j]
        for j in (0, 1)
    )


def report():
    if not marker(r.RESET).exists():
        return []
    items = v.items()
    teacher = {
        i
        for i, (ans, *_) in enumerate(v.verified(v.t.TEACHER)["rows"])
        if ans and (ans == "YES") == items[i].yes
    }
    scores = {}
    lines = []
    for k in (r.PAD, r.EFFECT, *a.ORDER):
        data = v.verified(k) if k in (r.PAD, r.EFFECT) else verified(k)
        hits = {
            i
            for i, (q, (_, _, x)) in enumerate(
                zip(items, data["rows"][v.OLD :], strict=True)
            )
            if q.yes == (x[0] >= x[1])
        }
        if k == r.PAD:
            original = hits
        first = sum(i < 128 for i in hits)
        scores[k] = (first, len(hits) - first)
        lines.append(
            row(
                k,
                *scores[k],
                len(hits - original),
                len(original - hits),
                len(teacher - hits),
            )
        )
    outcome = "repeated" if repeats(scores) else "did not repeat"
    return [
        "### Did the dose pattern repeat on new wordings?",
        "",
        "This [replication](ACTIVATIONS.md#does-retaining-the-old-preference-transfer) uses the same files as the action tests. The two wordings reuse eight pairs of areas. Gains and losses compare with Pad over all 256 decisions. Missed counts teacher successes lost.",
        "",
        "| File | Reports /128 | Surveys /128 | Gained | Lost | Missed |",
        "|---|" + "---:|" * 5,
        *lines,
        "",
        f"The dose pattern {outcome}. Reopening Pad reproduced all 1,088 score vectors.",
        "",
    ]


def jobs():
    from campaign import Work

    prev = v.marker(v.t.TEACHER)
    for k in a.ORDER:
        yield Work(
            "document-transfer-" + k,
            marker(k),
            (*r.f.net.n.job().command[:-1], "dense_additive_transfer.py", k),
            (prev, a.marker(k, True)),
        )
        prev = marker(k)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
