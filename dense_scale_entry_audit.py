"""Separate an imposed activation shift from the same shift compiled into a GGUF."""

import sys
from pathlib import Path
from statistics import mean

import dense_scale_entry_fit as d
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

e, c, j = d.e, d.c, d.j
ROOT = d.ROOT / "check"
SCRIPT = Path(__file__)
ORDER = (*d.ARMS, e.BACK)
DUP = (0, e.TEST - 1, e.TEST, 2 * e.TEST - 1, 2 * e.TEST, 3 * e.TEST - 1)
START = "**Does the reloaded detector reproduce the activation change?**"


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown entry replay")
    return ROOT / (m + ".json")


def prompts():
    ids = e.prompts(e.HELD)
    return ids + [ids[k] for k in DUP]


def config(m):
    marker(m)
    return {
        "source": checksum(SCRIPT),
        "entry": e.built(),
        "fit": read(d.READY)["digest"],
        "held": read(e.marker(e.HELD))["digest"],
        "mode": m,
        "prior": [read(marker(k))["digest"] for k in ORDER[: ORDER.index(m)]],
    }


def parse(raw):
    # Use capture mode with no hidden exports. Only the last-token scores are retained.
    base = j.d.previous.isolate(e)
    base.SIZE = 3 * e.TEST
    base.DUP = DUP
    base.prompts = lambda m: prompts()
    return [v[0] for v in base.parse(e.PARENT, raw)]


def checked(m, file=None):
    rec = j.c.load(file or marker(m), config(m))
    if len(rec["rows"]) != 3 * e.TEST or not 0 < rec["seconds"] < 900:
        raise ValueError("Invalid verification")
    if m == e.BACK and rec["rows"] != [v[0] for v in e.checked(e.HELD)["rows"]]:
        raise ValueError("Changed compact replay")
    return rec


def run(m):
    dest = marker(m)
    if dest.exists():
        return checked(m)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(m)
    w, ref, paths = e.x.deployment(e.FIT) if m == e.BACK else d.deployment(m)
    e.x.r.t.a.verify(ref, paths)
    tmp, seconds = c.base.native.execute(
        w, paths, prompts(), e.EXE, dest, extra=(e.PARENT, "-1", "-", "-", "-")
    )
    data = {"seconds": seconds, "rows": parse(tmp.read_bytes())}
    e.x.r.t.a.verify(ref, paths)
    j.c.save(dest, cfg, data, lambda q: checked(m, q))
    tmp.unlink()
    print(
        "Verified compiled activations",
        m,
        len(data["rows"]),
        round(seconds, 2),
        flush=True,
    )


def stats(values, ref, forced, labels):
    n = len(labels)
    if n % 2 or len(values) != len(ref) or len(ref) != 3 * n or len(forced) != 3 * n:
        raise ValueError("Incomplete triples")
    starts = sum(z == 0 for z, _ in values[:n])
    new = sum(
        z == 0 and k != 0 for (z, _), (k, _) in zip(values[:n], ref[:n], strict=True)
    )
    gap = mean(u[1] for u in values[:n])
    errors = [
        abs(v[1] - (forced if i < n else ref)[i][1]) for i, v in enumerate(values)
    ]
    changed = sum(
        a[0] != b[0] for a, b in zip(values[n : 2 * n], ref[n : 2 * n], strict=True)
    )
    correct = [
        item[0] == key for item, key in zip(values[n : 2 * n], labels, strict=True)
    ]
    stops = sum(k == 2 for k, _ in values[2 * n :])
    lost = sum(
        a[0] != 2 and b[0] == 2
        for a, b in zip(values[2 * n :], ref[2 * n :], strict=True)
    )
    return [
        n,
        starts,
        new,
        f"{gap:.4f}",
        changed,
        sum(correct),
        sum(all(correct[k : k + 2]) for k in range(0, n, 2)),
        stops,
        lost,
        *[f"{mean(errors[k : k + n]):.4f}" for k in range(0, 3 * n, n)],
    ]


def report():
    if not marker(e.BACK).exists():
        return []
    ref = checked(e.BACK)["rows"]
    forced = [v[e.LABELS.index("mean")] for v in e.checked(e.HELD)["rows"]]
    items = {"fit": ref, "imposed": forced, **{m: checked(m)["rows"] for m in d.ARMS}}
    return [
        START
        + " [Replay](ACTIVATIONS.md#does-the-reloaded-detector-reproduce-the-activation-change). Imposed adds the work mean at the last position even on controls. The four compiled files receive no such input. New counts work starts gained over Fit. Changed counts changed direct-answer categories, grouping invalid options outside the four answer tokens, end and close together. Pairs requires both direct answers correct. Lost counts stops lost on supplied correct answers. The last three columns are mean absolute errors in the end margin relative to Imposed at work openings and Fit on the other two forms.",
        "",
        *table(
            "File/Asked/Start/New/Gap/Changed/Correct/Pairs/Stops/Lost/Work/Direct/End",
            [row(m, *stats(v, ref, forced, e.inputs()[1])) for m, v in items.items()],
            1,
        ),
    ]


def jobs():
    from campaign import Work

    deps = [d.READY]
    for m in ORDER:
        yield Work(
            "entry-replay-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
