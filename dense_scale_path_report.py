"""Separate local trajectory reconstruction from autonomous choices on real files."""

from types import SimpleNamespace

import dense_scale_entry_report as entry
import dense_scale_path_trial as trial
from dense_channel_report import table
from followups import row

d, tr, t, c = trial.d, trial.d.tr, trial.t, trial.c
START = "**Can later work states be restored while keeping the opening edit fixed?**"


def original_states(info):
    """Replay the opening against the independent multi-layer capture in its own order."""
    import struct

    e, x = tr.e, tr.x
    ids = e.inputs()[0][: e.N]
    order = {tuple(v): i for i, v in enumerate(ids)}
    samples = tr.panel()
    placement = {
        order[tuple(samples[pair][side])]: i
        for i, (pair, k, side) in enumerate(tr.terms(info["sizes"]))
        if pair < e.N // 2 and k == 0
    }
    if set(placement) != set(range(e.N)):
        raise ValueError("Missing prior work input")
    layer = e.SITES.index(x.K)
    dim = x.f.W
    for m in (x.FIT, x.PARENT):
        e.checked(m, verify=True)
        width = 4 * x.width(m)
        total = [0.0] * dim
        with tr.dest(m).open("rb") as raw, e.features().open("rb") as saved:
            for k in range(e.N):
                raw.seek(placement[k] * (width + 4 * dim))
                if m == x.FIT:
                    offset = ((4 * k + 3) * len(e.SITES) + layer) * width
                    saved.seek(offset)
                    if raw.read(width) != saved.read(width):
                        raise ValueError("Changed opening input")
                else:
                    raw.seek(width, 1)
                for j, (value,) in enumerate(
                    struct.iter_unpack("<f", raw.read(4 * dim))
                ):
                    total[j] += value
        with e.marker(m).with_suffix(".bin").open("rb") as prev:
            prev.seek(-(2 * len(e.SITES) - layer) * dim * 8, 2)
            if prev.read(dim * 8) != struct.pack(f"<{dim}d", *total):
                raise ValueError("Changed opening residual")
    return e.N


def autonomous(driver=trial):
    # Use the original action scorer with this panel's distinct files and focal edit.
    view = trial.j.d.previous.isolate(entry)
    view.trial = driver
    view.d = SimpleNamespace(ARMS=driver.d.ARMS, MEAN=driver.d.MATCH)
    return view.autonomous()


def comparisons(driver=trial, prior=None):
    z = driver.sealed()
    focal = driver.d.MATCH
    decisions, moves, costs = [], [], []
    if not z.marker(c.RESET).is_file():
        return []
    qs = t.panel().study()[t.s.TEST]
    teacher = t.teacher().checked(t.s.TEST)["rows"]
    for mode in (t.DIRECT, t.LONG):
        if not z.marker(c.RESET, mode).is_file():
            continue
        z.checked(c.RESET, mode)
        docs = {m: z.checked(m, mode) for m in (t.REF, c.BASE, *driver.d.ARMS)}
        if prior is not None:
            prior.sealed().checked(c.RESET, mode)
            docs[prior.d.MATCH] = prior.sealed().checked(prior.d.MATCH, mode)
        if len({doc["tokens"] for doc in docs.values()}) != 1:
            raise ValueError("Different tokenization")
        for m, doc in docs.items():
            costs.append(
                row(
                    mode,
                    m,
                    sum(v[2] for v in doc["rows"]),
                    sum(not v[3] for v in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for label, kinds in [("all", t.KINDS), *((k, [k]) for k in t.KINDS)]:
            goal = entry.r.score(qs, teacher, kinds)
            all_scores = {
                m: entry.r.score(qs, doc["rows"], kinds) for m, doc in docs.items()
            }
            for m, (scores, sets) in all_scores.items():
                counts = [len(sets[k] & goal[1][k]) for k in ("answer", "reversal")]
                decisions.append(row(mode, label, m, *scores, *counts))
                if m != focal:
                    for unit, stats in entry.r.movements(all_scores, m, focal, goal):
                        if unit in ("answer", "reversal"):
                            moves.append(row(mode, label, m, unit, *stats))
    return [
        "Independent decisions with 24 tokens for direct answers and 768 for reserve. Padded is the uncut student and Eight the unchanged cut. Right and Wrong count premise reversals. Both requires both instructions, Complete all twelve variations. Kept and Pairs count answers and reversals also solved by the 120B teacher.",
        "",
        *table(
            "Mode/Family/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs",
            decisions,
            3,
        ),
        f"Changes to {focal.title()} on the teacher’s successes.",
        "",
        *table(
            "Mode/Family/From/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            moves,
            4,
        ),
        "Generation cost excluding load. MiB counts reported inference buffers.",
        "",
        *table("Mode/File/Tokens/Unfinished/MiB/Seconds", costs, 2),
    ]


def report():
    if not d.READY.is_file():
        return []
    anchors = original_states(tr.checked(verify=True))
    doc = d.checked(verify=True)
    scores, files = [], []
    for m in d.ARMS:
        r = doc["refs"][m]
        effects = doc["effects"][m]
        files.append(row(m, r["parameters"], r["bytes"], f"{effects['leak']:.8f}"))
        for split in d.SPLITS:
            for k, (count, err, pair) in zip(tr.LENGTHS, effects[split], strict=True):
                scores.append(row(split, m, k, count, f"{err:.6f}", f"{pair:.6f}"))
    return [
        START
        + " [Design](ACTIVATIONS.md#can-the-compact-model-maintain-a-line-of-reasoning-after-it-starts). Start contains only the prior work intervention. Common adds a mean residual correction by position, Matched uses the actual uncut state and Swap uses the opposite premise with an identical history. Leak measures the added signal on protected training positions, relative to the average squared gap between widths.",
        "",
        *table("File/Parameters/Bytes/Leak", files, 1),
        f"The {anchors} opening inputs to the compact down projection reproduced the earlier capture exactly. Summing the layer outputs on those prompts in the original order also reproduced the earlier sums at both widths.",
        "",
        "Step counts work tokens supplied before the measurement. Error is the fraction of squared residual difference remaining at layer 22 on fixed inputs. Contrast measures the same fraction after differencing the two sides of each premise pair. Values below one mean closer to the uncut 2.98B student. These estimates exclude propagation through earlier tokens.",
        "",
        *table("Split/File/Step/Count/Error/Contrast", scores, 2),
        *trial.probe.report(),
        *comparisons(),
        *autonomous(),
    ]
