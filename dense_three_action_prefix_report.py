"""Numbers for CPU/GPU agreement, sign separation and physical prefix cuts."""

from collections import defaultdict
from statistics import mean

import dense_three_action_prefix_trial as t
import dense_three_policy_report as past
from dense_channel_report import table
from followups import row

z, e, n, p, f = t.z, t.e, t.n, t.p, t.f
TITLE = "**Can the compact action model end at the block that makes the decision?**"
ANCHOR = "can-the-compact-action-model-end-at-the-block-that-makes-the-decision"


def milestones():
    for s in e.TEST:
        yield e.marker(s)
    for backend in t.BACKENDS:
        yield t.marker(backend)


def bound(scores, labels):
    # Give an oracle every threshold, including both constant predictions.
    # Ties stay together. Ignoring other actions only makes the bound looser.
    bins = defaultdict(int)
    for x, y in zip(scores, labels, strict=True):
        bins[x] += 1 - 2 * int(y)
    total = best = sum(labels)
    for x in sorted(bins):
        total += bins[x]
        best = max(total, best)
    return best


def margins(s):
    trials = e.checked(s)
    raw = e.marker(s).with_suffix(".bin").read_bytes()
    labels = [e.panel.outcomes(v) == "YES" for v in e.panel.data()[s]]
    size = n.FLOATS.size * len(labels)
    for i, a in enumerate(f.ARMS[:-1]):
        scores = [
            v[0] - v[1] for v in n.FLOATS.iter_unpack(raw[i * size : (i + 1) * size])
        ]
        toward = sum(
            (scores[j] - scores[j + 1]) * (1 if labels[j] else -1) > 0
            for j in range(0, len(scores), 6)
        )
        count = e.tally(s, trials[a])[0]
        upper = bound(scores, labels)
        if count > upper:
            raise ValueError("Violated threshold bound")
        yield row(
            s,
            a,
            *(f"{v:.3f}" for v in (min(scores), mean(scores), max(scores))),
            toward,
            count,
            upper,
        )


def compare(s):
    trial = e.checked(s)[f.BASE]
    gpu = f.c.study().checked(f.MODEL, f.c.DEEP)[s]
    a, b = past.decisions(trial), past.decisions(gpu)
    names = {(r.system, r.user): r.skill for r in p.panel(s)}
    for k in e.q.SKILLS:
        ids = [i for i, x in enumerate(e.q.first(p.panel(s))) if names[x] == k]
        agree = sum(trial[1][i] == gpu[1][i] for i in ids)
        x, y = a[k][0], b[k][0]
        yield row(
            s, k, len(ids), agree, len(x), len(y), len(x & y), len(x - y), len(y - x)
        )


def report():
    if not e.marker(e.panel.HELD).is_file():
        return []
    ratios, backends, files, outcomes = [], [], [], []
    for s in e.NUMERIC:
        if e.marker(s).is_file():
            ratios.extend(margins(s))
    for s in p.TEST:
        if e.marker(s).is_file():
            backends.extend(compare(s))
    for backend in t.BACKENDS:
        if not t.marker(backend).is_file():
            continue
        arms = t.checked(backend)
        for a, (info, replies, sec, rss, error) in arms.items():
            m = len(replies)
            matched = sum(x == y for x, y in zip(arms[z.FULL][1], replies, strict=True))
            total = m + len(n.z.trial.stage.b.d.source.repeats(m))
            files.append(
                row(
                    backend,
                    a,
                    z.DEPTH[a],
                    info["parameters"] + 9 * (n.D + 1),
                    info["bytes"] + n.HEAD,
                    m,
                    matched,
                    f"{error:.4g}",
                    f"{rss:.1f}",
                    f"{1000 * sec / total:.2f}",
                )
            )
            if backend != t.GPU:
                continue
            for i, s in enumerate(p.TEST):
                v = e.play(s, replies[i * 384 : (i + 1) * 384])
                curr = past.decisions(v)
                prev = past.decisions(f.c.study().checked(f.MODEL, f.c.DEEP)[s])
                for k in e.q.SKILLS:
                    x, y = prev[k][:2]
                    l, r = curr[k][:2]
                    outcomes.append(
                        row(
                            s,
                            a,
                            k,
                            len(l),
                            len(r),
                            len(l - x),
                            len(x - l),
                            len(r - y),
                            len(y - r),
                        )
                    )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "The same projection and 15-block weights run on both backends. CPU uses recorded activations, GPU uses the earlier matched long teacher policy. Agree is the number of equal first actions for identical token sequences. Right, shared and unique counts cover completed decisions including earned observations.",
        "",
        *table(
            "Test/Skill/First/Agree/CPU right/GPU right/Shared/CPU only/GPU only",
            backends,
            2,
        ),
        "CPU arithmetic replay. The first three values describe YES minus NO. Toward counts the switch pairs where the correct YES case scored higher than the NO case, out of 64, even if neither action changed. The upper bound gives an oracle every possible constant threshold on the 384 examples, using the answers and ignoring the seven competing actions. It is a diagnostic limit for that comparison, never a fitted result.",
        "",
        *table("Test/Edit/Min/Mean/Max/Toward/Right/Upper bound", ratios, 2),
        "Physical cuts include the adapter and nine-action file. Edge ends at the decision. Buffer keeps one more block. Same counts unchanged actions on the same backend. Error is the largest absolute change in any of the nine scores. Timing includes repeated decisions and excludes setup. RSS is peak process memory and excludes separate device allocations. Compare costs within a backend only.",
        "",
        *table(
            "Backend/File/Blocks/Parameters/Bytes/Actions/Same/Error/RSS MiB/ms per action",
            files,
            2,
        ),
        *table(
            "Test/File/Skill/Right/Pairs/Gained/Lost/Pairs gained/Pairs lost",
            outcomes,
            3,
        ),
    ]
