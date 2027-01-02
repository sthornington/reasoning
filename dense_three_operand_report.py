"""Retained decisions and causal checks for the protected action-row study."""

import math
import struct

import dense_three_operand_trial as t
import dense_three_operand_wording as wording
import dense_three_policy_report as previous
from dense_channel_report import table
from followups import row

e, f, p, n, panel = t.e, t.f, t.p, t.n, t.panel
TITLE = "**Can an edit make the model use all four quantities?**"
ANCHOR = "can-an-edit-make-the-model-use-all-four-quantities"


def milestones():
    yield f.DONE
    for s in e.NUMERIC:
        yield wording.replay().marker(s)
    for s in e.TEST:
        yield e.marker(s)
    for a in f.ARMS:
        yield t.marker(a)
    for mode in p.ref.MODES:
        yield t.reference().marker(mode)
        for s in p.TEST:
            yield p.reference(s).marker(mode)


def change(s, before, now):
    correct = list(map(panel.outcomes, panel.data()[s]))

    def hits(vals):
        return {i for i, (a, b) in enumerate(zip(correct, vals, strict=True)) if a == b}

    old = hits(before)
    new = hits(now)
    if len(old) > len(correct) or len(correct) != 24 * panel.N:
        raise ValueError("Missing family")
    groups = [set(range(i, i + 24)) for i in range(0, len(correct), 24)]
    gap = [len(g & new) - len(g & old) for g in groups]
    return (
        len(new - old),
        len(old - new),
        sum(v > 0 for v in gap),
        sum(v < 0 for v in gap),
    )


def perfect(s, answers):
    flags = [
        panel.outcomes(r) == a for r, a in zip(panel.data()[s], answers, strict=True)
    ]
    groups = [all(flags[i : i + 6]) for i in range(0, len(flags), 6)]
    return (
        sum(groups),
        *(sum(groups[j::4]) for j in range(4)),
        sum(all(groups[i : i + 4]) for i in range(0, len(groups), 4)),
    )


def patch(s, subset):
    # Swap post-normalization coordinates in the original, linear YES/NO readout.
    d = f.checked()
    cols = d[subset]
    raw = f.head(f.BASE).read_bytes()
    head = struct.Struct(f"<{n.D + 1}f")
    y = head.unpack_from(raw, 4)
    no = head.unpack_from(raw, 4 + head.size)
    contrast = [a - b for a, b in zip(y, no, strict=True)]
    val = struct.Struct(f"<{n.D}f")
    source = e.cap.checked(s)[0].read_bytes()
    pos = e.cap.SITES.index(t.c.location(f.MODEL, t.c.DEEP))
    stats = [[0, 0, 0, 0] for _ in panel.ROLES]
    for i in range(0, len(panel.requests(s)), 2):
        scores = []
        for index in (i, i + 1):
            v = val.unpack_from(source, index * e.cap.STORAGE + pos * val.size)
            norm = math.sqrt(sum(x * x for x in v))
            scores.append(
                (
                    sum(x * b for x, b in zip(v, contrast[:-1], strict=True)) / norm
                    + contrast[-1],
                    sum(v[k] * contrast[k] for k in cols) / norm,
                )
            )
        (a, left), (b, right) = scores
        diff = right - left
        out = stats[i // 6 % 4]
        crossings = int((a > 0) != (a + diff > 0)) + int((b > 0) != (b - diff > 0))
        if i % 6 == 0:
            sign = 1 if panel.outcomes(panel.data()[s][i + 1]) == "YES" else -1
            out[0] += int(sign * diff > 0)
            out[1] += int(sign * (b - a) > 0)
            out[2] += crossings
        else:
            out[3] += crossings
    return stats


def wording_rows():
    rows = []
    for s in e.NUMERIC:
        trial = wording.replay()
        if not trial.marker(s).is_file():
            continue
        a, b = e.checked(s), trial.checked(s)
        tiles, parcels = (a, b) if s == panel.HELD else (b, a)
        for arm in f.ARMS[:-1]:
            x, y = tiles[arm], parcels[arm]
            rows.append(
                row(
                    s,
                    arm,
                    e.tally(s, x)[0],
                    e.tally(s, y)[0],
                    x.count("NO"),
                    y.count("NO"),
                    *change(s, x, y),
                )
            )
    return rows


def report():
    if not f.DONE.is_file():
        return []
    fit = f.checked()
    train = [
        row(a, r[0], f"{r[1]:.3g}", f"{r[2]:.2f}")
        for a in f.CHANGED
        for r in [fit["summary"][a]]
    ]
    total, roles, edits, patches, guards, teacher, check, operating = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )

    joint = []

    def collect(tag, s, records):
        if s in e.NUMERIC:
            for a, answers in records.items():
                total.append(row(tag, s, a, *e.tally(s, answers)))
                joint.append(row(tag, s, a, *perfect(s, answers)))
                for index, name in enumerate(panel.ROLES):
                    roles.append(row(tag, s, a, name, *e.tally(s, answers, index)))
                if a in f.CHANGED:
                    edits.append(row(tag, s, a, *change(s, records[f.BASE], answers)))
            return
        old = previous.decisions(records[f.BASE])
        ref = p.reference(s)
        refs = {
            m: previous.decisions(ref.checked(m))
            for m in p.ref.MODES
            if ref.marker(m).is_file()
        }
        for a, results in records.items():
            now = previous.decisions(results)
            for k in e.q.SKILLS:
                r, b, opens = now[k]
                x, y, _ = old[k]
                guards.append(
                    row(
                        tag,
                        s,
                        a,
                        k,
                        len(r),
                        len(b),
                        len(r - x),
                        len(x - r),
                        len(b - y),
                        len(y - b),
                        opens if opens is not None else "",
                    )
                )
                for m, vals in refs.items():
                    z, u, _ = vals[k]
                    teacher.append(
                        row(
                            tag,
                            s,
                            a,
                            m,
                            k,
                            len(z),
                            len(z & r),
                            len(z - r),
                            len(u),
                            len(u & b),
                        )
                    )

    for s in e.TEST:
        if not e.marker(s).is_file():
            continue
        records = e.checked(s)
        collect("replay", s, {a: records[a] for a in f.ARMS[:-1]})
        if s in e.NUMERIC:
            for sub in (f.SORTED, f.RANDOM):
                for k, stat in zip(panel.ROLES, patch(s, sub), strict=True):
                    patches.append(row(s, sub, k, *stat))
    if t.marker(f.RESTORE).is_file():
        t.checked(f.RESTORE)
        runs = {a: t.checked(a) for a in f.ARMS[:-1]}
        for s in e.TEST:
            records = {a: data[0][s] for a, data in runs.items()}
            collect("native", s, records)
            for a, res in records.items():
                old = e.checked(s)[a]
                if s in e.NUMERIC:
                    matches = sum(x == y for x, y in zip(old, res, strict=True))
                    check.append(row(s, a, len(old), matches))
                else:
                    matches = sum(x == y for x, y in zip(old[1], res[1], strict=True))
                    check.append(row(s, a, len(old[1]), matches))
        for a, (_, sec, rss) in runs.items():
            operating.append(row(a, len(t.prompts()), f"{sec:.3f}", f"{rss:.1f}"))
    ref = t.reference()
    for mode in p.ref.MODES:
        if not ref.marker(mode).is_file():
            continue
        answers = ref.checked(mode)[0]
        if len(answers) != len(t.prompts()):
            raise ValueError("Incomplete teacher trial")
        for i, s in enumerate(e.NUMERIC):
            m = len(panel.requests(s))
            collect("teacher", s, {mode: answers[i * m : (i + 1) * m]})
    fields = "/Right/Switch/Stable/False changes/Reversed/Other"
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "The 431 MB body and seven of nine output rows stay fixed. The first column of scores counts correct YES versus NO signs on 256 training decisions. Guard change is the largest absolute margin shift on 336 other training prompts. Norm measures the change to the difference of the two weight rows, including the bias.",
        "",
        *table("Edit/Train/Guard change/Norm", train, 1),
        "Each test uses 16 new families. A pair differs in one number. Switch and stable require both actions right out of 64 and 128 pairs respectively. False changes count unstable answers on stable pairs. Reversed counts opposite switches. Other counts outputs outside YES and NO. Repeat uses new tile counts. Transfer uses new parcel counts and wording. Replay uses recorded CPU activations. Native rows require independent GPU inference and exact restoration.",
        "",
        *table("Run/Test/Edit" + fields, total, 3),
        "Follow-up after all parcel predictions were NO. Each row holds the 384 sets of numbers fixed and moves from tiles to parcels. Gained and lost count correct decisions. Repeat and transfer identify the two sets of numbers.",
        "",
        *table(
            "Numbers/Edit/Tiles right/Parcels right/Tile NO/Parcel NO/Gained/Lost/Families better/Families worse",
            wording_rows(),
            2,
        ),
        "Changes relative to the unedited model within each run. Families are the independent units. Ties count toward neither side.",
        "",
        *table("Run/Test/Edit/Gained/Lost/Families better/Families worse", edits, 3),
        "Stricter diagnostic added after the first tile replay. A group requires all six answers right, including the switch and both stable controls. There are 64 such groups, 16 per quantity. A whole family requires all 24 answers right.",
        "",
        *table(
            "Run/Test/Edit/Groups/Red/Blue/Removed/Minimum/Whole families", joint, 3
        ),
        "Each quantity has 96 decisions including 16 switch pairs and 32 stable pairs. Red and blue denote the two deliveries in the parcel test.",
        "",
        *table("Run/Test/Edit/Quantity" + fields, roles, 4),
        "Swap the chosen 768 normalized activation coordinates between paired prompts in the original YES versus NO comparison. Toward counts shifts in the correct direction on 16 switch pairs. All gives the same measure for all coordinates. Crossings count sign changes in either direction over 32 switch and 64 stable transfers. A sign change can hurt.",
        "",
        *table(
            "Test/Subset/Quantity/Toward/All/Switch crossings/Stable crossings",
            patches,
            3,
        ),
        "Replay follows the model’s own actions using precomputed turns. Each skill has 48 decisions and 24 complete pairs. Changes compare the edited and original choices on the same backend. Open counts earned observations.",
        "",
        *table(
            "Run/Test/Edit/Skill/Right/Pairs/Gained/Lost/Pairs gained/Pairs lost/Open",
            guards,
            4,
        ),
        *table(
            "Run/Test/Edit/Teacher/Skill/Teacher right/Kept/Lost/Teacher pairs/Kept pairs",
            teacher,
            5,
        ),
        *table("Test/Edit/Opening actions/CPU and GPU agree", check, 2),
        *table(
            "GPU edit/Arithmetic decisions/Seconds with repeats/Peak RSS MiB",
            operating,
            1,
        ),
    ]
