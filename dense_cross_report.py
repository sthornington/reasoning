"""Paired measurements of branch interactions, exported edits and free responses."""

from statistics import mean

import dense_cross_direct as direct
from followups import row

trial = direct.trial
study, net, fit, c = trial.study, trial.net, trial.fit, trial.cases
ALL = "all"


def panels(items):
    if len(items) % 4:
        raise ValueError("Missing corner")
    for i in range(0, len(items), 4):
        group = items[i : i + 4]
        if (
            len({t.domain for t in group}) != 1
            or sum(t.yes for t in group) != 2
            or group[0].yes != group[-1].yes
        ):
            raise ValueError("Unbalanced diagonal")
    for d in (ALL, *c.DOMAINS):
        ix = [i for i, x in enumerate(items) if d == ALL or x.domain == d]
        if ix:
            yield d, ix


def complete(success, ix):
    if len(ix) % 4:
        raise ValueError("Unmatched group")
    return {ix[i] // 4 for i in range(0, len(ix), 4) if set(ix[i : i + 4]) <= success}


def stats(items, scores, ix):
    if len(scores) != len(items):
        raise ValueError("Misaligned score rows")
    signed = [v if t.yes else -v for v, t in zip(scores, items, strict=True)]
    hits = {i for i in ix if (scores[i] >= 0) == items[i].yes}
    ordered = 0
    for j in range(0, len(ix), 4):
        ids = ix[j : j + 4]
        ordered += min(scores[i] for i in ids if items[i].yes) > max(
            scores[i] for i in ids if not items[i].yes
        )
    return mean(signed[i] for i in ix), hits, complete(hits, ix), ordered


def comparison(items, ix, scores, before):
    margin, hit, groups, ordered = stats(items, scores, ix)
    ref, prior, full, _ = stats(items, before, ix)
    return [
        f"{margin:.4f}",
        f"{margin - ref:+.4f}",
        len(hit),
        len(hit - prior),
        len(prior - hit),
        ordered,
        len(groups),
        len(groups - full),
        len(full - groups),
    ]


def header(name):
    return [
        "| "
        + name
        + " | Domain | N | Margin | Shift | Right | Gained | Lost | Ordered | Groups | Gained groups | Lost groups |",
        "|---|---|" + "---:|" * 10,
    ]


def mapping():
    if not study.marker(c.FIT, "map").is_file():
        return []
    strong, weak = study.measured(c.FIT)["pair"]
    lines = [
        "### Which feed-forward layers recover the response to two changing cues?",
        "",
        f"The [matched interventions](ACTIVATIONS.md#which-layer-loses-the-interaction-between-two-instructions) select layer {strong} on the discovery groups. Layer {weak} has the average movement closest to zero among the others. The same layers are used on another wording. Layer numbers start at zero. The observations compare complete files, which differ in both width and weight coding.",
        "",
        "Each group contains four questions with a changed input, a changed instruction and both changes. YES is correct on one diagonal. Margin averages YES minus NO for a true answer and its negative otherwise. Shift, gains and losses compare against the compact file. Ordered requires all true answers to score above all false ones in the group. Groups requires all four answers to be correct with a fixed zero threshold. N counts prompts. The model chooses between two allowed tokens without deliberation. Lookup asks whether more evidence is needed.",
        "",
        "The intervention uses the difference between the wider and smaller feed-forward contributions after removing responses to either cue alone. Weak uses the second selected site. Reverse negates the intervention. Permute reassigns its coordinates. Mean adds the same difference to all four questions. Every intervention is followed by an unmodified replay.",
        "",
    ]
    for split in (c.FIT, c.CHECK):
        if not study.marker(split, "map").is_file():
            break
        data = study.measured(split)
        source = study.captured(split)
        items = c.items(split)
        modes = list(range(net.DEPTH)) if split == c.FIT else list(study.MODES)
        values = {k: [z[0][2] - z[0][3] for z in v["rows"]] for k, v in source.items()}
        for i, key in enumerate(modes, 1):
            values[key] = [z[i][2] - z[i][3] for z in data["rows"]]
        lines.extend(header("Discovery" if split == c.FIT else "Replication"))
        for k, scores in values.items():
            for name, ix in panels(items):
                if (
                    split == c.FIT
                    and name != ALL
                    and k not in (strong, weak, trial.WIDE, trial.SMALL)
                ):
                    continue
                lines.append(
                    row(
                        k,
                        name,
                        len(ix),
                        *comparison(items, ix, scores, values[trial.SMALL]),
                    )
                )
        lines.append("")
    return lines


def recenter(scores):
    if not scores or len(scores) % 4:
        raise ValueError("Incomplete quartet")
    centers = [mean(scores[i : i + 4]) for i in range(0, len(scores), 4)]
    return mean(map(abs, centers)), [v - centers[i // 4] for i, v in enumerate(scores)]


def diagnostic():
    if not trial.marker(trial.RESET).exists():
        return []
    lines = [
        "### Did the model favor one answer across a whole group?",
        "",
        "This exploratory calculation uses related questions at evaluation time. Subtract the average YES minus NO score of the four questions from each of their scores. The average absolute size of this offset measures the preference shared across the group. Within-group ordering cannot change. Each group is known to require two YES and two NO replies. No individual answer key enters the subtraction.",
        "",
        "Gains and losses compare with independent decisions from the same file. These adjusted scores cannot be claimed as independent performance. Fit, Check and Test use different wordings.",
        "",
        "| Split | File | Domain | N | YES before | Right before | Mean absolute offset | Right after | Gained | Lost | Groups after |",
        "|---|---|---|" + "---:|" * 8,
    ]
    for k in trial.ORDER:
        rows = trial.checked(k)["rows"]
        start = 0
        for split in c.SPLITS:
            items = c.items(split)
            scores = [s[0] - s[1] for _, _, s in rows[start : start + len(items)]]
            start += len(items)
            for d, ix in panels(items):
                if d != ALL and split != c.TEST:
                    continue
                ys = [items[i] for i in ix]
                z = [scores[i] for i in ix]
                offset, fixed = recenter(z)
                inds = list(range(len(z)))
                _, pre, _, _ = stats(ys, z, inds)
                _, post, groups, _ = stats(ys, fixed, inds)
                lines.append(
                    row(
                        split,
                        k,
                        d,
                        len(ix),
                        sum(v >= 0 for v in z),
                        len(pre),
                        f"{offset:.3f}",
                        len(post),
                        len(post - pre),
                        len(pre - post),
                        len(groups),
                    )
                )
    return [*lines, ""]


def exported():
    if not trial.marker(trial.SMALL).exists():
        return []
    info = fit.checked()
    data = {}
    for k in trial.ORDER:
        if not trial.marker(k).is_file():
            break
        data[k] = trial.checked(k)
    files = info["files"]
    sample = files[fit.TRANSFER]
    lines = [
        "### Did the interaction survive an independent weight edit?",
        "",
        f"The saved correction uses {sample['params']:,} additional parameters in {sample['bytes']:,} bytes. Eight directions captured {100 * info['share']:.1f}% of the target energy on discovery inputs. After rounding the factors, relative error on those inputs was {sample['error']:.3f}. Relative error is the norm of the discrepancy divided by the target norm. The edit uses no donor or comparison prompts during inference.",
        "",
        "Transfer fits the measured interaction at the selected layer. Inverse negates it. Permute reassigns entire groups with seeded sign changes. Reopen checks that removing the adapter exactly reproduces the compact scores. The scoring conventions match the activation comparison. Fit and check contributed to the study. Test uses the reserved wording.",
        "",
    ]
    offset = 0
    for split in c.SPLITS:
        items = c.items(split)
        lines.extend(header(split.capitalize()))
        values = {
            k: [s[0] - s[1] for _, _, s in v["rows"][offset : offset + len(items)]]
            for k, v in data.items()
        }
        for k, scores in values.items():
            for name, ix in panels(items):
                if split != c.TEST and name != ALL:
                    continue
                lines.append(
                    row(
                        k,
                        name,
                        len(ix),
                        *comparison(items, ix, scores, values[trial.SMALL]),
                    )
                )
        offset += len(items)
        lines.append("")
    return lines


def free():
    if not direct.marker(direct.TEACHER).is_file():
        return []
    items = c.items(c.TEST)
    lines = []
    resources = []
    reference = {}
    baseline = {}
    for k in direct.ORDER:
        if not direct.marker(k).is_file():
            break
        data = direct.checked(k)
        rows = data["rows"]
        for name, ix in panels(items):
            solved = {
                i
                for i in ix
                if rows[i][3] and rows[i][1] == ("YES" if items[i].yes else "NO")
            }
            full = complete(solved, ix)
            if k == direct.TEACHER:
                reference[name] = solved, full
            if k == trial.SMALL:
                baseline[name] = solved
            old, groups = reference[name]
            prior = baseline.get(name)
            lines.append(
                row(
                    k,
                    name,
                    len(ix),
                    len(solved),
                    sum(not rows[i][3] for i in ix),
                    sum(rows[i][3] and rows[i][1] not in ("YES", "NO") for i in ix),
                    len(solved & old),
                    len(old - solved),
                    len(full),
                    len(full & groups),
                    len(groups - full),
                    len(solved - prior) if prior is not None else "—",
                    len(prior - solved) if prior is not None else "—",
                )
            )
        params = size = runtime = "—"
        if k != direct.TEACHER:
            extra = direct.extra(k)
            params = (
                f"{(3244981248 if k == trial.WIDE else net.n.SIZE) + extra['params']:,}"
            )
            size = f"{net.model(direct.width(k)).stat().st_size + extra['bytes']:,}"
            runtime = f"{sum(data['buffers'].values()):,.2f}"
        resources.append(
            row(
                k,
                params,
                size,
                runtime,
                f"{sum(v[5] for v in rows):.2f}",
                f"{mean(v[2] for v in rows):.1f}",
            )
        )
    return [
        "### Did the saved interaction preserve the teacher’s free answers?",
        "",
        "The local 120B teacher and dense students receive all 192 test questions independently with a 768-token allowance. The students reserve time for the answer. Only a finished YES or NO counts after trimming surrounding whitespace. Invalid counts other finished replies. Kept and missed refer to teacher successes. Group wins require all four answers. Gains and losses compare individual responses against compact.",
        "",
        "The four additional files [distilled from the 120B teacher](ACTIVATIONS.md#can-a-measured-change-inside-the-teacher-teach-a-smaller-model) are Causal, Full, Contrast and Shuffle. Restore repeats the compact model after these files. The teacher sees the same questions independently and is unavailable to the students.",
        "",
        "| File | Domain | N | Right | Unfinished | Invalid | Kept | Missed | Groups | Kept groups | Missed groups | Gained | Lost |",
        "|---|---|" + "---:|" * 11,
        *lines,
        "",
        "Buffers include model, compute, cache and any adapter as reported by the server. Times cover batched generation and exclude startup.",
        "",
        "| File | Parameters | Bytes | Buffers MiB | Seconds | Mean output tokens |",
        "|---|" + "---:|" * 5,
        *resources,
        "",
    ]


def report():
    return [*mapping(), *exported(), *diagnostic(), *free()]
