"""Count physical bytes, changed input sequences and downstream decisions separately."""

import dense_three_action_exit_report as prior
import dense_three_lexicon_alphabet as alphabet
import dense_three_lexicon_export as export
import dense_three_lexicon_serve as compact
from dense_channel_report import table
from followups import row

a, n, t = compact.a, compact.n, compact.t
TITLE = "**How much of the token table does the action model need?**"
ANCHOR = "how-much-of-the-token-table-does-the-action-model-need"
SECOND = "can-token-pruning-preserve-unfamiliar-ascii-inputs"
STUDIES = (compact, alphabet.v)


def milestones():
    for depth in export.v.DEPTHS:
        yield export.marker(depth)
    for v in STUDIES:
        for arm in v.lex.ARMS:
            yield v.u.marker(arm)
        for device in (t.CPU, t.GPU):
            for d in v.DEPTHS:
                yield v.marker(device, d, len(v.ORDER) - 1)
    for s in a.TEST:
        yield a.fresh().reference(s).marker(a.p.ref.LONG)


def inputs(v):
    models, totals, phrases = [], [], []
    if v is alphabet.v and v.u.marker(v.lex.USED).is_file():
        alphabet.check_ascii()
    for arm in v.lex.ARMS:
        if not v.u.marker(arm).is_file():
            continue
        info, kept, _, seq = v.u.checked(arm)
        baseline = v.u.checked(v.lex.BASE)[3]
        models.append(
            row(
                arm,
                len(kept),
                info["parameters"] + n.K * (n.D + 1),
                info["bytes"] + n.HEAD,
            )
        )
        for group in v.u.GROUPS:
            totals.append(row(arm, group, *v.u.measure(arm, group)))
            if group in v.u.h.ALL:
                phrases.append(
                    row(
                        arm,
                        group,
                        *(
                            sum(
                                x == y
                                for x, y in zip(
                                    seq[group][j : j + 384],
                                    baseline[group][j : j + 384],
                                    strict=True,
                                )
                            )
                            for j in (0, 384, 768)
                        ),
                    )
                )
    return [
        "Nine-block export including the adapter, native tokenizer and nine action rows. All runs read the same text bytes. A native tokenizer round trip had to return every byte. Same means the input was split into identical tokens after mapping the compact IDs back to their original vocabulary. That mapping is used only for analysis. Long counts inputs at or above the 488-token limit in this runner.",
        "",
        *table("Selection/Rows/Parameters/Bytes", models, 1),
        *table(
            "Selection/Set/Requests/Same/Original tokens/New tokens/Longest/Long",
            totals,
            2,
        ),
        "Unchanged sequences by wording, out of 384 each. The last wording introduces new language. The two short prose samples are independent tokenization checks and do not earn task credit.",
        "",
        *table("Selection/Set/First/Second/Third", phrases, 2),
    ]


def physical(v, device, d):
    if not v.marker(device, d, len(v.ORDER) - 1).is_file():
        return []
    data = v.validate(device, d)
    count = v.count(device)
    original = prior.outcomes(data[0][1], a.TEST, count)
    teacher = None
    refs = {s: a.fresh().reference(s) for s in a.TEST}
    if all(obj.marker(a.p.ref.LONG).is_file() for obj in refs.values()):
        teacher = prior.outcomes(
            {s: obj.checked(a.p.ref.LONG) for s, obj in refs.items()}, a.TEST, count
        )
    costs, changes, decisions, correct, skills = [], [], [], [], []
    for i, (info, series, sec, rss, scores) in enumerate(data):
        arm = v.ORDER[i] if i != len(data) - 1 else "restore"
        costs.append(
            row(
                arm,
                info["parameters"] + n.K * (n.D + 1),
                info["bytes"] + n.HEAD,
                len(scores),
                f"{sec:.3f}",
                f"{1000 * sec / len(scores):.2f}",
                f"{rss:.1f}",
            )
        )
        for label, (size, matched, exact, worst) in zip(
            ("unchanged", "retokenized"), v.compare(device, d, i), strict=True
        ):
            changes.append(
                row(arm, label, size, matched, size - matched, exact, f"{worst:.4g}")
            )
        right, pairs = prior.outcomes(series, a.TEST, count)
        decisions.append(
            row(
                arm,
                len(right),
                len(right - original[0]),
                len(original[0] - right),
                len(pairs),
                len(pairs - original[1]),
                len(original[1] - pairs),
            )
        )
        if teacher is not None:
            tr, tp = teacher
            correct.append(
                row(
                    arm,
                    len(tr),
                    len(tr & right),
                    len(tr - right),
                    len(tp),
                    len(tp & pairs),
                    len(tp - pairs),
                    len(pairs - tp),
                )
            )
            for skill in a.q.SKILLS:
                group = {key for key in tp if key[0] == skill}
                skills.append(
                    row(arm, skill, len(group), len(group & pairs), len(group - pairs))
                )
    return [
        f"**{device.upper()}, {d} blocks.** The first {count} families per skill give {14 * count} decisions and {7 * count} pairs on set A. Each requires all three wordings. The files were loaded independently, and restoration reproduced the original scores. Seconds include repeat checks and exclude model setup. Peak RSS measures the host process. Each timing is a single run.",
        "",
        *table(
            "Selection/Parameters/Bytes/Requests/Seconds/ms per request/Peak RSS MiB",
            costs,
            1,
        ),
        "Same choice includes every possible request. Exact scores requires matching all nine values. Changes in task performance below count only earned actions.",
        "",
        *table(
            "Selection/Inputs/Requests/Same choice/Changed/Exact scores/Max error",
            changes,
            2,
        ),
        *table("Selection/Right/Gained/Lost/Pairs/Gained/Lost", decisions, 1),
        *table(
            "Selection/Teacher right/Kept/Lost/Teacher pairs/Kept/Lost/Extra pairs",
            correct,
            1,
        ),
        *table("Selection/Skill/Teacher pairs/Kept/Lost", skills, 2),
    ]


def report():
    if not compact.u.marker(compact.lex.BASE).is_file():
        return []
    data = [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Choose token rows activated by training inputs and recursively retain their original merge inputs. Add the lowest unused IDs to reach 4,096 rows. Prefix keeps the first 4,096 rows. All variants retain the control and byte symbols. A shared token embedding has 2,816 coefficients stored in 1,210 bytes. Both vocabulary experiments use the nine-action interface. They cannot establish that free-text generation survived.",
        "",
    ]
    for v in STUDIES:
        if not v.u.marker(v.lex.BASE).is_file():
            continue
        if v is alphabet.v:
            data.extend(
                [
                    "**Can token pruning preserve unfamiliar ASCII inputs?**"
                    + f" [Protocol](ACTIVATIONS.md#{SECOND}).",
                    "",
                    f'<a id="{SECOND}"></a>',
                    "",
                    "Keep all 81,984 rows needed for ASCII tokenization and byte coverage. Prefix keeps the first 81,984 instead. The alphabet rule is independent of the frequency of individual tokens. The same inputs are reused for this follow-up.",
                    "",
                ]
            )
        data.extend(inputs(v))
        for device in t.CPU, t.GPU:
            for d in v.DEPTHS:
                data.extend(physical(v, device, d))
    standalone = []
    for depth in export.v.DEPTHS:
        if export.marker(depth).is_file():
            info = export.checked(depth)
            standalone.append(
                row(
                    depth,
                    info["weights"],
                    info["software"],
                    info["weights"] + info["software"],
                    info["identical"],
                )
            )
    if standalone:
        data.extend(
            [
                "The independent Linux ARM64 CPU package includes its own executable, action weights, tokenizer, model, adapter, Python wrapper, llama.cpp and GGML libraries. Sizes exclude the system Python interpreter, operating system and system libraries. The CPU runner processes the same 96 pilot requests after the source model context has closed. Exact counts matching actions and all nine scores.",
                "",
                *table(
                    "Blocks/Model bytes/Runtime bytes/Package bytes/Exact",
                    standalone,
                    1,
                ),
            ]
        )
    return data
