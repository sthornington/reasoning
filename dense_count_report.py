"""Causal order effects, numerical calibration, puzzle decisions and tool regression."""

import dense_atoms_report as atoms
import dense_count_tools as deploy
from followups import row
from width_study import read

trial = deploy.trial
fit, c = trial.fit, trial.c
t = deploy.t


def comparison(values):
    targets = [x[2] for x in trial.examples()]
    if len(values) != len(targets):
        raise ValueError("Incomplete counts")
    hits = {i for i, (v, y) in enumerate(zip(values, targets, strict=True)) if v == y}
    return hits - set(range(16)), [
        sum(i in hits for i, (label, _, _) in enumerate(trial.examples()) if label == k)
        for k in trial.TYPES
    ]


def transfer():
    lines = [
        "### Does removing the order effect improve counting?",
        "",
        "Repeat uses the 16 original orders. The next 144 prompts use a new phrasing, count NO, count blue cards, or use lists of three, five or six items. Counts range from zero to four. Longer lists with larger counts were excluded. The second phrasing was used to check the locked site. It did not enter the fit. All rows use the same teacher-trained truth adapter. Gains and losses refer to the 144 transfer prompts relative to outcome.",
        "",
        "| File | Repeat /16 | Phrasing /16 | NO /16 | Blue /16 | Length /96 | Transfer /144 | Gained | Lost | Seconds |",
        "|---|" + "---:|" * 9,
    ]
    base = None
    for k in trial.ORDER:
        file = trial.marker(k, "counts")
        if not file.exists():
            break
        values = trial.checked(k, "counts")
        hits, scores = comparison(values)
        if base is None:
            base = hits
        elapsed = read(file)["data"]["count"]["seconds"]
        lines.append(
            row(
                k,
                *scores,
                len(hits),
                len(hits - base),
                len(base - hits),
                f"{elapsed:.2f}",
            )
        )
    return lines + [""]


def puzzles():
    ref = atoms.reference()
    lines = [
        "### Can the count edit repair a complete chain of decisions?",
        "",
        "These are the same puzzles as the first truth study. All 16 distinct count inputs were used for fitting. We reran the full student at every stage. Counts use the student’s own YES and NO decisions as the reference. A verified group requires every judgment, count and choice to be correct. Kept and missed use final answers on groups the teacher solved. Gains and losses compare final-answer groups with outcome.",
        "",
        "| File | Panel | Truth calls | Counts | Answers | Groups | Verified | Gained | Lost | Kept | Missed |",
        "|---|---|" + "---:|" * 9,
    ]
    base = {}
    for k in trial.ORDER:
        if not trial.marker(k, "puzzles").exists():
            break
        pred = trial.checked(k, "puzzles")
        scores = [
            atoms.verify(t, g, r)
            for t, g, r in zip(c.r.inputs(), ref[0], pred, strict=True)
        ]
        for name, i, j, width in atoms.PANELS:
            truth, counts, answers, verified = zip(*scores[i:j], strict=True)
            wins = atoms.solved(answers, width)
            first = base.setdefault(name, wins)
            teacher = ref[1].get(name)
            lines.append(
                row(
                    k,
                    name,
                    f"{sum(truth)}/{16 * (j - i)}",
                    f"{sum(counts)}/{4 * (j - i)}",
                    f"{sum(answers)}/{j - i}",
                    f"{len(wins)}/{(j - i) // width}",
                    len(atoms.solved(verified, width)),
                    len(wins - first),
                    len(first - wins),
                    "—" if teacher is None else f"{len(wins & teacher)}/{len(teacher)}",
                    "—" if teacher is None else len(teacher - wins),
                )
            )
    return lines + [""]


def tools(teacher):
    _, long = teacher()
    costs = deploy.records()[deploy.ZERO]
    base = deploy.checked(deploy.ZERO, "tools")
    source = t.marker(t.d.PACKED, "tools")
    same = t.replay(read(source), "direct") == t.replay(
        read(deploy.marker(deploy.ZERO, "tools")), "direct"
    )
    lines = [
        "### Can the logic edits coexist with a search adapter?",
        "",
        f"Search uses the frozen rank-four task adapter with 24 tokens per action. Zero, outcome and swap store the same rank-eight layout of {costs['params']:,} parameters and {costs['bytes']:,} bytes. Zero adds only empty columns. Changes compare with zero. Missed counts successes of the deliberating teacher. The reading control supplies the evidence.",
        "",
        "The zero control reproduced all original actions exactly."
        if same
        else "The zero control changed some original actions.",
        "",
        "| File | Search /192 | Gained | Lost | Missed teacher | Read /48 | Gained | Lost | Missed teacher | Seconds | Buffers MiB |",
        "|---|" + "---:|" * 10,
    ]
    for k in ("original", *deploy.TOOL):
        if k == "original":
            score = t.checked(t.d.PACKED, "tools")
            file = source
        else:
            file = deploy.marker(k, "tools")
            if not file.exists():
                break
            score = deploy.checked(k, "tools")
        props = []
        for field in ("search", "reading"):
            cur, orig = score[field], base[field]
            props.extend(
                (len(cur), len(cur - orig), len(orig - cur), len(long[field] - cur))
            )
        data = read(file)["data"]
        secs = sum(data[phase]["seconds"] for phase in ("first", "second"))
        lines.append(
            row(k, *props, f"{secs:.1f}", f"{sum(data['buffers'].values()):,.2f}")
        )
    return lines + [""]


def reasoning():
    gold = t.groups(read(t.TEACHER), t.L.spec("teacher", "ordinary"))
    base = t.checked(t.d.PACKED, "reserve")
    lines = [
        "### Do the logic edits help without splitting up the question?",
        "",
        "Each student receives the original question and a 768-token reply limit on the development panel. There is no search adapter or controller. Changes compare with the uniform file. Missed counts the deliberating teacher’s successes absent from the student.",
        "",
        "| File | Domain | Solved | Gained | Lost | Missed | Seconds | Buffers MiB |",
        "|---|---|" + "---:|" * 6,
    ]
    for k in deploy.REASON:
        file = deploy.marker(k, "reserve")
        if not file.exists():
            break
        score = deploy.checked(k, "reserve")
        doc = read(file)
        for field in (
            "unaided",
            "balance",
            "order",
            "grid",
            "logic",
            "riddle",
            "rule",
            "evidence",
            "games",
        ):
            cur = score[field]
            lines.append(
                row(
                    k,
                    field,
                    len(cur),
                    len(cur - base[field]),
                    len(base[field] - cur),
                    len(gold[field] - cur),
                    f"{sum(x for x, _ in doc['calls']):.1f}",
                    f"{sum(doc['buffers'].values()):,.2f}",
                )
            )
    return lines + [""]


def report(teacher):
    if not fit.DONE.exists() or not c.marker(c.REPEAT).exists():
        return []
    info = fit.records()
    leader = info["layer"]
    lines = [
        "### Which layer responds to the order of the same answers?",
        "",
        "The [intervention](ACTIVATIONS.md#does-the-order-of-the-answers-interfere-with-counting) replaced the last prompt position before a single down projection. Order averages 18 directed swaps between correctly and incorrectly counted arrangements of two YES answers. Its sign follows the original successful orders under both phrasings. Number averages 24 directed swaps that add or remove one YES. Both measure the signed change in the score for two minus one. Identity swaps and full rollback had to reproduce the original logits.",
        "",
        "| Wording | Layer | Order | Number |",
        "|---|---:|---:|---:|",
    ]
    for k in (c.TRAIN, c.REPEAT):
        data = c.checked(k)
        for l, scores in sorted(data["scores"].items(), key=lambda x: int(x[0])):
            lines.append(
                row(k, l, f"{scores['order']:+.4f}", f"{scores['number']:+.4f}")
            )
    lines.extend(
        [
            "",
            f"Layer {leader} had the largest order effect on the original wording. The swap file adds a rank-one change to its down projection using the mean difference in hidden activations between the two sets of orders. The input factor targets the three missed sequences, with zero targets for all others and 512 earlier histories. After rounding the largest absolute coefficient on those histories was {info['guard_max']:.6f}. Earlier histories use reconstructed activations. The whole model is evaluated separately.",
            "",
            f"Outcome is the earlier teacher-guided truth edit. Swap includes both edits in {info['files'][fit.GAIN]['bytes']:,} bytes. Inverse negates the new direction. Permute shuffles its output coordinates. Bonus uses outcome with a {info['bonus']:+.3f} shift on the score for two during count decisions only. We used the midpoint of the range that solved all original orders. Reopen requires all recorded logits to match outcome after removing the new edit.",
            "",
        ]
    )
    if trial.marker(fit.BASE, "counts").exists():
        lines.extend(transfer())
    if trial.marker(fit.BASE, "puzzles").exists():
        lines.extend(puzzles())
    if deploy.marker(deploy.ZERO, "tools").exists():
        lines.extend(tools(teacher))
    if deploy.marker(fit.BASE, "reserve").exists():
        lines.extend(reasoning())
    return lines
