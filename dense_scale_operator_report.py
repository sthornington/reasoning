"""Report the measured specificity, complete generated comparisons and matched controls."""

from types import SimpleNamespace

import dense_scale_minimax_report as mm
import dense_scale_operator_trial as trial
import dense_scale_work_swap_report as work
from dense_channel_report import table
from followups import row

capture, d, w, c = trial.capture, trial.d, trial.w, trial.c
TITLE = "**Can an edit spare the less than instruction?**"


def local():
    train = d.checked(verify=True)
    held = capture.checked()
    effect = []
    for name, metrics in [
        ("training", train["metrics"]),
        *((k, v["energy"]) for k, v in held.items()),
    ]:
        for site in d.SITES:
            for edit in d.EDITS:
                energy, drift = metrics[site][edit]
                effect.append(row(name, site, edit, f"{energy:.6f}", f"{drift:.6f}"))
    shifts = []
    for edit in d.EDITS:
        before, after = train["drift"][edit]
        ref = train["refs"][edit]
        size = train["solutions"][edit if edit != d.MIRROR else d.LESS][3]
        shifts.append(
            row(
                edit,
                ref["parameters"],
                ref["bytes"],
                f"{size:.6f}",
                f"{before:.3g}",
                f"{after:.3g}",
            )
        )
    predictions = []
    for name, rec in held.items():
        val = rec["energy"]
        matched = val[d.LESS][d.LESS][0] < val[d.LESS][d.NEXT][0]
        low = val[d.MORE][d.LESS][1] < 0.01
        predictions.append(
            row(
                name,
                f"{rec['residual']:.6f}",
                "yes" if matched else "no",
                "yes" if low else "no",
            )
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-a-stored-adapter-spare-the-comparative-instruction). The correction in layer 22 has twelve new directions. Less changes only their input weights to suppress their response on the two words less than, while protecting the opposite comparison and selected question and evidence positions. Atleast swaps those roles. Next targets the following two tokens instead. Mirror reverses the Less adjustment. Step divides the size of each weight change by the size of Copy's input weights. Before and After measure squared change on protected inputs relative to Copy before and after storing the half-precision adapter.",
        "",
        *table("File/Parameters/Bytes/Step/Before/After", shifts, 1),
        "Each panel used 192 separate questions. Copy and Less had identical inputs at every position. Duplicates agreed and reloading Copy restored the original records byte for byte. Residual is the fraction of squared change at the final position after layer 22 left unexplained by multiplying the input by the stored update. Selective means the response energy on less than was smaller for Less than for Next. Protected means the squared change on at least was under 1% of Copy’s response energy there.",
        "",
        *table("Panel/Residual/Selective/Protected", predictions, 1),
        "Response energy and energy of the difference, both divided by the corresponding Copy energy. Next and Near are the two following positions in less than and at least prompts respectively. Open and Answer are the start of work and the final position of the direct prompt on less than questions.",
        "",
        *table("Panel/Site/File/Response/Difference", effect, 3),
    ]


def gate(vals):
    less, copy, zero = vals[d.LESS], vals[d.COPY], vals[d.ZERO]
    return (
        less[1] > max(copy[1], vals[d.NEXT][1], vals[d.MIRROR][1])
        and less[2] >= copy[2]
        and less[3] >= copy[3],
        less[3] >= zero[3],
    )


def generated():
    if not trial.writer.marker(w.WRITE, d.LESS).is_file():
        return ["Independent generation with the stored edits is pending.", ""]
    docs = {m: w.checked(w.WRITE, m) for m in w.FILES}
    final = trial.writer.marker(w.WRITE, trial.RELOAD).is_file()
    if final:
        trial.checked(trial.RELOAD)
    for m in d.EDITS:
        if trial.writer.marker(w.WRITE, m).is_file():
            docs[m] = trial.checked(m)
    rows, moves, costs, tests = [], [], [], []
    for name in w.PANELS:
        qs, part, goal, families = work.sample(name)
        refs = work.split(goal)
        rows.append(row(name, "120B", *work.counts(refs), "–", "–"))
        values = {}
        for m, doc in docs.items():
            v = doc["rows"][part]
            values[m] = work.hits(qs, v, goal)
            rows.append(row(name, m, *work.counts(values[m]), *work.rate(v)))
        for ref in values:
            if ref == d.LESS:
                continue
            for i, kind in enumerate(("answers", "less", "at least", "four", "twelve")):
                a, b = values[ref][i], values[d.LESS][i]
                delta, lo, hi = work.grouped.describe(
                    work.grouped.change(families, a, b, refs[i])
                )[-3:]
                moves.append(
                    row(
                        name,
                        ref,
                        kind,
                        len(a),
                        len(b),
                        len(b - a),
                        len(a - b),
                        delta,
                        lo,
                        hi,
                    )
                )
        if final:
            tests.append(
                row(
                    name,
                    *[
                        "pass" if x else "fail"
                        for x in gate({m: work.counts(v) for m, v in values.items()})
                    ],
                )
            )
    for m, doc in docs.items():
        costs.append(
            row(m, f"{doc['seconds']:.2f}", f"{sum(doc['buffers'].values()):.2f}")
        )
    status = (
        "Reopening Zero restored the complete work and answers."
        if final
        else "Interim results pending the remaining controls and reload."
    )
    return [
        f"**Independent generation at 768 tokens.** {status} These students receive only the question. Counts show the 120B successes retained. Less and At least require both premises. Four and Twelve add the opposite instruction and the remaining answer codes. These panels test a narrow question family.",
        "",
        *table("Panel/File/Answers/Less/At least/Four/Twelve/Tokens/Limits", rows, 2),
        "Changes from each comparison file to Less on the same teacher successes. The central 95% ranges resample whole problems within each family.",
        "",
        *table("Panel/From/Score/Before/After/Up/Down/Net/Low/High", moves, 3),
        "Combined time and reported buffers for the two panels.",
        "",
        *table("File/Seconds/MiB", costs, 1),
        *(
            []
            if not tests
            else [
                "The directional test compares with Copy and the control edits. Recovery requires at least as many complete sets of four as Zero.",
                "",
                *table("Panel/Directional/Recovery", tests, 1),
            ]
        ),
    ]


def contrasts():
    for m in (d.ZERO, d.COPY, d.MORE, d.NEXT, d.MIRROR):
        yield m, d.LESS


def independent():
    z = trial.isolate(mm)
    z.d = d
    z.comparisons = contrasts
    z.s = SimpleNamespace(REFS=("joint7",))
    z.trial = SimpleNamespace(
        PRIMARY=trial.source.PRIMARY,
        TOOLS=trial.TOOLS,
        experiment=trial.experiment,
        prior=SimpleNamespace(prior=trial.source),
    )
    lines = []
    for name in trial.PANELS[:-1]:
        model = trial.panel(name).stage()
        if not model.marker(c.RESET).is_file():
            continue
        model.checked(c.RESET)
        qs, teacher, docs = mm.old.references(name)
        docs.update({m: model.checked(m) for m in d.ARMS})
        lines.extend(z.scores(name, qs, teacher, docs)[0])
    results, hits = z.tools()
    lines.extend(results)
    if hits is not None:
        passed = all(
            hits[d.LESS][i] >= max(hits[m][i] for m in (d.ZERO, d.COPY)) for i in (0, 1)
        )
        lines.extend(
            [
                "Less preserved the search and reading counts against both controls."
                if passed
                else "Less lost ground on search or reading against at least one control.",
                "",
            ]
        )
    return lines


def report():
    if not capture.READY.is_file():
        return []
    return local() + generated() + independent()
