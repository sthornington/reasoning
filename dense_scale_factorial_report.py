"""Average paired effects over the complete set of six binary weight choices."""

from itertools import combinations
from statistics import mean

import dense_scale_exchange_report as prior
import dense_scale_factorial as study
from dense_channel_report import table
from followups import row

TITLE = "**Which group choices depend on a particular partner layer?**"
d, c, trial = study.d, study.c, study.trial


def differences(scores, k, h=None):
    if set(scores) != set(range(64)) or h == k:
        raise ValueError("Incomplete or repeated factor")
    a = study.BITS[k]
    b = 0 if h is None else study.BITS[h]
    values = []
    for code in sorted(scores):
        if code & (a | b):
            continue
        before = scores[code | a] - scores[code]
        if b:
            values.append(scores[code | a | b] - scores[code | b] - before)
        else:
            values.append(before)
    return values


def summarize(values):
    return [
        len(values),
        sum(v > 0 for v in values),
        values.count(0),
        sum(v < 0 for v in values),
        min(values),
        f"{mean(values):.3f}",
        max(values),
    ]


def report():
    if not all(study.reader(name).marker(c.RESET).is_file() for name in study.PANELS):
        return []
    single, pairs, totals, moves, costs = [], [], [], [], []
    for name in study.PANELS:
        v = study.reader(name)
        v.checked(c.RESET)
        for m in trial.ENDPOINTS:
            trial.compare(name, m)
        qs, teacher, refs = prior.references(name)
        kinds = {q.kind for q in qs}
        gold = prior.entry.r.score(qs, teacher, kinds)
        records = {}
        for code, m in sorted(study.LABELS.items()):
            model = trial.stage(name) if code in study.OLD else v
            doc = model.checked(m)
            if doc["tokens"] != refs["fit"]["tokens"]:
                raise ValueError("Different inputs")
            records[code] = prior.entry.r.score(qs, doc["rows"], kinds)
            costs.append(
                row(
                    name,
                    m,
                    sum(x[2] for x in doc["rows"]),
                    sum(not x[3] for x in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for code, (stats, _) in records.items():
            label = (
                " ".join(str(k) for k, bit in study.BITS.items() if code & bit)
                or "none"
            )
            m = study.LABELS[code]
            totals.append(row(name, m, label, *stats))
            for unit, vv in prior.entry.r.movements(records, 0, code, gold):
                if unit in prior.UNITS:
                    moves.append(row(name, m, unit, *vv))
        for unit in prior.UNITS:
            scores = {b: len(s[1][unit] & gold[1][unit]) for b, s in records.items()}
            for k in d.SITES:
                single.append(row(name, unit, k, *summarize(differences(scores, k))))
            for k, h in combinations(d.SITES, 2):
                pairs.append(
                    row(name, unit, k, h, *summarize(differences(scores, k, h)))
                )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#which-other-layers-change-the-effect-of-one-exchange). Every row compares the same 384 questions. The transfer draws motivated the study. The weights in each tested group come from either residual14 or scrambled14. Positive changes favor the latter on teacher successes. Each setting reuses the same questions.",
        "",
        "Effect of one exchange over all 32 settings of the other five sites.",
        "",
        *table("Panel/Unit/Layer/Settings/Up/Tie/Down/Low/Mean/High", single, 2),
        "Difference in the effect of the first exchange when the second exchange is present versus absent, across all 16 settings of the other four sites.",
        "",
        *table("Panel/Unit/First/Second/Settings/Up/Tie/Down/Low/Mean/High", pairs, 2),
        "Layers lists the exchanges present. Right and Wrong count premise pairs with both answers correct or both incorrect. Both requires both instructions. Complete requires all twelve answers.",
        "",
        *table(
            "Panel/File/Layers/Asked/Valid/Correct/Right/Wrong/Both/Complete", totals, 3
        ),
        "Teacher successes compared with residual14.",
        "",
        *table(
            "Panel/File/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither", moves, 3
        ),
        "Generation costs excluding loading. MiB counts reported buffers.",
        "",
        *table("Panel/File/Tokens/Unfinished/MiB/Seconds", costs, 2),
    ]
