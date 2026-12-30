"""Measure what survives composing separate, protected edits for two operations."""

import dense_alias_report as alias
import dense_bridge_trial as trial
import dense_count_report as counts
from followups import row
from width_study import read

fit = trial.fit
src = fit.src


def stages(parts, outputs):
    zero = one = many = matched = all_counts = truth = 0
    for t, (votes, values, choice) in zip(parts, outputs, strict=True):
        if len(values) != 4 or len(votes) != 16 or choice not in t[0]:
            raise ValueError("Malformed puzzle trajectory")
        multiplicity = values.count(t[1])
        zero += multiplicity == 0
        one += multiplicity == 1
        many += multiplicity > 1
        matched += values[t[0].index(choice)] == t[1]
        all_counts += values == [votes[i : i + 4].count(0) for i in range(0, 16, 4)]
        truth += [x == 0 for x in votes] == src.wide.fit.f.truth(t)
    if matched > one + many or not zero + one + many == len(parts):
        raise ValueError("Invalid choice accounting")
    return truth, all_counts, zero, one, many, one + many - matched


def differences(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def report():
    if not trial.marker(trial.BASE).exists():
        return []
    teacher, _ = alias.measure(alias.d.TEACHER)
    wins = [x["groups"] for x in teacher]
    wins.append(wins[0] & wins[1])
    panel = alias.trial.s.checked()
    cases = alias.trial.inputs()
    labels = [
        t[0].index(item[2]) for t, item in zip(cases[:68], panel[::2], strict=True)
    ]
    yes, ct = src.teacher()
    truth = [x >= 0 for x in yes]
    totals = [max(range(5), key=s.__getitem__) for s in ct]
    info = fit.checked()
    layout = info["files"][fit.PAD]
    scored = []
    end = []
    steps = []
    control = None
    for k in trial.ORDER:
        if not trial.marker(k).exists():
            break
        outputs, (judge, values) = trial.verified(k)
        guesses = read(trial.marker(k))["data"]["judge"]["rows"][315:]
        offset = info["yes"] if k == trial.MEAN else 0
        judgments = [s[0] + offset >= s[1] for _, _, s in guesses]
        matched, bins = counts.comparison(values)
        if len(judgments) != 770 or len(outputs) != 204:
            raise ValueError("Incomplete coverage")
        if k in (trial.BASE, fit.PAD):
            control = matched, judgments, values
        before, votes, numbers = control
        predicted = info["files"].get(k, {})
        scored.append(
            row(
                k,
                predicted.get("judgments", "—"),
                315 - differences(truth, judge),
                predicted.get("counts", "—"),
                16 - differences(totals, values[:16]),
                *bins,
                len(matched),
                len(matched - before),
                len(before - matched),
                differences(votes, judgments),
                differences(numbers, values),
            )
        )
        for j, label in enumerate(alias.LABELS):
            section = slice(j * 68, (j + 1) * 68)
            results = alias.decide(
                cases[section], labels, outputs[section], controller=True
            )
            groups = results["groups"]
            verified = results["verified"]
            steps.append(row(k, label, *stages(cases[section], outputs[section])))
            end.append(
                row(
                    k,
                    label,
                    results["truth"],
                    results["count"],
                    results["right"],
                    len(groups),
                    len(verified),
                    len(groups & wins[j]),
                    len(wins[j] - groups),
                    len(verified & wins[j]),
                )
            )
    return [
        "### Can separate edits recover the smaller model’s lost steps?",
        "",
        f"The [two-operation test](ACTIVATIONS.md#can-the-smaller-student-inherit-two-operations-from-the-larger-one) uses the same 1.38 GB base throughout. The 1.52 GB student supplied discovery scores for 315 judgment prompts and 16 count lists. Original uses the compact truth edit learned from final answers. Pad represents that same edit in the larger adapter layout. All padded files add {layout['params']:,} parameters and {layout['bytes']:,} bytes to the base.",
        "",
        "Count and truth add separate score corrections to pad. Both combines them. Mean uses pad with one fixed adjustment per output score at decision time. Shuffle permutes the source scores within each operation before fitting. Reopen restores original. Estimates use captured activations. Loaded counts agreement with the source after reloading. Repeat and the other four categories use the answers from the counting task. Transfer totals the 144 prompts outside calibration. Gains and losses compare with pad. The last columns count changed decisions on 770 distinct evaluation judgment prompts and 160 count prompts against pad.",
        "",
        "| File | Est. truth /315 | Loaded /315 | Est. count /16 | Loaded /16 | Repeat /16 | Phrasing /16 | NO /16 | Blue /16 | Length /96 | Transfer /144 | Gain | Loss | Truth changed | Count changed |",
        "|---|" + "---:|" * 14,
        *scored,
        "",
        "Each group requires four answers. Verified requires every step and answer. Counts compares against each model’s own truth judgments. Kept and missed track the teacher’s eight complete groups per form, or the six in both forms for fixed letters. Last counts kept groups where every step was right. These structures motivated the repair and are diagnostic.",
        "",
        "| File | Form | Truth /1088 | Counts /272 | Right /68 | Groups /17 | Verified | Kept | Missed | Verified kept |",
        "|---|---|" + "---:|" * 8,
        *end,
        "",
        "Each row covers 68 questions. All judgments requires all 16 truth decisions to agree with the puzzle. All counts requires correct totals of the model’s own votes for each candidate. None, one and several count the options whose predicted total matches the request. Choice errors count a failure to pick a match when at least one exists.",
        "",
        "| File | Form | All judgments | All counts | None | One | Several | Choice errors |",
        "|---|---|" + "---:|" * 6,
        *steps,
        "",
    ]
